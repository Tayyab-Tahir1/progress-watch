"""Tests without any remote machine: parsing, the `self` host end to end, the demo, the CLI."""
from __future__ import annotations

import json
import os
import re
import time

import pytest

from progress_watch import cli, demo
from progress_watch import hosts as H
from progress_watch import project as PR
from progress_watch import view as V

SPEC = {"root": "runs", "path": "{model}/{dataset}/f{fold}/s{seed}",
        "expect": {"model": ["a1", "a2"], "dataset": ["r1"], "fold": "0-1", "seed": "0-1"},
        "states": [{"name": "done", "file": "result.json", "where": {"status": "done"}},
                   {"name": "refit", "file": "select.json", "elapsed_before": "seconds"},
                   {"name": "select", "dir": True}],
        "seconds": ["select.seconds", "refit.seconds"], "device": "device",
        "rows": "model", "columns": "dataset"}


def plain(s: str) -> str:
    return re.sub(r"\033\[[0-9;?]*[A-Za-z]", "", s)


# ── hosts and arguments ────────────────────────────────────────────────────────
def test_ssh_targets_and_argument_splitting():
    assert H.ssh_target("hpc") == ["hpc"]
    assert H.ssh_target("me@box") == ["me@box"]
    assert H.ssh_target("me@10.0.0.5:2222") == ["-p", "2222", "me@10.0.0.5"]
    assert H.ssh_target("box:22") == ["-p", "22", "box"]
    assert H.ssh_target("ssh -p 2 -i ~/k me@b") == ["-p", "2", "-i", "~/k", "me@b"]
    assert H.split_targets(["hpc lab", "ssh -p 2 me@b", "self"]) == ["hpc", "lab", "ssh -p 2 me@b",
                                                                    "self"]


def test_flags_and_short_form_give_the_same_hosts():
    a = cli.parser().parse_known_args(["--hosts", "hpc", "lab", "--interval", "2", "-p", "none"])[0]
    b = cli.parser().parse_known_args(["hpc lab", "2", "-p", "none"])[0]
    ha, _, _, ia, _ = cli.build(a)
    hb, _, _, ib, _ = cli.build(b)
    assert [h.alias for h in ha] == [h.alias for h in hb] == ["hpc", "lab"] and ia == ib == 2.0
    c = cli.parser().parse_known_args(["-H", "ssh -p 2 me@b", "self", "-p", "none"])[0]
    assert [h.alias for h in cli.build(c)[0]] == ["ssh -p 2 me@b", "self"]


def test_help_version_and_unknown_options(capsys):
    assert cli.main(["--help"]) == 0 and "usage:" in capsys.readouterr().out
    assert cli.main(["help"]) == 0 and "passwords:" in capsys.readouterr().out
    assert cli.main(["--version"]) == 0 and "progress-watch" in capsys.readouterr().out
    assert cli.main(["--bogus"]) == 2 and "unknown option" in capsys.readouterr().err


# ── project files ─────────────────────────────────────────────────────────────
def test_ranges_and_unit_spec():
    assert PR.expand("0-2,5") == ["0", "1", "2", "5"]
    assert PR.expand(["x", 3]) == ["x", "3"]
    spec = PR.UnitSpec.parse(SPEC)
    assert spec.fields == ["model", "dataset", "fold", "seed"] and spec.depth == 4
    assert spec.key("a1/r1/f0/s1") == ("a1", "r1", "0", "1") and spec.key("a1/r1/x0/s1") is None
    assert len(spec.expected()) == 8 and spec.files() == ["result.json", "select.json"]


def test_config_lookup_names_and_registration(tmp_path, monkeypatch):
    (tmp_path / "progress.json").write_text('{"title": "here"}')
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    assert PR.find_config(None, sub) == (tmp_path / "progress.json", tmp_path.name)
    assert PR.find_config("none", sub) is None
    cfg = tmp_path / "cfg"
    monkeypatch.setattr(PR, "CONFIG_DIR", cfg)
    with pytest.raises(SystemExit):
        PR.find_config("missing", sub)
    with pytest.raises(SystemExit):
        PR.set_default("sweep")                        # not registered yet
    PR.register("sweep", str(tmp_path / "progress.json"))
    PR.set_default("sweep")
    assert json.loads((cfg / "sweep.json").read_text()) == {
        "project_file": str((tmp_path / "progress.json").resolve())}
    assert PR.find_config("sweep", sub)[1] == "sweep"
    assert PR.find_config(None, tmp_path.parent) == ((tmp_path / "progress.json").resolve(), "sweep")
    with pytest.raises(SystemExit):
        PR.register("default", str(tmp_path / "progress.json"))
    (cfg / "real.json").write_text('{"title": "a project file, not a pointer"}')
    with pytest.raises(SystemExit):
        PR.register("real", str(tmp_path / "progress.json"))
    assert "sweep" in cli.list_projects() and "here" in cli.list_projects()


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_symlinked_registrations_still_work(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    monkeypatch.setattr(PR, "CONFIG_DIR", cfg)
    (tmp_path / "p.json").write_text("{}")
    os.symlink(tmp_path / "p.json", cfg / "sweep.json")
    os.symlink("sweep.json", cfg / "default.json")
    assert PR.find_config(None, tmp_path)[1] == "sweep"
    PR.set_default("sweep")                            # replaces the symlink with a pointer
    assert PR.find_config(None, tmp_path) == (cfg / "sweep.json", "sweep")
    PR.register("other", str(tmp_path / "p.json"))
    (cfg / "default.json").unlink()
    os.symlink("other.json", cfg / "default.json")     # a hand-made link to a registration
    assert PR.find_config(None, tmp_path) == ((tmp_path / "p.json").resolve(), "other")
    for bad in ("none", "default", "../x"):
        with pytest.raises(SystemExit):
            PR.set_default(bad)


# ── Slurm ───────────────────────────────────────────────────────────────────────
def test_slurm_accounting():
    sacct = "\n".join(["10_0|sweep_x|COMPLETED", "10_1|sweep_x|FAILED", "10_1.batch|batch|FAILED",
                       "10_[2-3%2]|sweep_x|PENDING", "10_[6-7]|sweep_x|CANCELLED by 5",
                       "11|other|COMPLETED"])
    squeue = "\n".join(["10_2|sweep_x|RUNNING|1:00|gpu-l02|12", "10_3|sweep_x|PENDING|0:00|(Resources)|10"])
    jobs, running = H.parse_slurm(squeue, sacct, "^sweep_")
    assert jobs == {"sweep_x": {"done": 1, "running": 1, "pending": 1, "failed": 1, "cancelled": 2}}
    assert running == [("10_2", "sweep_x", "1:00", "gpu-l02", "12")]
    assert "other" in H.parse_slurm(squeue, sacct, None)[0]


def test_slurm_gpu_allocation_and_nodes():
    assert H.parse_gres("gpu:A100:1(IDX:4)") == ("A100", 1, [4])
    assert H.parse_gres("gpu:2(IDX:0-1),mps:0") == ("", 2, [0, 1])
    assert H.parse_gres("gpu:A100:0(IDX:N/A),mps:0") == ("A100", 0, [])
    alloc = H.parse_alloc("#JOB 12\n   JOB_GRES=gpu:A100:2\n"
                          "     Nodes=gpu-a01 CPU_IDs=64-65 Mem=49152 GRES=gpu:A100:2(IDX:3,6)\n#JOB 13\n")
    assert alloc == {"12": [("gpu-a01", "gpu:A100:2(IDX:3,6)")], "13": []}
    nodes = H.parse_nodes("gpu-a01   gpu:A100:8   gpu:A100:5(IDX:0-3,6),mps:0\n"
                          "gpu-a01   gpu:A100:8   gpu:A100:5(IDX:0-3,6),mps:0\n"
                          "cpu1   (null)       gpu:0\n")
    assert [(n.name, n.gpu_type, n.total, n.busy) for n in nodes] == [("gpu-a01", "A100", 8,
                                                                       [0, 1, 2, 3, 6])]
    tasks = H.make_tasks([("10_2", "sweep_x", "1:00", "gpu-a01", "12"), ("10_5", "sweep_x", "0:10", "c", "13")],
                         alloc, nodes)
    assert (tasks[0].gpu_type, tasks[0].gpu_count, tasks[0].gpu_idx) == ("A100", 2, [3, 6])
    assert tasks[1].gpu_count == 0
    h = H.Host("hpc", "cluster", slurm=True, polled=time.time(), tasks=tasks, nodes=nodes,
               jobs={"sweep_x": {"done": 1, "running": 2, "pending": 0, "failed": 0, "cancelled": 0}})
    text = plain(V.frame([h], None, "t", 1.0, color=False))
    assert "A100 ×2  #3,6" in text and "5/8 busy, yours 2" in text


def test_nvidia_smi_processes_per_gpu():
    text = ("0, GPU-aaa, NVIDIA GeForce RTX 4090, 97, 18000, 24564\n"
            "1, GPU-bbb, NVIDIA GeForce RTX 4090, 0, 300, 24564\n#APPS\n"
            "GPU-aaa, 4121, 17000\nGPU-aaa, 4188, 500\n#PS\n 4121 python\n 4188 /usr/bin/python3\n"
            "#PROCS 2\n")
    gpus, procs = H.parse_gpus(text)
    assert procs == 2 and [g.index for g in gpus] == ["0", "1"] and gpus[0].name == "RTX 4090"
    assert [(pid, name) for pid, name, _ in gpus[0].procs] == [("4121", "python"),
                                                              ("4188", "python3")]
    assert gpus[1].procs == []
    h = H.Host("box", "box", gpu=True, gpus=gpus, n_procs=procs, polled=time.time())
    out = plain(V.frame([h], None, "t", 1.0, color=False))
    assert "python, python3" in out and "idle" in out


# ── the self host, end to end ───────────────────────────────────────────────────
def _unit(root, rel, state, seconds=(60.0, 30.0)):
    d = root / "runs" / rel
    d.mkdir(parents=True)
    if state in ("refit", "done"):
        (d / "select.json").write_text(json.dumps({"seconds": seconds[0]}))
    if state == "done":
        (d / "result.json").write_text(json.dumps({"status": "done", "device": "NVIDIA L40S",
                                                   "select": {"seconds": seconds[0]},
                                                   "refit": {"seconds": seconds[1]}}))


def test_self_host_end_to_end(tmp_path):
    _unit(tmp_path, "a1/r1/f0/s0", "done")
    _unit(tmp_path, "a1/r1/f0/s1", "refit")
    _unit(tmp_path, "a2/r1/f1/s0", "select")
    (tmp_path / "runs" / "a2/r1/f1/s1").mkdir(parents=True)
    (tmp_path / "runs" / "a2/r1/f1/s1" / "result.json").write_text('{"status": "failed"}')
    spec = PR.UnitSpec.parse(SPEC)
    h = H.Host(H.SELF, "this machine", str(tmp_path))
    H.poll_units(h, spec)
    assert {k: u["state"] for k, u in h.units.items()} == {
        ("a1", "r1", "0", "0"): "done", ("a1", "r1", "0", "1"): "refit",
        ("a2", "r1", "1", "0"): "select", ("a2", "r1", "1", "1"): "select"}
    refit = h.units[("a1", "r1", "0", "1")]
    assert refit["since"] - refit["start"] == pytest.approx(60.0)
    assert h.units[("a1", "r1", "0", "0")]["seconds"] == 90.0
    text = plain(V.frame([h], spec, "t", 1.0, color=False))
    assert "1/8" in text and "RUNNING (3)" in text and "L40S x1" in text
    assert "done 1  unit-h 0.03" in text


def test_no_unit_grid_for_hosts_without_a_project_folder():
    h = H.Host(H.SELF, "this machine", polled=time.time())
    text = V.frame([h], PR.UnitSpec.parse(SPEC), "t", 1.0, color=False)
    assert "OVERALL" not in text and "MACHINES" in text


# ── drawing ─────────────────────────────────────────────────────────────────────
def test_bars_cut_and_gpu_names():
    p = V.Paint(True)
    for frac in (0.0, 0.33, 0.5, 1.0):
        assert len(plain(p.bar(frac, 20))) == 20
    line = V.COLOR["g"] + "x" * 50 + V.COLOR["0"]
    assert len(plain(V.cut(line, 20))) == 20
    assert H.short_gpu("NVIDIA A100-SXM4-40GB") == "A100"
    assert H.short_gpu("NVIDIA GeForce RTX 2080 Ti") == "RTX 2080 Ti"


def test_demo_draws_every_section():
    now = time.time()
    text = plain(V.frame(demo.hosts(now, now - 300), demo.SPEC, demo.PROJECT["title"], 1.0,
                         color=False))
    for part in ("OVERALL", "RUNNING (6)", "TASK", "NODE", "yours", "GPU0", "workstation",
                 "failed 1"):
        assert part in text, part
    assert cli.main(["--demo", "--once", "--color", "never"]) == 0
