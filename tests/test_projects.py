"""Projects found with nothing set up: merging across machines, the menu, and --project."""
from __future__ import annotations

import json
import time

import pytest

from progress_watch import cli
from progress_watch import discover as D
from progress_watch import hosts as H
from progress_watch import project as PR
from progress_watch import view as V

COUNTS = {"done": 75, "running": 2, "pending": 49, "failed": 0, "cancelled": 3}


def machines(now: float) -> list[H.Host]:
    cluster = H.Host("hpc", "cluster", slurm=True, polled=now, slurm_now=now)
    cluster.jobs = {"sw_main": dict(COUNTS),
                    "eval": {"done": 1, "running": 0, "pending": 0, "failed": 0, "cancelled": 0}}
    cluster.job_info = {
        "sw_main": {"project": PR.dir_project("/home/me/Sweep_HPC/jobstats"),
                    "ends": [now - 1200, now - 600, now - 60]},
        "eval": {"project": PR.dir_project("/home/me/llm-eval"), "ends": [now - 99999]}}
    cluster.tasks = [H.Task("10_1", "sw_main", "1:00", "gpu-a01", "A100", 1, [3],
                            PR.dir_project("/home/me/Sweep_HPC/jobstats"))]
    box = H.Host("lab", "box", gpu=True, polled=now)
    box.gpus = [H.Gpu("0", "RTX 4090", 90, 10, 24, [
        H.Proc("1", "python", 9.0, True, PR.dir_project("/home/me/sweep")),
        H.Proc("2", "python", 1.0, False, ("", ""))])]
    return [cluster, box]


def test_a_project_on_a_cluster_and_a_workstation_is_one_project(tmp_path):
    hosts = machines(time.time())
    (tmp_path / "p.json").write_text("{}")
    projects = D.discover(hosts, {"sweep": tmp_path / "p.json"})
    assert [p.name for p in projects] == ["sweep", "llm-eval"]      # active first
    sweep = projects[0]
    assert sweep.file == tmp_path / "p.json"
    assert sweep.hosts["cluster"]["running"] == 2 and sweep.hosts["box"]["procs"] == 1
    assert sweep.rate() == pytest.approx(3 / 1200)
    hosts[0].slurm_now = 0.0                       # the cluster's clock was not read
    assert D.discover(hosts)[0].rate() == 0.0
    assert sweep.summary() == "cluster: 2 running, 49 pending, 75 done · box: 1 on GPUs"
    assert projects[1].summary(short=True) == "finished"


def test_the_screen_shows_only_the_chosen_project():
    hosts = machines(time.time())
    everything = V.frame(hosts, None, "t", 1.0, color=False)
    assert "llm-eval" in everything and "sw_main" in everything and "eval " in everything
    only = V.frame(hosts, None, "t", 1.0, color=False, selected={"sweep"})
    assert "llm-eval" not in only and "sw_main" in only and "gpu-a01" in only
    assert "python (sweep), 1 other" in only
    hosts[0].jobs["sw_main"] = {"done": 126, "running": 0, "pending": 0, "failed": 0,
                                "cancelled": 0}
    busy = V.frame(hosts, None, "t", 1.0, color=False, selected={"sweep"})
    assert "ETA --" in busy and "ETA done" not in busy   # box still runs a sweep process
    other = V.frame(hosts, None, "t", 1.0, color=False, selected={"llmeval"})
    assert "sw_main" not in other and "gpu-a01" not in other and "1 other" not in other


def test_menu_answers():
    projects = D.discover(machines(time.time()))
    hosts = machines(time.time())
    answers = iter(["", "2", "x", "9", "²", "1, 2", "all"])
    ask = lambda prompt: next(answers)                       # noqa: E731
    assert D.choose(projects, hosts, ask) is None             # Enter: all
    assert D.choose(projects, hosts, ask) == {"llmeval"}
    assert D.choose(projects, hosts, ask) == {"sweep", "llmeval"}   # after three bad answers
    assert D.choose(projects, hosts, ask) is None

    def eof(prompt):
        raise EOFError
    assert D.choose(projects, hosts, eof) is None


def test_project_from_the_command_line_or_this_folder(tmp_path):
    projects = D.discover(machines(time.time()))
    hosts = machines(time.time())
    args = cli.parser().parse_known_args(["hpc", "--project", "SWEEP"])[0]
    assert cli.pick(args, projects, hosts, None, interactive=True) == {"sweep"}
    args = cli.parser().parse_known_args(["hpc", "--project", "nothing"])[0]
    with pytest.raises(SystemExit, match="found: sweep, llm-eval"):
        cli.pick(args, projects, hosts, None, interactive=True)
    args = cli.parser().parse_known_args(["hpc"])[0]
    here = (tmp_path / "Sweep" / "progress.json", "Sweep")
    assert cli.pick(args, projects, hosts, here, interactive=True) == {"sweep"}
    elsewhere = (tmp_path / "analysis" / "progress.json", "analysis")
    assert cli.pick(args, projects, hosts, elsewhere, interactive=True) is None   # not blank
    assert cli.pick(args, projects, hosts, None, interactive=False) is None
    args = cli.parser().parse_known_args(["hpc", "--project", "none"])[0]
    assert cli.pick(args, projects, hosts, None, interactive=True) is None
    args = cli.parser().parse_known_args(["hpc"])[0]
    assert cli.pick(args, projects[:1], hosts, None, interactive=False) == {"sweep"}  # only one


def test_a_chosen_project_with_a_file_gets_its_grid_and_labels(tmp_path):
    hosts = machines(time.time())
    (tmp_path / "p.json").write_text(json.dumps({
        "title": "Sweep", "hosts": {"hpc": {"label": "big cluster", "dir": "~/sweep"}},
        "units": {"path": "{model}/{seed}"}}))
    args = cli.parser().parse_known_args(["hpc", "lab"])[0]
    spec, title, jobs = cli.use_file(hosts, tmp_path / "p.json", args)
    assert spec.fields == ["model", "seed"] and title == "Sweep" and jobs is None
    assert (hosts[0].label, hosts[0].folder) == ("big cluster", "~/sweep")
    assert (hosts[1].label, hosts[1].folder) == ("box", None)
