"""What has to work the same on macOS, Linux and Windows: the kept-open ssh session protocol,
this machine without a shell, unit listing with GNU or BSD find, and console output."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from progress_watch import cli
from progress_watch import hosts as H
from progress_watch import project as PR
from progress_watch import transport as T

ROOT = Path(__file__).resolve().parents[1]


def find_bash() -> str | None:
    if os.name != "nt":
        return shutil.which("bash")
    git_bash = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe"
    return str(git_bash) if git_bash.is_file() else None   # not System32's WSL launcher


BASH = find_bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="no bash on this machine")


# ── the kept-open session (what Windows uses for ssh) ───────────────────────────
@needs_bash
def test_session_returns_output_exit_codes_and_errors():
    s = T.Session([BASH, "-c", "echo login banner; exec bash"])   # noise before the first command
    s.open(timeout=20)
    try:
        assert s.run("printf 'a\\nb\\n'") == "a\nb\n"
        assert s.run("printf 'a\\nb'") == "a\nb"
        assert s.run("true") == ""
        assert s.run("echo $((6 * 7)); echo \"it's\" | tr a-z A-Z") == "42\nIT'S\n"
        assert s.run("cat") == ""                  # commands cannot read the session's stdin
        with pytest.raises(RuntimeError, match="bad thing"):
            s.run("echo out; echo bad thing >&2; exit 3")
        with pytest.raises(TimeoutError):
            s.run("sleep 2; echo late", timeout=0.3)
        assert s.run("echo next") == "next\n"      # the late output is skipped, not returned
        with pytest.raises(TimeoutError):
            s.run("sleep 1.5; echo late", timeout=0.2)
        with pytest.raises(TimeoutError, match="still running"):
            s.run("echo not sent", timeout=0.2)    # no queue of polls behind a slow one
        assert s.run("echo after", timeout=10) == "after\n"
    finally:
        s.close()
    with pytest.raises(ConnectionError):
        s.run("echo after close", timeout=5)


@needs_bash
def test_ssh_messages_stay_off_the_screen_after_connecting(capfd):
    s = T.Session([BASH])
    s.open(timeout=20)
    try:
        s._send("echo stray-message >&2")         # like "Connection to x closed" from ssh
        s.run("true")
        for _ in range(40):
            if s.last_err == "stray-message":
                break
            time.sleep(0.05)
        assert s.last_err == "stray-message"
        assert "stray-message" not in capfd.readouterr().err
    finally:
        s.close()


@needs_bash
def test_session_host_through_run():
    h = H.Host("box", "box", mode="session")
    h.session = T.Session([BASH])
    h.session.open(timeout=20)
    try:
        assert T.run(h, "echo $((1 + 1))") == "2\n"
        with pytest.raises(RuntimeError):
            T.run(h, "exit 1")
    finally:
        T.disconnect(h)


def test_session_that_never_starts_reports_a_closed_connection():
    s = T.Session([sys.executable, "-c", "pass"], quiet=True)
    with pytest.raises(ConnectionError):
        s.open(timeout=20)


def test_ssh_commands_split_like_the_shell_on_each_os():
    assert T.split_command('ssh -i "C:\\Users\\me\\key" -p 22 me@box', windows=True) == [
        "ssh", "-i", "C:\\Users\\me\\key", "-p", "22", "me@box"]
    assert T.split_command("ssh -i '/home/me/my key' me@box", windows=False) == [
        "ssh", "-i", "/home/me/my key", "me@box"]
    assert T.default_mode() == ("session" if os.name == "nt" else "master")
    args = cli.parser().parse_known_args(["hpc", "--ssh-mode", "session", "-p", "none"])[0]
    assert cli.build(args)[0][0].mode == "session"
    args = cli.parser().parse_known_args(["hpc", "-p", "none"])[0]
    assert cli.build(args)[0][0].mode == T.default_mode()


# ── this machine, without a shell ──────────────────────────────────────────────
def test_self_probe_and_gpus_use_no_shell(monkeypatch):
    outputs = {
        "-L": "GPU 0: NVIDIA RTX 4090 (UUID: GPU-aaa)\n",
        "--query-gpu": "0, GPU-aaa, NVIDIA GeForce RTX 4090, 88, 9000, 24564\n",
        "--query-compute-apps": ("GPU-aaa, 4121, 8000, C:\\Python312\\python.exe\n"
                                 "GPU-aaa, 4188, 500, /usr/bin/python3\n"),
    }
    monkeypatch.setattr(H, "local", lambda argv, timeout=20.0: next(
        (v for k, v in outputs.items() if argv[1].startswith(k)), ""))
    monkeypatch.setattr(H.shutil, "which", lambda name: None)       # no squeue, no pgrep
    h = H.Host(H.SELF, "this machine")
    H.probe(h)
    assert (h.slurm, h.gpu) == (False, True)
    H.poll_gpu(h)
    assert [(g.name, g.util) for g in h.gpus] == [("RTX 4090", 88)] and h.n_procs == 2
    assert [name for _, name, _ in h.gpus[0].procs] == ["python.exe", "python3"]
    outputs["--query-gpu"] = ""                    # nvidia-smi failed or hung this time
    with pytest.raises(RuntimeError):
        H.poll_gpu(h)
    assert [g.name for g in h.gpus] == ["RTX 4090"]   # the last good data stays
    outputs["-L"] = "No devices were found\n"      # or a stub that is not NVIDIA's
    H.probe(h)
    assert h.gpu is False


def test_local_programs_that_are_missing_give_nothing():
    assert H.local(["no-such-program-anywhere", "-x"]) == ""


@pytest.mark.skipif(BASH is None or os.name == "nt", reason="needs a Unix find")
def test_unit_listing_over_a_shell_matches_this_machine(tmp_path, monkeypatch):
    for rel in ("a1/r1/f0/s0", "a1/r1/f0/s1", "a2/r1/f1/s0"):
        (tmp_path / "runs" / rel).mkdir(parents=True)
    (tmp_path / "runs" / "a1/r1/f0/s0/result.json").write_text('{"status": "done"}')
    (tmp_path / "runs" / "a1/r1/f0/s1/select.json").write_text("{}")
    (tmp_path / "runs" / "a1/r1/f0/s1/other.txt").write_text("not listed")
    spec = PR.UnitSpec.parse({"root": "runs", "path": "{a}/{r}/f{f}/s{s}",
                              "states": [{"name": "done", "file": "result.json"},
                                         {"name": "refit", "file": "select.json"},
                                         {"name": "select", "dir": True}]})
    monkeypatch.setattr(H, "run", lambda h, cmd, timeout=30.0: subprocess.run(
        [BASH, "-c", cmd], capture_output=True, text=True, check=True).stdout)
    h = H.Host("box", "box", str(tmp_path))
    remote, _ = H.list_units_ssh(h, spec)          # GNU find on Linux, BSD find on macOS
    mine, _ = H.list_units_self(h, spec)
    assert sorted((k, r) for k, _, r in remote) == sorted((k, r) for k, _, r in mine)
    assert len(remote) == 5
    assert all(abs(a[1] - b[1]) < 1.5 for a, b in zip(sorted(remote, key=lambda x: x[2]),
                                                      sorted(mine, key=lambda x: x[2])))


# ── console output ──────────────────────────────────────────────────────────────
def test_piped_output_is_utf8_on_every_os():
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHONIO")}
    env.update(PYTHONPATH=str(ROOT / "src"), COLUMNS="110")
    r = subprocess.run([sys.executable, "-m", "progress_watch", "--demo", "--once"],
                       capture_output=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    text = r.stdout.decode("utf-8")
    assert "OVERALL" in text and "█" in text and "\033[" not in text   # no colour when piped


def test_this_machine_once(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--hosts", "self", "--project", "none", "--once", "--color", "never"]) == 0
    out = capsys.readouterr().out
    assert "MACHINES" in out and "this machine" in out


def test_register_and_default_from_the_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(PR, "CONFIG_DIR", tmp_path / "cfg")
    monkeypatch.setattr(cli, "CONFIG_DIR", tmp_path / "cfg")
    (tmp_path / "p.json").write_text(json.dumps({"title": "my sweep"}))
    assert cli.main(["--register", "sweep", str(tmp_path / "p.json"), "--set-default", "sweep"]) == 0
    assert "registered sweep" in capsys.readouterr().out
    assert cli.main(["--list-projects"]) == 0
    out = capsys.readouterr().out
    assert "my sweep" in out and "default" in out and "sweep.json" in out
