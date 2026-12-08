"""The `progress` command: options, help, and the live screen loop."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from . import __version__, demo, project
from .discover import choose, discover
from .hosts import SELF, Host, connect, disconnect, poller, split_targets, ssh_target
from .project import (CONFIG_DIR, UnitSpec, find_config, load_hosts, name_key, register,
                      registered, save_hosts)
from .transport import MODES, default_mode
from .view import frame

HELP = f"""\
progress {__version__}: live progress of your jobs on one or more machines (read-only).

usage:
  progress HOST [HOST ...] [SECONDS]      watch these machines (refresh every SECONDS, default 1)
  progress                                the same machines as last time
  progress --demo                         a made-up example, no connection
  progress help | --help                  this help

  Nothing to set up: nothing is installed on the machines and your code does not change.
  At start it lists the projects it finds and asks which to show (Enter = all):
    Slurm jobs   grouped by the folder they were submitted from
    GPU jobs     on machines without Slurm, grouped by the folder they run in
  Helper folder names (jobs, logs, code, scripts, slurm, ...) are skipped, and "sweep" and
  "sweep_HPC" count as one project.

hosts (any mix):
  hpc lab                     ssh aliases from ~/.ssh/config
  me@10.0.0.5  me@box:2222    user@host, optionally :port
  "ssh -p 2222 -i ~/key me@box"
                              a full ssh command, quoted, as one host
  self                        this machine, without ssh

passwords:
  Before the screen starts, one ssh connection per host is opened in this terminal. A host
  without a saved key asks for its password here, once, one host after another; every
  refresh reuses that connection, and the connections opened here are closed on exit.
  Runs on macOS, Linux and Windows 10 or newer. Remote machines need bash (Linux, macOS).

what is shown:
  PROJECTS   per project: Slurm tasks done/total with an ETA, and what runs on each machine
  Slurm      job arrays with done/total, running, pending, failed; each running task with
             its node, GPU type, count and index; each node in use, one cell per GPU
  GPUs       load and memory of each GPU and which processes (and projects) use it

options:
  -H, --hosts HOST ...        hosts to watch (the same as listing them first)
  -i, --interval SECONDS      redraw every SECONDS (default 1); Slurm is read every 10 s
  -p, --project NAME          show this project without asking ('none': all, no menu)
  -j, --jobs REGEX            only Slurm job names matching REGEX
      --once                  print one screen and exit (no menu: all, or --project)
      --color auto|always|never
      --no-color              same as --color never
      --ssh-mode MODE         auto (default), master or session: how one ssh connection is
                              kept per host. master = ssh ControlMaster (macOS, Linux);
                              session = one ssh kept open (any OS; the Windows default)
      --demo                  a made-up example on made-up machines
      --version

optional, a grid of runs:
  A project file (progress.json) can add a grid of every run with an ETA. It says where
  the runs are saved and which file means a run is done. Format:
  https://github.com/Tayyab-Tahir1/progress-watch#project-file
  It is used when you run progress in its folder, or for a project of the same name once
  registered with
    progress --register NAME /path/to/progress.json
      --list-projects         the registered project files

examples:
  progress hpc lab 1
  progress
  progress hpc --project sweep
  progress self
  progress --hosts "ssh -p 2222 me@10.0.0.5" hpc

keys: Ctrl-C quits.
"""


def list_projects() -> str:
    files = registered()
    rows = []
    for name, path in files.items():
        try:
            title = json.loads(path.read_text(encoding="utf-8")).get("title", "")
        except (OSError, ValueError, AttributeError):
            title = "(unreadable)"
        rows.append(f"  {name:<12} {title}\n  {'':<12} -> {path}")
    return (f"project files registered in {project.CONFIG_DIR}:\n" + ("\n".join(rows) or "  (none)")
            + "\n(projects of running jobs are found on their own and need no file)")


def setup_console() -> None:
    """Colours and cursor moves on Windows consoles, and UTF-8 bars on any output."""
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.WinDLL("kernel32")
            k.GetStdHandle.restype = ctypes.c_void_p
            k.GetStdHandle.argtypes = [ctypes.c_uint32]
            k.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            k.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            out, mode = k.GetStdHandle(ctypes.c_uint32(-11).value), ctypes.c_uint32()
            if k.GetConsoleMode(out, ctypes.byref(mode)):
                k.SetConsoleMode(out, mode.value | 0x0004)   # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        except (OSError, AttributeError):
            pass
    encoding = (getattr(sys.stdout, "encoding", None) or "").lower().replace("-", "")
    if sys.stdout is not None and encoding != "utf8":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="progress", add_help=False, usage=argparse.SUPPRESS)
    ap.add_argument("targets", nargs="*")
    ap.add_argument("-H", "--hosts", "--host", nargs="+", action="extend", default=[],
                    metavar="HOST")
    ap.add_argument("-i", "--interval", type=float, default=None, metavar="SECONDS")
    ap.add_argument("-p", "--project", metavar="NAME|FILE|none")
    ap.add_argument("-j", "--jobs", metavar="REGEX")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--ssh-mode", choices=MODES, default="auto")
    ap.add_argument("--list-projects", action="store_true")
    ap.add_argument("--register", nargs=2, metavar=("NAME", "FILE"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--version", action="store_true")
    ap.add_argument("-h", "--help", action="store_true")
    return ap


def build(args: argparse.Namespace) -> tuple[list[Host], float, tuple | None, list[str]]:
    """Hosts, refresh interval, the project file asked for (or in this folder), and the hosts
    given on the command line (to remember)."""
    given = split_targets(args.hosts) + split_targets(args.targets)
    interval = 1.0
    if given and re.fullmatch(r"\d+(\.\d+)?", given[-1]):
        interval = float(given.pop())                  # `--hosts hpc lab 1` as well
    if args.interval is not None:
        interval = args.interval
    if interval <= 0:
        raise SystemExit("progress: --interval must be above 0")
    found = find_config(args.project, Path.cwd())
    aliases = given or list(read_file(found).get("hosts", {})) or load_hosts() or [SELF]
    mode = default_mode() if args.ssh_mode == "auto" else args.ssh_mode
    hosts = [Host(a, "this machine" if a == SELF else ssh_target(a)[-1], mode=mode)
             for a in aliases]
    return hosts, interval, found, given


def read_file(found: tuple | None) -> dict:
    if not found:
        return {}
    try:
        return json.loads(found[0].read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"progress: cannot read {found[0]} ({e})") from None


def pick(args: argparse.Namespace, projects: list, hosts: list[Host], found: tuple | None,
         interactive: bool) -> set | None:
    """The projects to show: --project, a progress.json here, the menu, or all (None).
    A project file whose name matches no project found shows everything (with its grid)."""
    if args.project == "none":
        return None
    if found:
        key = name_key(found[1])
        return {key} if any(p.key == key for p in projects) else None
    if args.project:
        key = name_key(args.project)
        if any(p.key == key for p in projects):
            return {key}
        names = ", ".join(p.name for p in projects) or "none"
        raise SystemExit(f"progress: no project {args.project!r} on these hosts (found: {names})")
    present = [p for p in projects if p.hosts]
    if len(present) == 1:
        return {present[0].key}                        # the only one: shown with its grid
    if interactive and present:
        return choose(present, hosts)
    return None


def use_file(hosts: list[Host], path: Path, args) -> tuple:
    """A chosen project with a project file: its run grid, folders, labels and title."""
    cfg = read_file((path, ""))
    for h in hosts:
        hc = cfg.get("hosts", {}).get(h.alias, {})
        h.folder, h.workers = hc.get("dir"), hc.get("workers")
        h.label = hc.get("label", h.label)
    spec = UnitSpec.parse(cfg["units"]) if "units" in cfg else None
    return spec, cfg.get("title"), args.jobs or cfg.get("jobs")


def first_poll(hosts: list[Host], jobs: str | None, interval: float) -> dict:
    """One read of every host, together, to find the projects before anything is drawn.
    Waits up to 60 s; a slower host's thread is returned so its later polls wait for it."""
    print(f"reading {', '.join(h.label for h in hosts)} …", flush=True)
    threads = {h.alias: threading.Thread(target=poller, args=(h, None, jobs, interval,
                                                              threading.Event()),
                                         kwargs={"once": True}, daemon=True) for h in hosts}
    for th in threads.values():
        th.start()
    deadline = time.time() + 60
    for th in threads.values():
        th.join(max(0.0, deadline - time.time()))
    return threads


def after(first: threading.Thread, *args) -> None:
    """The regular polls of a host, once its first read is over (never two at a time)."""
    first.join()
    poller(*args)


def screen(draw, interval: float) -> None:
    """Redraw `draw()` every `interval` seconds until Ctrl-C."""
    sys.stdout.write("\033[?25l\033[2J")
    try:
        while True:
            sys.stdout.write("\033[H" + draw().replace("\n", "\033[K\n") + "\033[K\033[J")
            sys.stdout.flush()
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\n")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    setup_console()
    if argv[:1] == ["help"]:
        print(HELP)
        return 0
    args, unknown = parser().parse_known_args(argv)
    if args.help:
        print(HELP)
        return 0
    if unknown:
        print(f"progress: unknown option(s) {' '.join(unknown)}; see progress --help",
              file=sys.stderr)
        return 2
    if args.version:
        print(f"progress-watch {__version__}")
        return 0
    if args.list_projects:
        print(list_projects())
        return 0
    if args.register:
        print(register(*args.register))
        return 0
    color = {"always": True, "never": False}.get("never" if args.no_color else args.color,
                                                 sys.stdout.isatty())
    if args.demo:
        interval, start = args.interval or 1.0, time.time() - 300
        draw = lambda: frame(demo.hosts(time.time(), start), demo.SPEC,  # noqa: E731
                             demo.PROJECT["title"], interval, color)
        if args.once:
            print(draw())
        else:
            screen(draw, interval)
        return 0
    hosts, interval, found, given = build(args)
    if given:
        save_hosts(given)                              # `progress` alone reuses them next time
    stop = threading.Event()
    try:
        live = [h for h in hosts if connect(h)]        # passwords, one host after another
        first = first_poll(live, args.jobs, interval)
        files = registered()
        if found:
            files[found[1]] = found[0]
        projects = discover(hosts, files)
        selected = pick(args, projects, hosts, found,
                        sys.stdin.isatty() and sys.stdout.isatty() and not args.once)
        spec, title, jobs = None, None, args.jobs
        chosen = [p for p in projects if selected is not None and p.key in selected]
        grid = found[0] if found else chosen[0].file if len(chosen) == 1 else None
        if grid:
            spec, title, jobs = use_file(hosts, grid, args)
        title = "progress · " + (title or (", ".join(p.name for p in chosen) if chosen
                                           else "all projects"))
        draw = lambda c: frame(hosts, spec, title, interval, c, selected, files)  # noqa: E731
        if args.once:
            for h in live:
                after(first[h.alias], h, spec, jobs, interval, stop, True)
            print(draw(color))
            return 0
        for h in live:
            threading.Thread(target=after, args=(first[h.alias], h, spec, jobs, interval, stop),
                             daemon=True).start()
        screen(lambda: draw(color if args.color != "auto" or args.no_color else True), interval)
    except KeyboardInterrupt:                          # Ctrl-C at a password prompt or the menu
        print()
        return 130
    finally:
        stop.set()
        for h in hosts:
            disconnect(h)
    return 0
