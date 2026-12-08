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
from .hosts import SELF, Host, connect, disconnect, poller, split_targets, ssh_target
from .project import CONFIG_DIR, UnitSpec, find_config, pointer, register, set_default
from .transport import MODES, default_mode
from .view import frame

HELP = f"""\
progress {__version__}: live, full-screen progress of jobs on one or more machines (read-only).

usage:
  progress --hosts HOST [HOST ...] [--interval SECONDS] [options]
  progress HOST [HOST ...] [SECONDS]                 short form, same thing
  progress --demo                                    a made-up example, no connection
  progress help | --help                             this help

  It only reads: nothing is installed on the hosts and nothing in your code changes. Slurm
  jobs and GPUs are found on their own; a project file (optional, below) adds your runs.

hosts (any mix):
  hpc lab                     ssh aliases from ~/.ssh/config
  me@10.0.0.5  me@box:2222    user@host, optionally :port
  "ssh -p 2222 -i ~/key me@box"
                              a full ssh command, quoted, as one host
  self                        this machine, without ssh
  With no host: the project's hosts, else self.

passwords:
  Before the screen starts, one ssh connection per host is opened in this terminal. A host
  without a saved key asks for its password here, once, one host after another; every
  refresh reuses that connection, and the connections opened here are closed on exit.
  Runs on macOS, Linux and Windows (Windows 10 or newer, with its built-in OpenSSH client).
  Remote hosts need bash (Linux or macOS).

what is shown, per host (found automatically):
  Slurm      your job arrays per job name: done/total bar, running, pending, failed;
             every running task with its node, GPU type, count and GPU index;
             every node in use with one cell per GPU: yours, someone else's, or free
  NVIDIA     load and memory of each GPU, and which processes run on it
  project    with a project file: an overall bar with ETA, a grid of units (rows x columns),
             and every running unit with its elapsed time and an estimated bar

options:
  -H, --hosts HOST ...        hosts to watch (see above)
  -i, --interval SECONDS      redraw every SECONDS (default 1); Slurm is read every 10 s
  -p, --project NAME|FILE     project file; 'none' turns the project view off
  -j, --jobs REGEX            only Slurm job names matching REGEX
      --once                  print one screen and exit
      --color auto|always|never
      --no-color              same as --color never
      --ssh-mode MODE         auto (default), master or session: how one ssh connection is
                              kept per host. master = ssh ControlMaster (macOS, Linux);
                              session = one ssh kept open (any OS; the Windows default)
      --list-projects         the registered projects
      --register NAME FILE    register a project file under NAME
      --set-default NAME      the project used when no other is found
      --demo                  a made-up project on made-up machines
      --version

projects:
  A project file (JSON) says where a project's result folders are on each host and which
  file marks a unit as started or done. Found by --project NAME|FILE, else progress.json in
  the current folder or a parent, else the default project. Format:
  https://github.com/Tayyab-Tahir1/progress-watch#project-file
    progress --register sweep /path/to/progress.json
    progress --set-default sweep
  Registrations are kept in {CONFIG_DIR}.

examples:
  progress --hosts hpc lab --interval 1
  progress hpc lab 1
  progress --hosts self --project none
  progress --hosts "ssh -p 2222 me@10.0.0.5" hpc
  progress --demo

keys: Ctrl-C quits.
"""


def list_projects() -> str:
    CONFIG_DIR = project.CONFIG_DIR                  # read now, so tests can move it
    if not CONFIG_DIR.is_dir():
        return f"no projects registered ({CONFIG_DIR} does not exist)"
    rows = []
    for f in sorted(CONFIG_DIR.glob("*.json")):
        ref = pointer(f)
        target = (os.readlink(f) if f.is_symlink() else ref.get("project_file")
                  or (f"{ref['default']}.json" if "default" in ref else ""))
        try:
            title = "" if "default" in ref else json.loads(
                Path(ref.get("project_file", f)).read_text(encoding="utf-8")).get("title", "")
        except (OSError, ValueError, AttributeError):
            title = "(unreadable)"
        rows.append(f"  {f.stem:<12} {title}" + (f"\n  {'':<12} -> {target}" if target else ""))
    return f"projects in {CONFIG_DIR}:\n" + ("\n".join(rows) or "  (none)")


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
    ap.add_argument("-H", "--hosts", nargs="+", action="extend", default=[], metavar="HOST")
    ap.add_argument("-i", "--interval", type=float, default=None, metavar="SECONDS")
    ap.add_argument("-p", "--project", metavar="NAME|FILE|none")
    ap.add_argument("-j", "--jobs", metavar="REGEX")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--ssh-mode", choices=MODES, default="auto")
    ap.add_argument("--list-projects", action="store_true")
    ap.add_argument("--register", nargs=2, metavar=("NAME", "FILE"))
    ap.add_argument("--set-default", metavar="NAME")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--version", action="store_true")
    ap.add_argument("-h", "--help", action="store_true")
    return ap


def build(args: argparse.Namespace) -> tuple[list[Host], UnitSpec | None, str, float, str | None]:
    words = split_targets(args.targets)
    interval = 1.0
    if words and re.fullmatch(r"\d+(\.\d+)?", words[-1]):
        interval = float(words.pop())
    if args.interval is not None:
        interval = args.interval
    if interval <= 0:
        raise SystemExit("progress: --interval must be above 0")
    found = find_config(args.project, Path.cwd())
    try:
        cfg = json.loads(found[0].read_text(encoding="utf-8")) if found else {}
    except ValueError as e:
        raise SystemExit(f"progress: {found[0]} is not valid JSON ({e})") from None
    hcfg = cfg.get("hosts", {})
    aliases = split_targets(args.hosts) + words or list(hcfg) or [SELF]
    mode = default_mode() if args.ssh_mode == "auto" else args.ssh_mode
    hosts = [Host(a, hcfg.get(a, {}).get("label", "this machine" if a == SELF else
                                         ssh_target(a)[-1][:20]),
                  hcfg.get(a, {}).get("dir"), hcfg.get(a, {}).get("workers"), mode=mode)
             for a in aliases]
    spec = UnitSpec.parse(cfg["units"]) if "units" in cfg else None
    title = cfg.get("title", "progress") + (f"  [{found[1]}]" if found else "")
    return hosts, spec, title, interval, args.jobs or cfg.get("jobs")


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
    if args.register or args.set_default:
        if args.register:
            print(register(*args.register))
        if args.set_default:
            print(set_default(args.set_default))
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
    hosts, spec, title, interval, jobs = build(args)
    stop = threading.Event()
    try:
        live = [h for h in hosts if connect(h)]        # passwords, one host after another
        if args.once:
            for h in live:
                poller(h, spec, jobs, interval, stop, once=True)
            print(frame(hosts, spec, title, interval, color))
            return 0
        for h in live:
            threading.Thread(target=poller, args=(h, spec, jobs, interval, stop),
                             daemon=True).start()
        screen(lambda: frame(hosts, spec, title, interval,
                             color if args.color != "auto" or args.no_color else True), interval)
    except KeyboardInterrupt:                          # Ctrl-C at a password prompt
        print()
        return 130
    finally:
        stop.set()
        for h in hosts:
            disconnect(h)
    return 0
