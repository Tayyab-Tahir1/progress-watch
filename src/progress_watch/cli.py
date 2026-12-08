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

from . import __version__, demo
from .hosts import SELF, Host, connect, disconnect, poller, split_targets, ssh_target
from .project import CONFIG_DIR, UnitSpec, find_config, project_name
from .view import frame

HELP = f"""\
progress {__version__}: live, full-screen progress of jobs on one or more machines (read-only).

usage:
  progress --hosts HOST [HOST ...] [--interval SECONDS] [options]
  progress HOST [HOST ...] [SECONDS]                 short form, same thing
  progress --demo                                    a made-up example, no connection
  progress help | --help                             this help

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
      --list-projects         the registered projects
      --demo                  a made-up project on made-up machines
      --version

projects:
  A project file says where a project's result folders are on each host and which file
  marks a unit as started or done. Found by --project NAME|FILE, else progress.json in the
  current folder or a parent, else {CONFIG_DIR}/default.json. Format:
  https://github.com/Tayyab-Tahir1/progress-watch#project-file. Register one with
    ln -s /path/to/progress.json {CONFIG_DIR}/NAME.json
  and make it the default with
    ln -sfn NAME.json {CONFIG_DIR}/default.json

examples:
  progress --hosts hpc lab --interval 1
  progress hpc lab 1
  progress --hosts self --project none
  progress --hosts "ssh -p 2222 me@10.0.0.5" hpc
  progress --demo

keys: Ctrl-C quits.
"""


def list_projects() -> str:
    if not CONFIG_DIR.is_dir():
        return f"no projects registered ({CONFIG_DIR} does not exist)"
    rows = []
    for f in sorted(CONFIG_DIR.glob("*.json")):
        target = os.readlink(f) if f.is_symlink() else ""
        try:
            title = json.loads(f.read_text()).get("title", "")
        except (OSError, ValueError):
            title = "(unreadable)"
        rows.append(f"  {f.stem:<12} {title}" + (f"\n  {'':<12} -> {target}" if target else ""))
    return f"projects in {CONFIG_DIR}:\n" + ("\n".join(rows) or "  (none)")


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
    ap.add_argument("--list-projects", action="store_true")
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
    path = find_config(args.project, Path.cwd())
    cfg = json.loads(path.read_text()) if path else {}
    hcfg = cfg.get("hosts", {})
    aliases = split_targets(args.hosts) + words or list(hcfg) or [SELF]
    hosts = [Host(a, hcfg.get(a, {}).get("label", "this machine" if a == SELF else
                                         ssh_target(a)[-1][:20]),
                  hcfg.get(a, {}).get("dir"), hcfg.get(a, {}).get("workers")) for a in aliases]
    spec = UnitSpec.parse(cfg["units"]) if "units" in cfg else None
    title = cfg.get("title", "progress") + (f"  [{project_name(path)}]" if path else "")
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
    live = [h for h in hosts if connect(h)]            # passwords, one host after another
    try:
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
    finally:
        stop.set()
        for h in hosts:
            disconnect(h)
    return 0
