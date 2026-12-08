"""Drawing one screen: the projects, the run grid of a project file, then each host's jobs,
nodes and GPUs (only those of the chosen projects, when some were chosen)."""
from __future__ import annotations

import re
import shutil
import statistics
import time

from .discover import Project, discover, job_project
from .hosts import Host, node_names
from .project import UnitSpec

RATE_WINDOW = 1800.0                    # the ETA uses the completions of the last 30 min
MAX_TASKS = 12                          # running Slurm tasks listed per host
COLOR = {"g": "\033[32m", "y": "\033[33m", "r": "\033[31m", "c": "\033[36m", "m": "\033[35m",
         "d": "\033[2m", "b": "\033[1m", "0": "\033[0m"}


def clock(sec: float | None) -> str:
    if sec is None or sec != sec or sec in (float("inf"), float("-inf")):
        return "--"
    m, s = divmod(int(max(sec, 0)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


class Paint:
    def __init__(self, on: bool) -> None:
        self.on = on

    def __call__(self, color: str, text: str) -> str:
        return f"{COLOR[color]}{text}{COLOR['0']}" if self.on else text

    def bar(self, frac: float, width: int, color: str = "g") -> str:
        frac = min(max(frac, 0.0), 1.0)
        full, rem = divmod(frac * width, 1)
        part = " ▏▎▍▌▋▊▉"[int(rem * 8)] if full < width else ""
        filled = "█" * int(full) + (part if part.strip() else "")
        return self(color, filled) + self("d", "·" * (width - len(filled)))


def merged(hosts: list[Host]) -> dict:
    """Units of all hosts; a unit on several hosts keeps its most advanced state."""
    out = {}
    for h in hosts:
        with h.lock:
            for k, u in h.units.items():
                if k not in out or u["rank"] < out[k]["rank"]:
                    out[k] = {**u, "host": h}
    return out


def _rate(hosts: list[Host]) -> float:
    rate = 0.0
    for h in hosts:
        hu = list(h.units.values())
        recent = [u for u in hu if "end" in u and h.now - u["end"] < RATE_WINDOW]
        span = min(RATE_WINDOW, h.now - min((u["start"] for u in hu), default=h.now))
        rate += len(recent) / span if span > 60 else 0.0
    return rate


def unit_view(p: Paint, spec: UnitSpec, hosts: list[Host], cols: int) -> list[str]:
    units = merged(hosts)
    keys = spec.expected() or sorted(units)
    top = spec.states[0]["name"]
    state = {k: units[k]["state"] if k in units else "queued" for k in keys}
    n_done, n_all = sum(s == top for s in state.values()), len(keys)
    rate = _rate(hosts)
    starts = [u["start"] for u in units.values()]
    elapsed = max(h.now for h in hosts) - min(starts) if starts else 0.0
    eta = (n_all - n_done) / rate if rate > 0 else None
    w = max(16, min(60, cols - 78))
    frac = n_done / n_all if n_all else 0.0
    out = [f"{p('b', 'OVERALL')}  {p.bar(frac, w)}  {n_done:4d}/{n_all:<4d} {100 * frac:5.1f}%"
           f"   elapsed {clock(elapsed)}   ETA {clock(eta)}   "
           + p("d", f"{60 * rate:.1f} units/min"), ""]
    ri = spec.fields.index(spec.rows)
    ci = spec.fields.index(spec.columns) if spec.columns in spec.fields else None
    row_vals = list(dict.fromkeys(k[ri] for k in keys))
    col_vals = list(dict.fromkeys(k[ci] for k in keys)) if ci is not None else []
    w = max(10, min(36, cols - 34 - 10 * len(col_vals)))
    rw = max(8, max((len(v) for v in row_vals), default=8) + 1)
    out.append(p("b", f"{spec.rows.upper():<{rw}} {'PROGRESS':<{w + 13}}"
                      + "".join(f"{v[:9]:>10}" for v in col_vals) + "   RUN"))
    for rv in row_vals:
        ks = [k for k in keys if k[ri] == rv]
        d = sum(state[k] == top for k in ks)
        run_n = sum(state[k] not in (top, "queued") for k in ks)
        cells = ""
        for cv in col_vals:
            ck = [k for k in ks if k[ci] == cv]
            cd = sum(state[k] == top for k in ck)
            color = "g" if cd == len(ck) else "y" if any(state[k] != "queued" for k in ck) else "d"
            cells += p(color, f"{cd:>6}/{len(ck):<3}")
        out.append(f"{rv:<{rw}} {p.bar(d / len(ks), w)} {d:4d}/{len(ks):<4d}"
                   f"{100 * d / len(ks):3.0f}%{cells}   " + p("y" if run_n else "d", f"{run_n:>3}"))
    out += ["", *running_view(p, spec, units, top, ci)]
    return out


def running_view(p: Paint, spec: UnitSpec, units: dict, top: str, ci) -> list[str]:
    running = sorted(((k, u) for k, u in units.items() if u["state"] != top),
                     key=lambda x: x[1]["start"])
    out = [p("b", f"RUNNING ({len(running)})")]
    uw = max(24, len(spec.template) + 4)
    if running:
        out.append(p("d", f"{'MACHINE':<12}{'UNIT':<{uw}}{'STATE':<9}{'ELAPSED':>8}   ESTIMATE"))
    for k, u in running:
        h = u["host"]
        el = h.now - u["start"]
        done = [(kk, x) for kk, x in h.units.items() if x.get("seconds", 0) > 0]
        same = [x["seconds"] for kk, x in done if ci is not None and kk[ci] == k[ci]]
        ref = statistics.median(same or [x["seconds"] for _, x in done]) if done else None
        est = (f"{p.bar(el / ref, 16, 'y')} ~{min(99, 100 * el / ref):3.0f}%" if ref
               else p("d", "(no finished unit on this machine yet)"))
        if ref and el > 3 * ref:
            est += "  " + p("r", "slow?")
        out.append(f"{h.label[:11]:<12}{' '.join(k):<{uw}}{u['state']:<9}{clock(el):>8}   {est}")
    return out


def gpu_strip(p: Paint, n: int, busy: list[int], mine: set[int]) -> str:
    """One cell per GPU: █ yours, ▓ someone else's, ░ free."""
    cells = []
    for i in range(n):
        cells.append(p("g", "█") if i in mine else p("m", "▓") if i in busy else p("d", "░"))
    return "".join(cells)


def projects_view(p: Paint, projects: list[Project], cols: int) -> list[str]:
    """One line per project: Slurm tasks done/total with an ETA, and what runs where."""
    if not projects:
        return []
    out = [p("b", "PROJECTS")]
    nw = max(8, min(24, max(len(x.name) for x in projects) + 2))
    w = max(10, min(24, cols - 110))
    for x in projects[:10]:
        line = f"  {x.name[:nw - 1]:<{nw}}"
        total = sum(x.total(k) for k in ("done", "running", "pending", "failed"))
        if total:
            rate = x.rate()
            left = x.total("running") + x.total("pending")
            busy = left or x.total("procs")                # GPU processes have no total
            eta = clock(left / rate) if rate > 0 and left else "--" if busy else "done"
            line += (f"{p.bar(x.total('done') / total, w)} {x.total('done'):4d}/{total:<4d}"
                     f"  ETA {eta:<8} ")
        line += x.summary(short=True) if x.active else p("d", x.summary(short=True))
        out.append(line)
    if len(projects) > 10:
        out.append(p("d", f"  + {len(projects) - 10} more project(s)"))
    return out


def chosen(key: str, selected: set | None) -> bool:
    return selected is None or key in selected


def slurm_view(p: Paint, h: Host, cols: int, selected: set | None = None) -> list[str]:
    out = []
    w = max(10, min(30, cols - 60))
    jobs = {n: c for n, c in h.jobs.items() if chosen(job_project(h, n)[0], selected)}
    tasks = [t for t in h.tasks if chosen(t.project[0] or job_project(h, t.name)[0], selected)]
    active = {n: c for n, c in jobs.items() if c["running"] or c["pending"] or c["failed"]}
    finished = sorted(n for n in jobs if n not in active)
    for name, c in sorted(active.items()):
        total = sum(c.values()) - c["cancelled"]
        frac = c["done"] / total if total else 0.0
        fail = p("r", f"  failed {c['failed']}") if c["failed"] else ""
        out.append(f"  {name[:28]:<28} {p.bar(frac, w)} {c['done']:4d}/{total:<4d}"
                   f"  run {c['running']:<3} pend {c['pending']:<4}{fail}")
    if finished:
        out.append(p("d", f"  + {len(finished)} finished job name(s), all done"))
    if tasks:
        out.append(p("d", f"  {'TASK':<16}{'JOB':<28}{'NODE':<12}{'GPU':<22}{'ELAPSED':>9}"))
        for t in tasks[:MAX_TASKS]:
            gpu = (f"{t.gpu_type} ×{t.gpu_count}" + (f"  #{','.join(map(str, t.gpu_idx))}"
                                                     if t.gpu_idx else "")) if t.gpu_count else "-"
            out.append(f"  {t.task[:15]:<16}{t.name[:27]:<28}{t.node[:11]:<12}"
                       f"{p('g', f'{gpu:<22}')}{t.elapsed:>9}")
        if len(tasks) > MAX_TASKS:
            out.append(p("d", f"  + {len(tasks) - MAX_TASKS} more running task(s)"))
    used = {name for t in tasks for name in node_names(t.node)}
    nodes = [n for n in h.nodes if selected is None or n.name in used]
    if nodes:
        mine = {}
        for t in tasks:
            mine.setdefault(t.node, set()).update(t.gpu_idx)
        out.append(p("d", f"  {'NODE':<12}{'GPUS':<14}USE   ")
                   + p("g", "█") + p("d", " yours  ") + p("m", "▓") + p("d", " others  ")
                   + p("d", "░ free"))
        for n in nodes:
            yours = mine.get(n.name, set())
            out.append(f"  {n.name[:11]:<12}{f'{n.gpu_type} ×{n.total}':<14}"
                       f"{gpu_strip(p, n.total, n.busy, yours)}  "
                       f"{len(n.busy)}/{n.total} busy, yours {len(yours)}")
    return out


def gpu_view(p: Paint, h: Host, selected: set | None = None) -> list[str]:
    """Each GPU with its processes: the chosen projects' named (with the project), the rest
    counted as other."""
    out = []
    for g in h.gpus:
        names, others = {}, 0
        for proc in g.procs:
            if proc.mine and chosen(proc.project[0], selected):
                label = f"{proc.name} ({proc.project[1]})" if proc.project[1] else proc.name
                names[label] = names.get(label, 0) + 1
            else:
                others += 1
        shown = [f"{n} ×{c}" if c > 1 else n for n, c in names.items()]
        procs = "  " + (", ".join(shown) if shown else "")
        if others:
            procs += p("d", f"{', ' if shown else ''}{others} other")
        if not g.procs:
            procs = "  " + p("d", "idle")
        out.append(f"  GPU{g.index:<2} {g.name[:14]:<14} {p.bar(g.util / 100, 12, 'c')} {g.util:3d}%"
                   f"  mem {g.used_gb:4.1f}/{g.total_gb:.1f} GB{procs}")
    if h.gpu and h.workers and h.n_procs is not None:
        out.append(p("d", f"  workers: {h.n_procs}"))
    return out


def host_view(p: Paint, hosts: list[Host], spec: UnitSpec | None, cols: int,
              selected: set | None = None) -> list[str]:
    out = [p("b", "MACHINES")]
    lw = max(10, max(len(h.label) for h in hosts) + 2)
    for h in hosts:
        with h.lock:
            kinds = ", ".join(k for k, on in (("slurm", h.slurm), ("gpu", h.gpu)) if on)
            where = h.alias if len(h.alias) <= 24 else h.alias[:23] + "…"
            tag = f"[{where}: {kinds}]" if kinds else f"[{where}]"
            age = time.time() - h.polled if h.polled else None
            status = (p("r", f"error: {h.error}") if h.error else
                      p("d", f"{age:.0f}s ago") if age is not None else p("d", "connecting…"))
            head = f"{h.label:<{lw}}{p('d', tag)}  "
            if spec and h.folder:
                top = spec.states[0]["name"]
                hd = [u for u in h.units.values() if u["state"] == top]
                devs = {}
                for u in hd:
                    if u.get("device"):
                        name = u["device"].replace("NVIDIA ", "").replace("GeForce ", "").split("-")[0]
                        devs[name] = devs.get(name, 0) + 1
                head += (f"done {len(hd)}  unit-h {sum(u.get('seconds', 0) for u in hd) / 3600:.2f}"
                         + (f"  [{', '.join(f'{d} x{n}' for d, n in sorted(devs.items()))}]"
                            if devs else ""))
            out.append(f"{head}  {status}")
            out += slurm_view(p, h, cols, selected) + gpu_view(p, h, selected)
    return out


def frame(hosts: list[Host], spec: UnitSpec | None, title: str, interval: float,
          color: bool = True, selected: set | None = None, files: dict | None = None) -> str:
    p = Paint(color)
    cols = shutil.get_terminal_size((120, 40)).columns
    out = [f"{p('b', title)}   {time.strftime('%H:%M:%S')}   refresh {interval:g}s   "
           + p("d", "(Ctrl-C quits)"), ""]
    projects = [x for x in discover(hosts, files) if chosen(x.key, selected)
                and (x.hosts or selected is not None)]
    if projects:
        out += projects_view(p, projects, cols) + [""]
    if spec and any(h.folder for h in hosts):         # only hosts with project folders
        out += unit_view(p, spec, hosts, cols) + [""]
    out += host_view(p, hosts, spec, cols, selected)
    return "\n".join(cut(line, cols) for line in out)


def cut(line: str, cols: int) -> str:
    """Cut a coloured line to `cols` visible characters."""
    if len(re.sub(r"\033\[[0-9;]*m", "", line)) <= cols:
        return line
    out, n, i = "", 0, 0
    while i < len(line) and n < cols - 1:
        if line[i] == "\033":
            j = line.index("m", i) + 1
            out, i = out + line[i:j], j
            continue
        out, n, i = out + line[i], n + 1, i + 1
    return out + "…" + (COLOR["0"] if "\033" in line else "")
