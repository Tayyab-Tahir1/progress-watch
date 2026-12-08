"""Projects found on the hosts, with nothing to set up: Slurm jobs by the folder they were
submitted from, GPU processes by the folder they run in; plus registered project files. And
the start-up menu that asks which of them to show."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .hosts import Host
from .project import name_key

RATE_WINDOW = 1800.0                    # ETAs use the completions of the last 30 min
KINDS = ("done", "running", "pending", "failed", "cancelled", "procs")


@dataclass
class Project:
    key: str
    name: str
    hosts: dict = field(default_factory=dict)          # host label -> counts by KINDS
    ends: dict = field(default_factory=dict)           # host label -> (clock now, [end times])
    file: Path | None = None                           # a project file with a run grid

    def total(self, kind: str) -> int:
        return sum(c[kind] for c in self.hosts.values())

    @property
    def active(self) -> bool:
        return any(self.total(k) for k in ("running", "pending", "procs"))

    def rate(self) -> float:
        """Slurm tasks completed per second, over the last RATE_WINDOW."""
        out = 0.0
        for now, ends in self.ends.values():
            recent = [e for e in ends if 0 <= now - e < RATE_WINDOW] if now > 0 else []
            span = now - min(recent) if recent else 0.0
            out += len(recent) / span if len(recent) >= 2 and span > 60 else 0.0
        return out

    def summary(self, short: bool = False) -> str:
        """'cluster: 2 running, 49 pending, 75 done · beast: 2 on GPUs'; short leaves out done
        (the bar shows it) and shortens the words."""
        kinds = ("running", "pending", "failed") if short else ("running", "pending", "done",
                                                                 "failed")
        word = {"running": "run", "pending": "pend"} if short else {}
        parts = []
        for label, c in self.hosts.items():
            bits = [f"{c[k]} {word.get(k, k)}" for k in kinds if c[k]]
            if c["procs"]:
                bits.append(f"{c['procs']} on GPU" + ("" if short else "s"))
            if bits:
                parts.append(f"{label}: {', '.join(bits)}")
        return (" · " if not short else "   ").join(parts) or (
            "project file only" if self.file else "finished" if short else "nothing now")


def job_project(h: Host, job: str) -> tuple[str, str]:
    """(key, name) of a Slurm job: from its folder, else its own name."""
    key, name = h.job_info.get(job, {}).get("project", ("", ""))
    return (key, name) if key else (name_key(job), job)


def discover(hosts: list[Host], files: dict | None = None) -> list[Project]:
    """Every project on the hosts, active ones first."""
    found: dict[str, Project] = {}

    def get(key: str, name: str, h: Host | None = None) -> Project:
        p = found.get(key)
        if p is None:
            p = found[key] = Project(key, name)
        elif len(name) < len(p.name) and h is not None:
            p.name = name                              # 'V_actual' rather than 'V_actual_HPC'
        if h is not None:
            p.hosts.setdefault(h.label, dict.fromkeys(KINDS, 0))
        return p

    for h in hosts:
        with h.lock:
            for job, counts in h.jobs.items():
                p = get(*job_project(h, job), h)
                for k, n in counts.items():
                    p.hosts[h.label][k] += n
                ends = h.job_info.get(job, {}).get("ends", [])
                p.ends.setdefault(h.label, (h.slurm_now, []))[1].extend(ends)
            for g in h.gpus:
                for proc in g.procs:
                    if proc.mine and proc.project[0]:
                        get(*proc.project, h).hosts[h.label]["procs"] += 1
    for name, path in (files or {}).items():
        get(name_key(name), name).file = path
    return sorted(found.values(), key=lambda p: (not p.active, p.name.lower()))


def choose(projects: list[Project], hosts: list[Host], ask=input) -> set | None:
    """Ask which projects to show; None means all."""
    print(f"\nProjects on {', '.join(h.label for h in hosts)}:")
    width = max(len(p.name) for p in projects) + 2
    for i, p in enumerate(projects, 1):
        grid = "  [run grid]" if p.file else ""
        print(f"  {i:>2}  {p.name:<{width}}{p.summary()}{grid}")
    while True:
        try:
            answer = ask("Show which? A number, several like 1,3, or Enter for all: ").strip()
        except EOFError:
            return None
        if answer.lower() in ("", "a", "all"):
            return None
        picks = [x.strip() for x in answer.replace(" ", ",").split(",") if x.strip()]
        if picks and all(x.isascii() and x.isdecimal() and 1 <= int(x) <= len(projects)
                         for x in picks):
            return {projects[int(x) - 1].key for x in picks}
        print(f"  please answer with numbers from 1 to {len(projects)}, or press Enter")
