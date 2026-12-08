"""Hosts: ssh connections, probing, and polling of unit folders, Slurm and NVIDIA GPUs."""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .project import UnitSpec, expand, jpath

SELF = "self"
MUX = ["-o", "ControlPath=/tmp/progress-ssh-%C", "-o", "ControlPersist=600",
       "-o", "ConnectTimeout=10", "-o", "LogLevel=ERROR"]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=auto", *MUX]   # polls never prompt
SLURM_EVERY, GPU_EVERY, SACCT_HOURS = 10.0, 2.0, 48
FAILED = ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE")


def ssh_target(text: str) -> list[str]:
    """'hpc' -> ['hpc']; 'me@box:2222' -> ['-p', '2222', 'me@box'];
    'ssh -p 2 me@b' -> ['-p', '2', 'me@b']."""
    if text.startswith("ssh "):
        return shlex.split(text)[1:]
    m = re.fullmatch(r"(?P<dest>(?:[^@\s]+@)?[^:@\s]+):(?P<port>\d+)", text)
    return ["-p", m["port"], m["dest"]] if m else [text]


def split_targets(args: list[str]) -> list[str]:
    """Arguments to hosts: a quoted "ssh ..." stays whole, other arguments split on spaces."""
    out = []
    for a in args:
        out += [a.strip()] if a.strip().startswith("ssh ") else a.split()
    return out


def short_gpu(name: str) -> str:
    """'NVIDIA A100-SXM4-40GB' -> 'A100'; 'NVIDIA GeForce RTX 2080 Ti' -> 'RTX 2080 Ti'."""
    return name.replace("NVIDIA ", "").replace("GeForce ", "").split("-")[0].strip()


@dataclass
class Gpu:
    index: str
    name: str
    util: int
    used_gb: float
    total_gb: float
    procs: list = field(default_factory=list)          # (pid, command, memory GB)


@dataclass
class Task:
    """A running Slurm task and the GPUs it holds."""

    task: str
    name: str
    elapsed: str
    node: str
    gpu_type: str = ""
    gpu_count: int = 0
    gpu_idx: list = field(default_factory=list)


@dataclass
class Node:
    """A Slurm node in use: its GPUs, and which indices are busy (by anyone)."""

    name: str
    gpu_type: str
    total: int
    busy: list


@dataclass
class Host:
    alias: str
    label: str
    folder: str | None = None
    workers: str | None = None
    slurm: bool = False
    gpu: bool = False
    probed: bool = False
    units: dict = field(default_factory=dict)
    records: dict = field(default_factory=dict)
    now: float = 0.0
    polled: float = 0.0
    error: str = ""
    jobs: dict = field(default_factory=dict)
    tasks: list = field(default_factory=list)
    nodes: list = field(default_factory=list)
    gpus: list = field(default_factory=list)
    n_procs: int | None = None
    opened: bool = False                               # this run opened the ssh connection
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def target(self) -> list[str]:
        return ssh_target(self.alias)


# ── connections ─────────────────────────────────────────────────────────────────
def connect(h: Host) -> bool:
    """Open the shared ssh connection in the terminal (a password is asked here, once)."""
    if h.alias == SELF:
        return True
    if subprocess.run(["ssh", *MUX, "-O", "check", *h.target], capture_output=True).returncode == 0:
        return True                                    # already open
    print(f"connecting to {h.label} ({' '.join(h.target)}) …", flush=True)
    h.opened = subprocess.run(["ssh", "-o", "ControlMaster=yes", *MUX, "-fN", *h.target]).returncode == 0
    if not h.opened:
        h.error = "could not connect (wrong password, host down, or no route)"
    return h.opened


def disconnect(h: Host) -> None:
    if h.opened:
        subprocess.run(["ssh", *MUX, "-O", "exit", *h.target], capture_output=True)


def run(host: Host, command: str, timeout: float = 30.0) -> str:
    argv = ["bash", "-c", command] if host.alias == SELF else SSH + host.target + [command]
    r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if r.returncode == 255 and host.alias != SELF:
        raise RuntimeError("connection lost; a password host needs progress restarted")
    if r.returncode != 0:
        raise RuntimeError((r.stderr.strip().splitlines() or [f"exit {r.returncode}"])[-1])
    return r.stdout


def probe(h: Host) -> None:
    out = run(h, "command -v squeue >/dev/null 2>&1 && echo SLURM; "
                 "nvidia-smi -L 2>/dev/null | grep -q '^GPU [0-9]' && echo GPU; true")
    h.slurm, h.gpu, h.probed = "SLURM" in out, "GPU" in out, True


# ── project units ───────────────────────────────────────────────────────────────
def list_units_ssh(h: Host, spec: UnitSpec) -> tuple[list, float]:
    names = " -o ".join(f"-name {shlex.quote(f)}" for f in spec.files()) or "-false"
    out = run(h, f"cd {h.folder}/{spec.root} 2>/dev/null && find . -mindepth {spec.depth} "
                 f"-maxdepth {spec.depth + 1} \\( -type d -o {names} \\) -printf '%y %T@ %P\\n' "
                 f"2>/dev/null; echo NOW $(date +%s)")
    now, rows = time.time(), []
    for line in out.splitlines():
        if line.startswith("NOW "):
            now = float(line.split()[1])
        elif line.count(" ") >= 2:
            kind, mtime, rel = line.split(" ", 2)
            rows.append((kind, float(mtime), rel))
    return rows, now


def list_units_self(h: Host, spec: UnitSpec) -> tuple[list, float]:
    base = Path(os.path.expanduser(h.folder)) / spec.root
    rows = []
    for d in base.glob("/".join(["*"] * spec.depth)):
        if d.is_dir():
            rows.append(("d", d.stat().st_mtime, d.relative_to(base).as_posix()))
            for f in spec.files():
                if (d / f).is_file():
                    rows.append(("f", (d / f).stat().st_mtime, (d / f).relative_to(base).as_posix()))
    return rows, time.time()


def read_records(h: Host, spec: UnitSpec, rels: list[str]) -> None:
    if h.alias == SELF:
        base = Path(os.path.expanduser(h.folder)) / spec.root
        for rel in rels:
            try:
                h.records[rel] = json.loads((base / rel).read_text())
            except (OSError, ValueError):
                pass                                   # being written: read again later
        return
    for i in range(0, len(rels), 60):
        batch = rels[i:i + 60]
        out = run(h, f"cd {h.folder}/{spec.root} && for f in {' '.join(map(shlex.quote, batch))}; "
                     f"do tr -d '\\n' < \"$f\"; echo; done")
        for rel, line in zip(batch, out.splitlines()):
            try:
                h.records[rel] = json.loads(line)
            except ValueError:
                pass


def unit_states(h: Host, spec: UnitSpec, rows: list) -> dict:
    """key -> {state, rank, start, since?, end?, seconds?, device?} from the listing."""
    seen = {}
    for kind, mtime, rel in rows:
        parts = rel.split("/")
        if kind == "d" and len(parts) == spec.depth:
            k = spec.key(rel)
            if k:
                seen.setdefault(k, {})["/dir"] = (mtime, rel)
        elif kind == "f" and len(parts) == spec.depth + 1:
            k = spec.key("/".join(parts[:-1]))
            if k:
                seen.setdefault(k, {})[parts[-1]] = (mtime, rel)
    read_records(h, spec, [rel for files in seen.values() for f, (_, rel) in files.items()
                           if f != "/dir" and rel not in h.records])
    units = {}
    for k, files in seen.items():
        for i, st in enumerate(spec.states):
            if st.get("dir"):
                if "/dir" in files:
                    units[k] = {"state": st["name"], "start": files["/dir"][0], "rank": i}
                    break
                continue
            if st["file"] not in files:
                continue
            mtime, rel = files[st["file"]]
            rec = h.records.get(rel)
            if st.get("where") and (rec is None or any(jpath(rec, p) != v
                                                       for p, v in st["where"].items())):
                continue
            u = {"state": st["name"], "rank": i, "since": mtime, "start": mtime}
            if st.get("elapsed_before") and rec is not None:
                u["start"] = mtime - float(jpath(rec, st["elapsed_before"]) or 0.0)
            if i == 0:
                secs = sum(float(jpath(rec, p) or 0.0) for p in spec.seconds) if rec else 0.0
                u.update(end=mtime, seconds=secs,
                         start=mtime - secs if secs else files.get("/dir", (mtime,))[0],
                         device=str(jpath(rec, spec.device)) if spec.device and rec else "")
            units[k] = u
            break
    return units


def poll_units(h: Host, spec: UnitSpec) -> None:
    rows, now = (list_units_self if h.alias == SELF else list_units_ssh)(h, spec)
    units = unit_states(h, spec, rows)
    with h.lock:
        h.units, h.now, h.polled = units, now, time.time()


# ── Slurm ───────────────────────────────────────────────────────────────────────
def _brackets(task: str) -> list[str]:
    """'5' -> ['5']; '[5,10-12%4]' -> ['5', '10', '11', '12']."""
    task = task.strip("[]").split("%")[0]
    return expand(task) if task else []


def _idx(text: str) -> list[int]:
    """'0-2,5' -> [0, 1, 2, 5]; 'N/A' or '' -> []."""
    return [int(i) for i in expand(text)] if re.fullmatch(r"[\d,\-]+", text or "") else []


def parse_gres(text: str) -> tuple[str, int, list[int]]:
    """'gpu:A100:1(IDX:4)' -> ('A100', 1, [4]); 'gpu:2(IDX:0-1),mps:0' -> ('', 2, [0, 1])."""
    m = re.search(r"gpu(?::([A-Za-z][^:(,]*))?:(\d+)(?:\(IDX:([^)]*)\))?", text or "")
    return (m.group(1) or "", int(m.group(2)), _idx(m.group(3) or "")) if m else ("", 0, [])


def parse_slurm(squeue: str, sacct: str, pattern: str | None) -> tuple[dict, list]:
    """Per job name: task counts by state; running tasks as (task, name, elapsed, node, jobid)."""
    tasks, running = {}, []
    for line in sacct.splitlines():
        p = line.split("|")
        if len(p) < 3 or "." in p[0]:
            continue
        jid, name, state = p[0], p[1], (p[2].split() or ["?"])[0]
        if state == "PENDING":
            continue                                   # squeue lists pending tasks one by one
        base, _, idx = jid.partition("_")
        for t in (_brackets(idx) if idx else [""]):
            tasks[f"{base}_{t}"] = (name, state)
    for line in squeue.splitlines():
        p = line.split("|")
        if len(p) < 5:
            continue
        jid, name, state, elapsed, node = p[:5]
        tasks[jid if "_" in jid else f"{jid}_"] = (name, state)
        if state == "RUNNING":
            running.append((jid, name, elapsed, node, p[5] if len(p) > 5 else jid))
    jobs = {}
    for name, state in tasks.values():
        if pattern and not re.search(pattern, name):
            continue
        c = jobs.setdefault(name, {"done": 0, "running": 0, "pending": 0, "failed": 0,
                                   "cancelled": 0})
        key = ("done" if state == "COMPLETED" else "running" if state in ("RUNNING", "COMPLETING")
               else "pending" if state in ("PENDING", "CONFIGURING", "REQUEUED")
               else "failed" if state in FAILED else "cancelled" if state.startswith("CANCEL")
               else "pending")
        c[key] += 1
    return jobs, [r for r in running if not pattern or re.search(pattern, r[1])]


def parse_alloc(text: str) -> dict:
    """`scontrol -d show job` excerpts ('#JOB <id>' then lines) -> {jobid: [(node, gres)]}."""
    out, job = {}, None
    for line in text.splitlines():
        if line.startswith("#JOB "):
            job = line.split()[1]
            out[job] = []
        elif job and "Nodes=" in line and "GRES=" in line:
            node = re.search(r"Nodes=(\S+)", line).group(1)
            out[job].append((node, re.search(r"GRES=(\S+)", line).group(1)))
    return out


def parse_nodes(text: str) -> list[Node]:
    """`sinfo -N -O NodeList,Gres,GresUsed` lines -> nodes (one per name)."""
    nodes = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3 or parts[0] in nodes:
            continue
        gtype, total, _ = parse_gres(parts[1])
        _, used, busy = parse_gres(parts[2])
        if total:
            nodes[parts[0]] = Node(parts[0], gtype, total, busy or list(range(used)))
    return list(nodes.values())


def make_tasks(running: list, alloc: dict, nodes: list[Node]) -> list[Task]:
    types = {n.name: n.gpu_type for n in nodes}
    out = []
    for task, name, elapsed, node, jobid in running:
        t = Task(task, name, elapsed, node)
        for n, gres in alloc.get(jobid, []):
            gtype, count, idx = parse_gres(gres)
            t.gpu_type = gtype or types.get(n, "GPU")
            t.gpu_count += count
            t.gpu_idx += idx
        out.append(t)
    return out


def poll_slurm(h: Host, pattern: str | None) -> None:
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - SACCT_HOURS * 3600))
    out = run(h, "squeue -u $USER -h -r -o '%i|%j|%T|%M|%N|%A'; echo '#SACCT'; "
                 f"sacct -u $USER -X -n -P -S {since} -o JobID,JobName,State 2>/dev/null; "
                 "echo '#ALLOC'; for j in $(squeue -u $USER -h -t R -o %A); do echo \"#JOB $j\"; "
                 "scontrol -d show job $j 2>/dev/null | grep 'GRES='; done; echo '#NODES'; "
                 "n=$(squeue -u $USER -h -t R -o %N | sort -u | paste -sd, -); "
                 "[ -n \"$n\" ] && sinfo -N -h -n \"$n\" -O 'NodeList:40,Gres:80,GresUsed:120' "
                 "2>/dev/null; true")
    sq, _, rest = out.partition("#SACCT")
    sa, _, rest = rest.partition("#ALLOC")
    al, _, nd = rest.partition("#NODES")
    jobs, running = parse_slurm(sq, sa, pattern)
    nodes = parse_nodes(nd)
    tasks = make_tasks(running, parse_alloc(al), nodes)
    with h.lock:
        h.jobs, h.tasks, h.nodes = jobs, tasks, nodes


# ── NVIDIA GPUs (ssh hosts and self) ────────────────────────────────────────────
GPU_QUERY = (
    "nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total "
    "--format=csv,noheader,nounits; echo '#APPS'; "
    "nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits "
    "2>/dev/null; echo '#PS'; "
    "p=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null "
    "| grep -o '[0-9]*' | paste -sd, -); [ -n \"$p\" ] && ps -o pid=,comm= -p \"$p\"; ")


def parse_gpus(text: str) -> tuple[list[Gpu], int | None]:
    gpu_part, _, rest = text.partition("#APPS")
    app_part, _, rest = rest.partition("#PS")
    ps_part, _, procs = rest.partition("#PROCS")
    names = {}
    for line in ps_part.splitlines():
        bits = line.split(None, 1)
        if len(bits) == 2 and bits[0].isdigit():
            names[bits[0]] = os.path.basename(bits[1].strip())
    gpus, by_uuid = [], {}
    for line in gpu_part.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 6:
            g = Gpu(p[0], short_gpu(p[2]), int(p[3]) if p[3].isdigit() else 0,
                    float(p[4]) / 1024, float(p[5]) / 1024)
            gpus.append(g)
            by_uuid[p[1]] = g
    for line in app_part.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 3 and p[0] in by_uuid:
            mem = float(p[2]) / 1024 if p[2].replace(".", "", 1).isdigit() else 0.0
            by_uuid[p[0]].procs.append((p[1], names.get(p[1], "?"), mem))
    n = procs.strip()
    return gpus, int(n) if n.isdigit() else None


def poll_gpu(h: Host) -> None:
    count = (f"pgrep -fc {shlex.quote(h.workers)}" if h.workers else
             "nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '^[0-9]'")
    gpus, procs = parse_gpus(run(h, GPU_QUERY + f"echo \"#PROCS $({count})\""))
    with h.lock:
        h.gpus, h.n_procs = gpus, procs


def poller(h: Host, spec: UnitSpec | None, jobs: str | None, interval: float,
           stop: threading.Event, once: bool = False) -> None:
    last_slurm = last_gpu = 0.0
    while True:
        try:
            if not h.probed:
                probe(h)
            if spec and h.folder:
                poll_units(h, spec)
            else:
                h.polled = time.time()
            if h.slurm and time.time() - last_slurm >= SLURM_EVERY:
                poll_slurm(h, jobs)
                last_slurm = time.time()
            if h.gpu and time.time() - last_gpu >= GPU_EVERY:
                poll_gpu(h)
                last_gpu = time.time()
            with h.lock:
                h.error = ""
        except Exception as e:                         # keep the last good data
            with h.lock:
                h.error = str(e)[:90]
        if once or stop.wait(max(interval, 0.5)):
            return
