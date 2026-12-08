"""Hosts: ssh connections, probing, and polling of unit folders, Slurm and NVIDIA GPUs."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .project import UnitSpec, dir_project, expand, jpath
from .transport import (SELF, connect, default_mode, disconnect, run, split_command,  # noqa: F401
                        split_targets, ssh_target)

SLURM_EVERY, GPU_EVERY, SACCT_HOURS = 10.0, 2.0, 48
FAILED = ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE")


def short_gpu(name: str) -> str:
    """'NVIDIA A100-SXM4-40GB' -> 'A100'; 'NVIDIA GeForce RTX 2080 Ti' -> 'RTX 2080 Ti'."""
    return name.replace("NVIDIA ", "").replace("GeForce ", "").split("-")[0].strip()


@dataclass
class Proc:
    """A process on a GPU."""

    pid: str
    name: str
    mem_gb: float
    mine: bool = True                                  # started by you (same uid)
    project: tuple = ("", "")                          # (key, name) from its folder


@dataclass
class Gpu:
    index: str
    name: str
    util: int
    used_gb: float
    total_gb: float
    procs: list = field(default_factory=list)          # Proc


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
    project: tuple = ("", "")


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
    jobs: dict = field(default_factory=dict)           # job name -> task counts by state
    job_info: dict = field(default_factory=dict)       # job name -> {project, ends}
    slurm_now: float = 0.0                             # the cluster's clock, as `ends`
    tasks: list = field(default_factory=list)
    nodes: list = field(default_factory=list)
    gpus: list = field(default_factory=list)
    n_procs: int | None = None
    opened: bool = False                               # this run opened the ssh connection
    mode: str = field(default_factory=default_mode)    # ssh: "master" or "session"
    session: object = None                             # the open Session, in session mode
    reopened: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def target(self) -> list[str]:
        return ssh_target(self.alias)


# ── probing ─────────────────────────────────────────────────────────────────────
def probe(h: Host) -> None:
    """Which sections the host has: Slurm (squeue) and NVIDIA GPUs (nvidia-smi lists one)."""
    if h.alias == SELF:
        h.slurm = shutil.which("squeue") is not None
        h.gpu = bool(re.search(r"^GPU \d", local(["nvidia-smi", "-L"]), re.M))
    else:
        out = run(h, "command -v squeue >/dev/null 2>&1 && echo SLURM; "
                     "nvidia-smi -L 2>/dev/null | grep -q '^GPU [0-9]' && echo GPU; true")
        h.slurm, h.gpu = "SLURM" in out, "GPU" in out
    h.probed = True


def local(argv: list[str], timeout: float = 20.0) -> str:
    """Output of a program on this machine, or '' if it is missing or fails."""
    if not shutil.which(argv[0]):
        return ""
    try:
        r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return r.stdout if r.returncode == 0 else ""


# ── project units ───────────────────────────────────────────────────────────────
def list_units_ssh(h: Host, spec: UnitSpec) -> tuple[list, float]:
    names = " -o ".join(f"-name {shlex.quote(f)}" for f in spec.files()) or "-false"
    find = f"find . -mindepth {spec.depth} -maxdepth {spec.depth + 1} \\( -type d -o {names} \\)"
    out = run(h, f"cd {h.folder}/{spec.root} 2>/dev/null && "      # GNU find, else BSD (macOS)
                 f"if find . -maxdepth 0 -printf '' >/dev/null 2>&1; "
                 f"then {find} -printf '%y %T@ %P\\n' 2>/dev/null; "
                 f"else {find} -exec stat -f '%Sp %m %N' {{}} + 2>/dev/null; fi; "
                 f"echo NOW $(date +%s)")
    now, rows = time.time(), []
    for line in out.splitlines():
        if line.startswith("NOW "):
            now = float(line.split()[1])
        elif line.count(" ") >= 2:
            kind, mtime, rel = line.split(" ", 2)
            rows.append(("d" if kind.startswith("d") else "f", float(mtime),
                         rel[2:] if rel.startswith("./") else rel))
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


def slurm_time(text: str) -> float | None:
    """'2026-12-08T14:43:16' (the cluster's local time) -> seconds, or None."""
    try:
        return time.mktime(time.strptime(text.strip(), "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


def parse_slurm(squeue: str, sacct: str, pattern: str | None) -> tuple[dict, list, dict]:
    """Per job name: task counts by state, and {project, ends} (the project from the folder
    the job was submitted from; ends = completion times); running tasks as
    (task, name, elapsed, node, jobid)."""
    tasks, running, ends, none = {}, [], {}, ("", "")
    for line in sacct.splitlines():
        p = line.split("|")
        if len(p) < 3 or "." in p[0]:
            continue
        jid, name, state = p[0], p[1], (p[2].split() or ["?"])[0]
        proj = dir_project(p[3]) if len(p) >= 5 and p[3] else none
        if state == "PENDING":
            continue                                   # squeue lists pending tasks one by one
        base, _, idx = jid.partition("_")
        for t in (_brackets(idx) if idx else [""]):
            tasks[f"{base}_{t}"] = (name, state, proj)
        end = slurm_time(p[4]) if len(p) >= 5 and state == "COMPLETED" else None
        if end:
            ends.setdefault((name, proj), []).append(end)
    for line in squeue.splitlines():
        p = line.split("|")
        if len(p) < 5:
            continue
        jid, name, state, elapsed, node = p[:5]
        key = jid if "_" in jid else f"{jid}_"
        proj = dir_project(p[6]) if len(p) > 6 and p[6] else tasks.get(key, ("", "", none))[2]
        tasks[key] = (name, state, proj)
        if state == "RUNNING":
            running.append((jid, name, elapsed, node, p[5] if len(p) > 5 else jid, proj))
    # one entry per job name, or per (name, project) where projects share a job name
    shared = {n for n in {t[0] for t in tasks.values()}
              if len({t[2] for t in tasks.values() if t[0] == n}) > 1}
    label = lambda n, proj: f"{n} ({proj[1] or '?'})" if n in shared else n   # noqa: E731
    jobs, info = {}, {}
    for name, state, proj in tasks.values():
        if pattern and not re.search(pattern, name):
            continue
        info[label(name, proj)] = {"project": proj, "ends": ends.get((name, proj), [])}
        c = jobs.setdefault(label(name, proj), {"done": 0, "running": 0, "pending": 0,
                                                "failed": 0, "cancelled": 0})
        key = ("done" if state == "COMPLETED" else "running" if state in ("RUNNING", "COMPLETING")
               else "pending" if state in ("PENDING", "CONFIGURING", "REQUEUED")
               else "failed" if state in FAILED else "cancelled" if state.startswith("CANCEL")
               else "pending")
        c[key] += 1
    return jobs, [(r[0], label(r[1], r[5]), *r[2:5]) for r in running
                  if not pattern or re.search(pattern, r[1])], info


def node_names(text: str) -> list[str]:
    """'gpu[01-02,05],cpu1' -> ['gpu01', 'gpu02', 'gpu05', 'cpu1'] (Slurm's short node lists)."""
    out = []
    for prefix, inside, plain in re.findall(r"([^,\[]+)\[([^\]]*)\]|([^,\[\]]+)", text or ""):
        if plain:
            out.append(plain)
            continue
        for part in inside.split(","):
            a, _, b = part.partition("-")
            out += [f"{prefix}{i:0{len(a)}d}" for i in range(int(a), int(b or a) + 1)]
    return out


def parse_alloc(text: str) -> dict:
    """`scontrol -d show job` excerpts ('#JOB <id>', then its 'JobId=' and 'GRES=' lines)
    -> {jobid: [(node, gres)]}.

    Asked for an array's first task, scontrol prints every task of the array: only the record
    of the job asked for counts. Finished tasks print an empty 'GRES=' and are skipped.
    """
    out, job, record = {}, None, None
    for line in text.splitlines():
        if line.startswith("#JOB "):
            job, record = line.split()[1], None
            out[job] = []
            continue
        m = re.search(r"\bJobId=(\d+)", line)
        if m:
            record = m.group(1)
            continue
        node, gres = re.search(r"Nodes=(\S+)", line), re.search(r"\bGRES=(\S+)", line)
        if job and node and gres and record in (None, job):
            out[job].append((node.group(1), gres.group(1)))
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


def make_tasks(running: list, alloc: dict, nodes: list[Node], info: dict | None = None
               ) -> list[Task]:
    types = {n.name: n.gpu_type for n in nodes}
    out = []
    for task, name, elapsed, node, jobid in running:
        t = Task(task, name, elapsed, node,
                 project=(info or {}).get(name, {}).get("project", ("", "")))
        for n, gres in alloc.get(jobid, []):
            gtype, count, idx = parse_gres(gres)
            t.gpu_type = gtype or types.get(n, "GPU")
            t.gpu_count += count
            t.gpu_idx += idx
        out.append(t)
    return out


def poll_slurm(h: Host, pattern: str | None) -> None:
    since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - SACCT_HOURS * 3600))
    fields = "JobID,JobName,State,WorkDir,End"
    out = run(h, "squeue -u $USER -h -r -o '%i|%j|%T|%M|%N|%A|%Z'; echo '#SACCT'; "
                 f"sacct -u $USER -X -n -P -S {since} -o {fields} 2>/dev/null "
                 f"|| sacct -u $USER -X -n -P -S {since} -o JobID,JobName,State 2>/dev/null; "
                 "echo '#ALLOC'; for j in $(squeue -u $USER -h -t R -o %A); do echo \"#JOB $j\"; "
                 "scontrol -d show job $j 2>/dev/null | grep -E 'JobId=|GRES='; done; echo '#NODES'; "
                 "n=$(squeue -u $USER -h -t R -o %N | sort -u | paste -sd, -); "
                 "[ -n \"$n\" ] && sinfo -N -h -n \"$n\" -O 'NodeList:40,Gres:80,GresUsed:120' "
                 "2>/dev/null; echo \"#NOW $(date +%Y-%m-%dT%H:%M:%S)\"")
    out, _, now = out.partition("#NOW")
    sq, _, rest = out.partition("#SACCT")
    sa, _, rest = rest.partition("#ALLOC")
    al, _, nd = rest.partition("#NODES")
    jobs, running, info = parse_slurm(sq, sa, pattern)
    nodes = parse_nodes(nd)
    tasks = make_tasks(running, parse_alloc(al), nodes, info)
    with h.lock:
        h.jobs, h.job_info, h.tasks, h.nodes = jobs, info, tasks, nodes
        h.slurm_now = slurm_time(now) or 0.0         # no clock: no ETA rather than a wrong one


# ── NVIDIA GPUs (ssh hosts and self) ────────────────────────────────────────────
GPU_QUERY = (
    "nvidia-smi --query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total "
    "--format=csv,noheader,nounits; echo '#APPS'; "
    "nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits "
    "2>/dev/null; echo '#PS'; "
    "p=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null "
    "| grep -o '[0-9]*' | paste -sd, -); [ -n \"$p\" ] && ps -o pid=,uid=,comm= -p \"$p\"; "
    "echo '#CWD'; for q in $(echo \"$p\" | tr , ' '); do "
    "echo \"$q $(readlink /proc/$q/cwd 2>/dev/null)\"; done; echo \"#ME $(id -u)\"; ")
MARK = re.compile(r"#(APPS|PS|CWD|ME|PROCS)\b ?(.*)")


def sections(text: str) -> dict:
    """'#NAME' lines split the text; '#ME x' and '#PROCS n' carry their value on the line."""
    out, cur = {"": []}, ""
    for line in text.splitlines():
        m = MARK.fullmatch(line.strip())
        if m:
            cur = m.group(1)
            out[cur] = [m.group(2)] if m.group(2) else []
        else:
            out.setdefault(cur, []).append(line)
    return out


def parse_gpus(text: str) -> tuple[list[Gpu], int | None]:
    part = sections(text)
    me = (part.get("ME") or [""])[0].strip()
    info = {}                                          # pid -> (name, uid)
    for line in part.get("PS", []):
        bits = line.split(None, 2)
        if len(bits) == 3 and bits[0].isdigit() and bits[1].isdigit():
            info[bits[0]] = (os.path.basename(bits[2].strip()), bits[1])
        elif len(bits) >= 2 and bits[0].isdigit():
            info[bits[0]] = (os.path.basename(line.split(None, 1)[1].strip()), "")
    cwd = {}
    for line in part.get("CWD", []):
        pid, _, path = line.strip().partition(" ")
        if pid.isdigit() and path.strip():
            cwd[pid] = path.strip()
    gpus, by_uuid = [], {}
    for line in part.get("", []):
        p = [x.strip() for x in line.split(",")]
        if len(p) == 6:
            g = Gpu(p[0], short_gpu(p[2]), int(p[3]) if p[3].isdigit() else 0,
                    float(p[4]) / 1024, float(p[5]) / 1024)
            gpus.append(g)
            by_uuid[p[1]] = g
    for line in part.get("APPS", []):
        p = [x.strip() for x in line.split(",")]
        if len(p) == 3 and p[0] in by_uuid:
            mem = float(p[2]) / 1024 if p[2].replace(".", "", 1).isdigit() else 0.0
            name, uid = info.get(p[1], ("?", ""))
            by_uuid[p[0]].procs.append(Proc(p[1], name, mem, not (me and uid) or uid == me,
                                            dir_project(cwd[p[1]]) if p[1] in cwd
                                            else ("", "")))
    n = (part.get("PROCS") or [""])[0].strip()
    return gpus, int(n) if n.isdigit() else None


def gpu_text_self(workers: str | None) -> str:
    """This machine's GPUs in the same text form as GPU_QUERY, without a shell (any OS)."""
    gpus = local(["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used,"
                  "memory.total", "--format=csv,noheader,nounits"])
    apps = [a.split(",", 3) for a in local(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,"
                                            "used_memory,process_name",
                                            "--format=csv,noheader,nounits"]).splitlines()]
    apps = [[x.strip() for x in a] for a in apps if len(a) == 4 and a[1].strip().isdigit()]
    pids = sorted({a[1] for a in apps})
    count = len(apps)
    if workers and shutil.which("pgrep"):
        count = len(local(["pgrep", "-f", workers]).split())
    ps = local(["ps", "-o", "pid=,uid=,comm=", "-p", ",".join(pids)]) if pids else ""
    names = {pid: re.split(r"[\\/]", name)[-1] for _, pid, _, name in apps}
    lines = ps.splitlines() or [f"{pid} {name}" for pid, name in names.items()]
    folders = process_dirs(pids)
    return (gpus + "#APPS\n" + "".join(f"{u}, {pid}, {mem}\n" for u, pid, mem, _ in apps)
            + "#PS\n" + "".join(f"{x}\n" for x in lines)
            + "#CWD\n" + "".join(f"{pid} {d}\n" for pid, d in folders.items())
            + (f"#ME {os.getuid()}\n" if ps and hasattr(os, "getuid") else "")
            + f"#PROCS {count}\n")


def process_dirs(pids: list[str]) -> dict:
    """pid -> the folder the process works in: its cwd on Linux; on Windows the folder of the
    script in its command line (or the module after -m)."""
    out = {}
    if os.name == "nt" and pids:
        query = ("Get-CimInstance Win32_Process -Filter \"" + " OR ".join(f"ProcessId={p}" for p in pids)
                 + "\" | ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }")
        for line in local(["powershell", "-NoProfile", "-NonInteractive", "-Command", query]).splitlines():
            pid, _, cmd = line.partition("\t")
            words = split_command(cmd, windows=True) if cmd.strip() else []
            d = next((re.split(r"[\\/](?=[^\\/]*$)", w)[0] for w in words[1:]
                      if w.lower().endswith(".py") and re.search(r"[\\/]", w)), "")
            if not d and "-m" in words[1:-1]:
                d = words[words.index("-m") + 1]
            if d:
                out[pid.strip()] = d
        return out
    for pid in pids:
        try:
            out[pid] = os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            pass
    return out


def poll_gpu(h: Host) -> None:
    if h.alias == SELF:
        text = gpu_text_self(h.workers)
    else:
        count = (f"pgrep -fc {shlex.quote(h.workers)}" if h.workers else
                 "nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null "
                 "| grep -c '^[0-9]'")
        text = run(h, GPU_QUERY + f"echo \"#PROCS $({count})\"")
    gpus, procs = parse_gpus(text)
    if not gpus:
        raise RuntimeError("nvidia-smi returned no GPU data")      # keep the last good data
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
