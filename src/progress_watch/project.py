"""Projects: their names (found from the folders jobs run in) and the optional project files
that add a grid of runs."""
from __future__ import annotations

import itertools
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "progress"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
HOSTS_FILE = "last-hosts.txt"
GENERIC = {"bin", "build", "code", "job", "jobs", "jobstats", "log", "logs", "notebooks", "out",
           "output", "outputs", "results", "run", "runs", "script", "scripts", "slurm", "src",
           "tmp", "work"}
COPY_SUFFIX = re.compile(r"(hpc|cluster|remote|server|gpu)$")


def dir_project(path: str) -> tuple[str, str]:
    """The project a job or process belongs to, from the folder it runs in: (key, name).

    '/home/me/sweep/jobstats' -> ('sweep', 'sweep'): helper folder names are skipped.
    The key ignores case, punctuation and a trailing hpc/cluster/remote/server/gpu, so the copy
    'Sweep_HPC' on a cluster and 'sweep' on a workstation are one project.
    """
    parts = [x for x in re.split(r"[\\/]+", path.strip()) if x]
    while len(parts) > 1 and parts[-1].lower() in GENERIC:
        parts.pop()
    name = parts[-1] if parts else "?"
    return name_key(name), name


def name_key(name: str) -> str:
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    return COPY_SUFFIX.sub("", key) or key


def load_hosts() -> list[str]:
    """The hosts of the last run, so `progress` alone watches the same machines."""
    try:
        return [x for x in (CONFIG_DIR / HOSTS_FILE).read_text(encoding="utf-8").splitlines() if x]
    except OSError:
        return []


def save_hosts(hosts: list[str]) -> None:
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        (CONFIG_DIR / HOSTS_FILE).write_text("\n".join(hosts) + "\n", encoding="utf-8")
    except OSError:
        pass                                           # remembering is a convenience only


def registered() -> dict[str, Path]:
    """Registered project files by name. A registration whose file was deleted or cannot be
    read is left out, as is default.json: a missing file never stops progress."""
    out = {}
    for f in sorted(CONFIG_DIR.glob("*.json")) if CONFIG_DIR.is_dir() else []:
        if f.stem == "default" or not f.is_file():   # is_file: False for a dangling link
            continue
        try:
            path = resolve(f)[0]
            json.loads(path.read_text(encoding="utf-8"))
        except (SystemExit, OSError, ValueError):
            continue
        out[f.stem] = path
    return out


def find_config(name: str | None, cwd: Path) -> tuple[Path, str] | None:
    """The project file and its name: --project NAME|FILE, else progress.json in cwd or a
    parent. A NAME that is no file is returned as None here (it may be a found project)."""
    if name:
        if name == "none":
            return None
        p = Path(name).expanduser()
        if p.is_file():
            return p.resolve(), p.resolve().parent.name
        p = CONFIG_DIR / f"{name}.json"
        return resolve(p) if p.is_file() else None
    for d in (cwd, *cwd.parents):
        if (d / "progress.json").is_file():
            return d / "progress.json", d.name
    return None


def pointer(path: Path) -> dict:
    """A registration file's content if it only points elsewhere ({"project_file": ...} or
    {"default": NAME}), else {}."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) and set(data) in ({"project_file"}, {"default"}) else {}


def resolve(path: Path, depth: int = 0) -> tuple[Path, str]:
    """A file in the config folder -> (the project file, the project's name)."""
    if path.is_symlink() and Path(os.readlink(path)).parent == Path(".") and depth < 3:
        link = Path(os.readlink(path))                 # default.json -> NAME.json
        return resolve(path.parent / link, depth + 1)[0], link.stem
    ref = pointer(path)
    if "project_file" in ref:
        target = Path(ref["project_file"]).expanduser()
        if not target.is_file():
            raise SystemExit(f"progress: {path} points to {target}, which does not exist")
        return target, path.stem
    if "default" in ref and depth < 3:
        return resolve(CONFIG_DIR / f"{ref['default']}.json", depth + 1)
    return path, path.stem


def register(name: str, file: str) -> str:
    """Save NAME in the config folder as a pointer to FILE (no symlink needed, any OS)."""
    target = Path(file).expanduser().resolve()
    if not NAME.fullmatch(name) or name in ("default", "none"):
        raise SystemExit(f"progress: {name!r} is not a usable project name")
    try:
        json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"progress: cannot read {target} as JSON ({e})") from None
    out = CONFIG_DIR / f"{name}.json"
    if out.exists() and not out.is_symlink() and not pointer(out):
        raise SystemExit(f"progress: {out} is a project file, not a registration; remove it first")
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    if out.is_symlink():
        out.unlink()
    out.write_text(json.dumps({"project_file": str(target)}) + "\n", encoding="utf-8")
    return f"registered {name} -> {target}"


def expand(values) -> list[str]:
    """["a", "b"] or "0-5" or "0-2,7" -> a list of strings."""
    if isinstance(values, list):
        return [str(v) for v in values]
    out = []
    for part in str(values).split(","):
        a, _, b = part.partition("-")
        out += [str(i) for i in range(int(a), int(b or a) + 1)]
    return out


def jpath(record, path: str):
    """Value at a dotted path of a JSON record, or None."""
    for part in path.split("."):
        if not isinstance(record, dict) or part not in record:
            return None
        record = record[part]
    return record


@dataclass
class UnitSpec:
    """The "units" section of a project file."""

    root: str
    template: str
    fields: list
    regex: re.Pattern
    depth: int
    expect: dict
    states: list
    seconds: list
    device: str | None
    rows: str
    columns: str | None

    @classmethod
    def parse(cls, u: dict) -> UnitSpec:
        template = u["path"].strip("/")
        fields = re.findall(r"{(\w+)}", template)
        if not fields:
            raise SystemExit("progress: the unit path needs at least one {field}")
        pattern = "".join(f"(?P<{p[1:-1]}>[^/]+)" if p.startswith("{") else re.escape(p)
                          for p in re.split(r"({\w+})", template) if p)
        states = u.get("states") or [{"name": "done", "file": "result.json"},
                                     {"name": "started", "dir": True}]
        return cls(u.get("root", "."), template, fields, re.compile(f"^{pattern}$"),
                   template.count("/") + 1, {k: expand(v) for k, v in u.get("expect", {}).items()},
                   states, u.get("seconds", []), u.get("device"),
                   u.get("rows", fields[0]), u.get("columns"))

    def files(self) -> list[str]:
        return sorted({s["file"] for s in self.states if "file" in s})

    def expected(self) -> list[tuple]:
        if set(self.expect) != set(self.fields):
            return []
        return list(itertools.product(*(self.expect[f] for f in self.fields)))

    def key(self, rel: str):
        m = self.regex.match(rel)
        return tuple(m.group(f) for f in self.fields) if m else None
