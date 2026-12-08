"""Project files: where a project's unit folders are and how a unit's state is read."""
from __future__ import annotations

import itertools
import os
import re
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "progress"


def find_config(name: str | None, cwd: Path) -> Path | None:
    """--project NAME|FILE, else progress.json in cwd or a parent, else the default project."""
    if name:
        if name == "none":
            return None
        p = Path(name).expanduser()
        if p.is_file():
            return p
        p = CONFIG_DIR / f"{name}.json"
        if p.is_file():
            return p
        raise SystemExit(f"progress: no project {name!r} (looked for a file and {p})")
    for d in (cwd, *cwd.parents):
        if (d / "progress.json").is_file():
            return d / "progress.json"
    default = CONFIG_DIR / "default.json"
    return default if default.is_file() else None


def project_name(path: Path) -> str:
    """'<config dir>/sweep.json' -> 'sweep' (default.json linked to sweep.json -> 'sweep');
    a progress.json elsewhere -> the name of its folder."""
    if path.parent == CONFIG_DIR:
        if path.is_symlink() and Path(os.readlink(path)).parent == Path("."):
            return Path(os.readlink(path)).stem
        return path.stem
    return path.parent.name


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
