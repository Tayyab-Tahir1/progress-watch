"""Render `progress --demo` to docs/screenshot.png (a dark terminal window), with headless Chrome.

  python scripts/screenshot.py [--chrome PATH]

The demo is made up (no host, path or user of any real machine appears in it).
"""
from __future__ import annotations

import argparse
import html
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLS = 112
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
STYLE = {"1": "font-weight:700", "2": "opacity:.55", "31": "color:#f85149", "32": "color:#3fb950",
         "33": "color:#d29922", "35": "color:#bc8cff", "36": "color:#39c5cf"}
PAGE = """<!doctype html><meta charset="utf-8"><style>
body{{margin:0;background:#0b0f14;padding:28px}}
.win{{background:#0d1117;border:1px solid #30363d;border-radius:10px;width:{w}px;
     box-shadow:0 12px 40px rgba(0,0,0,.5);overflow:hidden}}
.bar{{height:30px;background:#161b22;border-bottom:1px solid #30363d;display:flex;
     align-items:center;padding-left:12px;gap:8px}}
.dot{{width:12px;height:12px;border-radius:50%}}
.cmd{{color:#8b949e;font:12px Menlo,monospace;margin-left:14px}}
pre{{margin:0;padding:14px 18px 18px;color:#c9d1d9;font:13px/1.38 Menlo,"SF Mono",Consolas,monospace}}
</style><div class="win"><div class="bar"><span class="dot" style="background:#ff5f56"></span>
<span class="dot" style="background:#ffbd2e"></span><span class="dot" style="background:#27c93f">
</span><span class="cmd">$ progress --hosts hpc me@workstation --interval 1</span></div>
<pre>{body}</pre></div>"""


def ansi_to_html(text: str) -> str:
    out, open_spans = [], 0
    for part in re.split(r"(\033\[[0-9;]*m)", text):
        m = re.fullmatch(r"\033\[([0-9;]*)m", part)
        if not m:
            out.append(html.escape(part))
            continue
        code = m.group(1) or "0"
        if code == "0":
            out.append("</span>" * open_spans)
            open_spans = 0
        elif code in STYLE:
            out.append(f'<span style="{STYLE[code]}">')
            open_spans += 1
    return "".join(out) + "</span>" * open_spans


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=CHROME)
    a = ap.parse_args()
    env = {**os.environ, "COLUMNS": str(COLS), "LINES": "60", "PYTHONPATH": str(ROOT / "src")}
    text = subprocess.run([sys.executable, "-m", "progress_watch", "--demo", "--once",
                           "--color", "always"], capture_output=True, text=True, env=env,
                          check=True).stdout.rstrip("\n")
    width = int(COLS * 7.83) + 40
    height = 30 + int(len(text.splitlines()) * 13 * 1.38) + 32 + 56
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "shot.html"
        page.write_text(PAGE.format(w=width, body=ansi_to_html(text)))
        out = ROOT / "docs" / "screenshot.png"
        subprocess.run([a.chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        f"--screenshot={out}", f"--window-size={width + 56},{height}",
                        "--force-device-scale-factor=2", page.as_uri()],
                       check=True, capture_output=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
