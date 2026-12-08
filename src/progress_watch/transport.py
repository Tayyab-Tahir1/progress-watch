"""How commands reach a host: this machine directly, or a remote host over one ssh connection.

Remote hosts run a shell command per poll (bash; Linux or macOS). Two ways to keep one ssh
connection per host, so a password is typed once:

  master   ssh ControlMaster: every command is a short ssh client on the shared connection.
           The default on macOS and Linux.
  session  one ssh process kept open, running a remote bash that reads the commands from its
           standard input. Works with any OpenSSH client; the default on Windows, whose OpenSSH
           has no ControlMaster.
"""
from __future__ import annotations

import os
import queue
import re
import secrets
import shlex
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .hosts import Host

SELF = "self"
MODES = ("auto", "master", "session")
COMMON = ["-o", "ConnectTimeout=10", "-o", "LogLevel=ERROR",
          "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
MUX = ["-o", "ControlPath=/tmp/progress-ssh-%C", "-o", "ControlPersist=600", *COMMON]
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=auto", *MUX]   # polls never prompt
REOPEN_EVERY = 30.0
NO_SSH = "no ssh client found; install OpenSSH (Windows: Settings > Optional features)"


def default_mode() -> str:
    return "session" if os.name == "nt" else "master"


def ssh_target(text: str) -> list[str]:
    """'hpc' -> ['hpc']; 'me@box:2222' -> ['-p', '2222', 'me@box'];
    'ssh -p 2 me@b' -> ['-p', '2', 'me@b']."""
    if text.startswith("ssh "):
        return split_command(text)[1:]
    m = re.fullmatch(r"(?P<dest>(?:[^@\s]+@)?[^:@\s]+):(?P<port>\d+)", text)
    return ["-p", m["port"], m["dest"]] if m else [text]


def split_command(text: str, windows: bool | None = None) -> list[str]:
    """Shell-like split; on Windows backslashes in paths are kept and quotes removed."""
    if not (os.name == "nt" if windows is None else windows):
        return shlex.split(text)
    return [w[1:-1] if len(w) > 1 and w[0] == w[-1] and w[0] in "\"'" else w
            for w in shlex.split(text, posix=False)]


def split_targets(args: list[str]) -> list[str]:
    """Arguments to hosts: a quoted "ssh ..." stays whole, other arguments split on spaces."""
    out = []
    for a in args:
        out += [a.strip()] if a.strip().startswith("ssh ") else a.split()
    return out


class Session:
    """A remote bash kept open on one ssh process; commands go in on stdin, one at a time.

    Each command runs as `bash -c CMD </dev/null` and is followed by two marker lines with a
    random tag, so its output, exit code and last stderr lines are read back exactly. A command
    that times out is not resent over: the next call first waits for its marker, so a slow host
    never builds a queue of polls.
    """

    def __init__(self, argv: list[str], quiet: bool = False):
        self.argv = argv
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()
        self.lock = threading.Lock()
        self.stale: str | None = None                  # tag of a timed-out command still running
        self.echo = not quiet                          # ssh's messages reach the terminal only
        self.last_err = ""                             # while connecting (prompts, errors)

    def open(self, timeout: float | None = None) -> None:
        """Start ssh and wait for the remote shell (through login and any password prompt)."""
        self.proc = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()
        try:
            self._send("E=$(mktemp 2>/dev/null || echo /tmp/progress-err-$$); "
                       "trap 'rm -f \"$E\"' EXIT")
            self.run("true", timeout)
        finally:
            self.echo = False                          # from here on the screen is ours

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def close(self) -> None:
        if not self.proc:
            return
        try:
            self._send("exit")
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()

    def run(self, command: str, timeout: float | None = 30.0) -> str:
        with self.lock:
            if self.stale:
                self._until(f"#PW-ERR {self.stale}", timeout,
                            "the previous command is still running on the host")
                self.stale = None
            tag = secrets.token_hex(6)
            self._send(f"bash -c {shlex.quote(command)} </dev/null 2>\"$E\"; "
                       f"printf '\\n#PW-END {tag} %s\\n' $?; tail -n 3 \"$E\"; echo '#PW-ERR {tag}'")
            try:
                got = self._until(f"#PW-ERR {tag}", timeout)
            except TimeoutError:
                self.stale = tag
                raise
        end = next(i for i, line in enumerate(got) if line.startswith(f"#PW-END {tag} "))
        code, err = int(got[end].split()[2]), [e for e in got[end + 1:] if e.strip()]
        if code != 0:
            raise RuntimeError(err[-1] if err else f"exit {code}")
        return "\n".join(got[:end])

    def _send(self, line: str) -> None:
        try:
            self.proc.stdin.write((line + "\n").encode())
            self.proc.stdin.flush()
        except (OSError, ValueError):
            raise ConnectionError(self.last_err or "connection closed") from None

    def _read(self) -> None:
        for raw in iter(self.proc.stdout.readline, b""):
            self.lines.put(raw.decode("utf-8", "replace").rstrip("\r\n"))
        self.lines.put(None)

    def _read_err(self) -> None:
        """ssh's own messages: shown while connecting, afterwards kept only for error text."""
        out = getattr(sys.stderr, "buffer", None)
        for chunk in iter(lambda: os.read(self.proc.stderr.fileno(), 4096), b""):
            if self.echo and out is not None:
                out.write(chunk)
                out.flush()
            text = chunk.decode("utf-8", "replace").strip().splitlines()
            if text:
                self.last_err = text[-1].strip()[:120]

    def _until(self, stop: str, timeout: float | None, what: str = "") -> list[str]:
        deadline = None if timeout is None else time.monotonic() + timeout
        got: list[str] = []
        while True:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(what or f"no answer within {timeout:.0f} s")
            try:                                       # short waits keep Ctrl-C working on Windows
                line = self.lines.get(timeout=0.25)
            except queue.Empty:
                continue
            if line is None:
                self.lines.put(None)                   # every later call sees it too
                raise ConnectionError(self.last_err or "connection closed")
            if line == stop:
                return got
            got.append(line)


def session_argv(h: Host, batch: bool) -> list[str]:
    return ["ssh", "-T", *(["-o", "BatchMode=yes"] if batch else []), *COMMON, *h.target, "bash"]


def connect(h: Host) -> bool:
    """Open the host's ssh connection in this terminal: a password is asked here, once."""
    if h.alias == SELF:
        return True
    if h.mode == "master" and os.name == "nt":
        h.error = "Windows ssh has no ControlMaster; use --ssh-mode session (the default)"
        return False
    try:
        if h.mode == "session":
            print(f"connecting to {h.label} ({' '.join(h.target)}) …", flush=True)
            s = Session(session_argv(h, batch=False))
            try:
                s.open(timeout=None)
            except BaseException:                      # also Ctrl-C at a password prompt
                s.close()
                raise
            h.session, h.opened = s, True
            return True
        if subprocess.run(["ssh", *MUX, "-O", "check", *h.target],
                          capture_output=True).returncode == 0:
            return True                                # already open
        print(f"connecting to {h.label} ({' '.join(h.target)}) …", flush=True)
        h.opened = subprocess.run(["ssh", "-o", "ControlMaster=yes", *MUX, "-fN",
                                   *h.target]).returncode == 0
    except FileNotFoundError:
        h.error = NO_SSH
        return False
    except (ConnectionError, RuntimeError) as e:
        h.error = f"could not connect: {e}"
        return False
    if not h.opened:
        h.error = "could not connect (wrong password, host down, or no route)"
    return h.opened


def disconnect(h: Host) -> None:
    if h.session is not None:
        h.session.close()
    elif h.opened:
        subprocess.run(["ssh", *MUX, "-O", "exit", *h.target], capture_output=True)


def _reopen(h: Host) -> None:
    """A lost session is reopened without prompting (works for hosts with a saved key)."""
    if time.time() - h.reopened < REOPEN_EVERY:
        raise RuntimeError("connection lost; a password host needs progress restarted")
    h.reopened = time.time()
    s = Session(session_argv(h, batch=True), quiet=True)
    try:
        s.open(timeout=30)
    except (ConnectionError, RuntimeError, TimeoutError):
        s.close()
        raise RuntimeError("connection lost; a password host needs progress restarted") from None
    h.session = s


def run(h: Host, command: str, timeout: float = 30.0) -> str:
    """Run a shell command on the host and return its output; raise on failure."""
    if h.alias != SELF and h.mode == "session":
        if h.session is None or not h.session.alive():
            _reopen(h)
        try:
            return h.session.run(command, timeout)
        except ConnectionError:
            raise RuntimeError("connection lost; reconnecting") from None
    argv = ["bash", "-c", command] if h.alias == SELF else SSH + h.target + [command]
    r = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    if r.returncode == 255 and h.alias != SELF:
        raise RuntimeError("connection lost; a password host needs progress restarted")
    if r.returncode != 0:
        raise RuntimeError((r.stderr.strip().splitlines() or [f"exit {r.returncode}"])[-1])
    return r.stdout
