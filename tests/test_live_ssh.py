"""Against real ssh hosts, only when asked: PROGRESS_TEST_HOSTS="hpc gpu-box" pytest tests/test_live_ssh.py

Read-only: each host gets the same probe and polls as `progress --once`."""
from __future__ import annotations

import os
import threading

import pytest

from progress_watch import hosts as H
from progress_watch import transport as T

HOSTS = os.environ.get("PROGRESS_TEST_HOSTS", "").split()
pytestmark = pytest.mark.skipif(not HOSTS, reason="set PROGRESS_TEST_HOSTS to test real hosts")


@pytest.mark.parametrize("mode", ["master", "session"])
@pytest.mark.parametrize("alias", HOSTS or ["none"])
def test_real_host(alias, mode):
    if mode == "master" and os.name == "nt":
        pytest.skip("Windows OpenSSH has no ControlMaster")
    h = H.Host(alias, alias, mode=mode)
    assert T.connect(h), h.error
    try:
        assert T.run(h, "echo $((2 + 3))") == "5\n"
        H.poller(h, None, None, 1.0, threading.Event(), once=True)
        assert h.error == "" and h.probed
        if h.slurm:
            assert isinstance(h.jobs, dict) and all(t.node for t in h.tasks)
        if h.gpu:
            assert h.gpus and all(g.total_gb > 0 for g in h.gpus)
        if mode == "session":
            with pytest.raises(TimeoutError):
                T.run(h, "sleep 2", timeout=0.5)
            assert T.run(h, "echo ok") == "ok\n"
    finally:
        T.disconnect(h)
