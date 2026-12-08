"""Made-up projects on two made-up machines, for `progress --demo` and the README screenshot.

Nothing is read or connected: a Slurm cluster (A100 and L40S nodes, some GPUs taken by other
users) and a workstation with two GPUs train an image-model sweep that advances with time, and
the cluster also runs a small evaluation project.
"""
from __future__ import annotations

import random

from .hosts import Gpu, Host, Node, Proc, Task
from .project import UnitSpec

PROJECT = {
    "title": "demo · image-model sweep",
    "units": {
        "root": "runs",
        "path": "{model}/{dataset}/f{fold}/s{seed}",
        "expect": {"model": ["resnet18", "vit_small", "convnext_t", "mlp_mixer"],
                   "dataset": ["cifar10", "svhn", "stl10"], "fold": "0-4", "seed": "0-2"},
        "states": [{"name": "done", "file": "result.json"}, {"name": "train", "dir": True}],
        "seconds": ["seconds"], "device": "device", "rows": "model", "columns": "dataset",
    },
}
SPEC = UnitSpec.parse(PROJECT["units"])
UNIT_SECONDS = {"resnet18": 140, "vit_small": 260, "convnext_t": 200, "mlp_mixer": 110}
NODES = [("gpu-a01", "A100", 8, [0, 1, 2, 5]), ("gpu-l02", "L40S", 4, [3])]
CLUSTER_SLOTS = [("gpu-a01", 3), ("gpu-a01", 4), ("gpu-l02", 0), ("gpu-l02", 1)]
SWEEP, EVAL = ("sweep", "sweep"), ("llmeval", "llm-eval")


def hosts(now: float, start: float) -> list[Host]:
    """The two machines as they are `now - start` seconds into the demo."""
    rng = random.Random(7)
    keys = SPEC.expected()
    rng.shuffle(keys)
    keys.sort(key=lambda k: k[2])                    # folds first, models mixed
    n_done = min(len(keys), 64 + int((now - start) / 6))
    cluster = Host("hpc", "cluster", "~/sweep", slurm=True, probed=True, now=now, polled=now)
    station = Host("me@workstation", "workstation", "~/sweep", gpu=True, probed=True, now=now,
                   polled=now)
    end = now - 40
    for i, k in enumerate(keys[:n_done][::-1]):          # newest first, spread into the past
        secs = UNIT_SECONDS[k[0]] * rng.uniform(0.85, 1.2)
        host = cluster if i % 3 else station
        device = "NVIDIA RTX 4090" if host is station else rng.choice(
            ["NVIDIA A100-SXM4-80GB", "NVIDIA L40S"])
        host.units[k] = {"state": "done", "rank": 0, "end": end, "start": end - secs,
                         "seconds": secs, "device": device}
        end -= secs / 6
    running = keys[n_done:n_done + 6]
    for j, k in enumerate(running):
        host = cluster if j < 4 else station
        cycle = UNIT_SECONDS[k[0]]
        el = ((now - start) / cycle + 0.16 * j + 0.05) % 1.0 * cycle * 0.95
        host.units[k] = {"state": "train", "rank": 1, "start": now - el, "since": now - el}
        if host is cluster:
            node, idx = CLUSTER_SLOTS[j]
            cluster.tasks.append(Task(f"4128{j}_{n_done + j}", f"sweep_{k[0]}", clock_text(el),
                                      node, "A100" if node == "gpu-a01" else "L40S", 1, [idx],
                                      SWEEP))
    cluster.tasks.append(Task("41377_3", "eval_7b", clock_text(380 + (now - start) % 600),
                              "gpu-a01", "A100", 2, [6, 7], EVAL))
    cluster.jobs["eval_7b"] = {"done": 3, "running": 1, "pending": 4, "failed": 0, "cancelled": 0}
    cluster.job_info["eval_7b"] = {"project": EVAL, "ends": [now - 1500, now - 900, now - 300]}
    cluster.slurm_now = now
    cluster.nodes = [Node(n, t, total, sorted(set(busy) | {i for nn, i in CLUSTER_SLOTS if nn == n}
                                              | ({6, 7} if n == "gpu-a01" else set())))
                     for n, t, total, busy in NODES]
    for model in PROJECT["units"]["expect"]["model"]:
        mk = [k for k in keys if k[0] == model]
        done = sum(k in cluster.units and cluster.units[k]["state"] == "done" for k in mk)
        run = sum(t.name == f"sweep_{model}" for t in cluster.tasks)
        cluster.jobs[f"sweep_{model}"] = {"done": done, "running": run,
                                          "pending": max(0, round(len(mk) * 2 / 3) - done - run),
                                          "failed": 1 if model == "mlp_mixer" else 0,
                                          "cancelled": 0}
        ends = [u["end"] for k, u in cluster.units.items() if k[0] == model and "end" in u]
        cluster.job_info[f"sweep_{model}"] = {"project": SWEEP, "ends": ends}
    station.gpus = [Gpu("0", "RTX 4090", 96, 17.8, 24.0, [Proc("4121", "python", 17.1, True,
                                                                SWEEP)]),
                    Gpu("1", "RTX 4090", 91, 16.2, 24.0, [Proc("4188", "python", 15.6, True,
                                                                SWEEP)])]
    station.n_procs = 2
    return [cluster, station]


def clock_text(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m}:{s:02d}"
