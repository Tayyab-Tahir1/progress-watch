# progress-watch

`progress` gives a live, full-screen view of your jobs on several machines at once: Slurm clusters, GPU workstations and the machine you are on. Each host is reached over one ssh connection.

- It is **read-only**: it never submits, cancels or changes anything.
- It runs on **macOS, Linux and Windows**.
- It uses only the **Python standard library** (3.9 or newer), so there is nothing else to install.

![progress --demo](https://raw.githubusercontent.com/Tayyab-Tahir1/progress-watch/main/docs/screenshot.png)

*The screenshot is the built-in demo (`progress --demo`). Its hosts and jobs are made up.*

## Install

```
pipx install progress-watch        # or: uv tool install progress-watch
```

On Windows, `pipx` or `uv` must be installed first (`pip install pipx`, or uv from its website); the commands then work in PowerShell, Windows Terminal or cmd.

This installs two commands, `progress` and `progress-watch`, which do the same thing. Use `progress-watch` on machines where another `progress` command already exists; many Linux systems ship an unrelated copy viewer with that name.

## Use

```
progress --hosts hpc gpu-box --interval 1     # short form: progress hpc gpu-box 1
progress --hosts self                         # this machine, without ssh
progress --demo                               # the made-up example from the screenshot
progress --help
```

Ctrl-C quits.

**Hosts.** You can mix any of these:

| Form | Meaning |
|---|---|
| `hpc` | An ssh alias from `~/.ssh/config` |
| `me@10.0.0.5` or `me@box:2222` | A user and host, with an optional port |
| `"ssh -p 2222 -i ~/key me@box"` | A full ssh command, quoted, counted as one host |
| `self` | This machine, without ssh |

**Passwords.**
- Before the screen starts, `progress` opens one ssh connection per host (ssh ControlMaster) in your terminal.
- A host without a saved key asks for its password there, once, one host after another.
- Every refresh reuses that connection.
- The connections it opened are closed when you quit.

## How it works

You do not add anything to your code, and nothing is installed on the hosts.

1. **Connect.** `progress` opens one ssh connection per host, using the ssh client already on your computer. Passwords are typed here, once per host.
2. **Look around.** On each host it checks whether Slurm (`squeue`) and NVIDIA GPUs (`nvidia-smi`) are present.
3. **Poll.** Every refresh it sends a few short read-only shell commands over that connection and draws what comes back:
   - `squeue`, `sacct`, `scontrol` and `sinfo` for Slurm;
   - `nvidia-smi` for the GPUs;
   - `find` for your result folders, if you have a project file.

The Slurm and GPU sections need no setup at all. Only the optional **project view**, a grid of your runs, needs a small JSON file that says where the result folders are and which file means "done" ([Project file](#project-file)). Your training code already writes those files; it does not need to know about `progress`.

**Operating systems.**
- **Your computer** can be macOS, Linux or Windows 10 or newer. Windows has an OpenSSH client built in; if `ssh` is missing, add "OpenSSH Client" under Settings > Optional features.
- **Remote hosts** need `bash`, so they must be Linux or macOS servers, which covers Slurm clusters and GPU servers.
- **`self`** (this machine) works on all three: it reads folders and `nvidia-smi` directly, without a shell.

**One connection per host.** There are two ways to keep it; `--ssh-mode` picks one:

| Mode | How | Default on |
|---|---|---|
| `master` | ssh ControlMaster: each poll is a short ssh command on the shared connection | macOS, Linux |
| `session` | one ssh process stays open and runs a remote bash that reads the poll commands | Windows (its OpenSSH has no ControlMaster) |

`session` also works on macOS and Linux. It is useful where ControlMaster sockets cannot be created.

## What it shows

It checks each host by itself and shows what it finds:

**Slurm** (it needs `squeue`, `sacct`, `scontrol` and `sinfo`):
- your job arrays from the last 48 hours, by job name, with a done/total bar and the running, pending and failed counts;
- every running task, with its node, GPU type, GPU count and GPU index;
- every node in use, as a strip with one cell per GPU: yours, someone else's, or free.

The Slurm data is read every 10 s.

**NVIDIA GPUs** (it needs `nvidia-smi`):
- the load and memory of each GPU;
- the processes running on each GPU.

The GPU data is read every 2 s.

**A project** (optional, see below) adds:
- an overall bar with the time elapsed, the ETA and the rate;
- a grid of your runs, as rows × columns of done/total;
- every running unit, with its machine, elapsed time and an estimated bar.

## Project file

A project file tells `progress` where your runs are on each host, and which file shows that a run (a *unit*) has started or finished.

**Where it is found:**
1. `--project NAME|FILE` (`none` turns the project view off);
2. otherwise `progress.json` in the current folder or a parent folder;
3. otherwise `~/.config/progress/default.json`.

`progress --list-projects` shows the registered projects.

```json
{
  "title": "image-model sweep",
  "hosts": {
    "hpc":  {"label": "cluster", "dir": "~/sweep"},
    "self": {"label": "laptop",  "dir": "~/work/sweep"}
  },
  "jobs": "^sweep_",
  "units": {
    "root": "runs",
    "path": "{model}/{dataset}/f{fold}/s{seed}",
    "expect": {"model": ["resnet18", "vit_small"], "dataset": ["cifar10", "svhn"],
               "fold": "0-4", "seed": "0-2"},
    "states": [
      {"name": "done",  "file": "result.json", "where": {"status": "done"}},
      {"name": "eval",  "file": "train.json",  "elapsed_before": "seconds"},
      {"name": "train", "dir": true}
    ],
    "seconds": ["train.seconds", "eval.seconds"],
    "device": "device",
    "rows": "model",
    "columns": "dataset"
  }
}
```

**`hosts`** maps each host, as written on the command line, to:

| Key | Meaning |
|---|---|
| `dir` | The project folder on that host |
| `label` | The name shown on screen (optional) |
| `workers` | A `pgrep -f` pattern for counting your worker processes (optional) |

A host without `dir` shows only its Slurm and GPU sections.

**`jobs`** is a regular expression that selects the Slurm job names to show. `--jobs` overrides it.

**`units`** describes the unit tree:

| Key | Meaning |
|---|---|
| `root` | The folder of units, inside `dir` |
| `path` | The template of a unit folder. Each `{field}` matches one path segment. |
| `expect` | The expected values of each field: a list, or ranges such as `"0-4"` or `"0-2,7"`. With every field listed, the total is known; otherwise it is the units found. |
| `states` | Ordered from most to least advanced. The first state that matches a unit is its state. The first entry means done; every other matched state counts as running. See the next table. |
| `seconds` | JSON paths in the done file whose sum is the unit's duration. They feed the unit-hours, the rate and the estimates. |
| `device` | The JSON path of the GPU name in the done file |
| `rows`, `columns` | The fields for the grid |

Each entry in `states` uses these keys:

| Key | Meaning |
|---|---|
| `file` | The state holds when this file is present in the unit folder |
| `where` | `{json.path: value}` conditions on the file's content |
| `elapsed_before` | A JSON path in the file giving the seconds already spent before the file was written. It dates the unit's start. |
| `dir: true` | The state holds when the unit folder exists |

**Registering a project and making it the default** (the same on every OS):

```
progress --register NAME /path/to/progress.json
progress --set-default NAME
```

The registrations are small files in `~/.config/progress` (on Windows `%USERPROFILE%\.config\progress`; `$XDG_CONFIG_HOME/progress` when that is set). Each one points to your project file, so edits to the project file are picked up. Symlinks placed there by hand also work.

## Requirements and notes

- **On your machine:** Python 3.9 or newer and an OpenSSH client; macOS, Linux or Windows 10 or newer.
- **On remote hosts:**
  - `bash` (Linux or macOS);
  - `find`, only for project units (GNU or BSD);
  - the Slurm tools or `nvidia-smi` for those sections.
- **Remote hosts run no Python.**
- **Load on the hosts.** Each refresh runs one short listing per host. The Slurm queries run every 10 s, so the scheduler is spared even at `--interval 1`.

## Development

```
python -m pytest -q                # no remote machine needed
PROGRESS_TEST_HOSTS="hpc gpu-box" python -m pytest -q tests/test_live_ssh.py   # real hosts, both ssh modes
python scripts/screenshot.py       # docs/screenshot.png from the demo (needs Chrome)
```

## License

MIT
