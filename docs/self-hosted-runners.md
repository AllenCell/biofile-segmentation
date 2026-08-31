# Self-Hosted CI Runners

GitHub-hosted runners are the repository's largest recurring cost, and they
cannot run the GPU test suite at any price tier. A single workstation registered
as a self-hosted runner solves both: self-hosted minutes are not metered, and
the `gpu` / `requires_cellpose` markers finally execute somewhere.

This page covers registering a native Windows runner and a WSL2 Linux runner on
the same machine, and the repository variables that switch CI over to them.

## Why both, not just one

An August 2026 billing snapshot (Aug 1–19) shows the split is close to even, so
moving only one platform halves the saving:

| SKU | Units | Rate | Billed |
| --- | --- | --- | --- |
| Actions Windows | 3,595.5 min | $0.010/min | $27.20 |
| Actions Linux | 5,936 min | $0.006/min | $25.18 |
| Actions Cache Storage | 40,053 GB-hr | $0.000094/GB-hr | $3.77 |
| Actions storage | 1,718 GB-hr | — | $0 (within allowance) |

Windows bills at 1.67x Linux here, but Linux burns 1.65x more minutes, so the
two nearly cancel.

There is also a correctness reason to keep both. WSL is not a substitute for
native Windows: the `bfs train` CuPy/PyTorch cuBLAS crash documented in
`CLAUDE.md` "trains fine on Linux/WSL with the identical code" and only
reproduces on native Windows. The same is true of the long-path, duckdb,
line-ending, and `.bat` parsing regressions. Only the native Windows runner
covers those.

## How the workflows find the runners

Nothing is hardcoded. `runs-on` is indirected through repository variables
(**Settings → Secrets and variables → Actions → Variables**):

| Variable | Used by | Unset behaviour |
| --- | --- | --- |
| `LINUX_RUNNER` | `test.yml`: Lint, Test (Linux), Docs Build | falls back to `ubuntu-latest` |
| `WINDOWS_RUNNER` | `test.yml`: Test (Windows) | falls back to `windows-latest` |
| `LINUX_GPU_RUNNER` | `gpu-tests.yml`: GPU Tests (WSL) | job is **skipped** |
| `WINDOWS_GPU_RUNNER` | `gpu-tests.yml`: GPU Tests (Windows) | job is **skipped** |
| `GPU_TEST_PYTHON_LINUX` | GPU Tests (WSL) | defaults to `python3` |
| `GPU_TEST_PYTHON_WINDOWS` | GPU Tests (Windows) | defaults to `python` |
| `LINUX_GPU_DEVICES` | GPU Tests (WSL) | defaults to `0` |
| `WINDOWS_GPU_DEVICES` | GPU Tests (Windows) | defaults to `1` |

Two consequences worth internalising:

- **Clearing a variable is the rollback.** Workstation off, being reinstalled,
  or you are travelling — delete `LINUX_RUNNER` and `WINDOWS_RUNNER` and the
  next run goes back to hosted. No commit, no PR.
- **The fallbacks exist for the public mirror.** `test.yml` and `gpu-tests.yml`
  are mirrored verbatim to `AllenCell/biofile-segmentation` (neither is in
  `NEVER_SYNC_RE`). That repo has no self-hosted runner, so a bare custom label
  would leave its jobs queued until they timed out on every push. `test.yml`
  handles this with hosted fallbacks; `gpu-tests.yml` cannot fall back — a
  hosted runner has no GPU — so its jobs skip instead, gated on the variable
  being non-empty.

`status-check` ("All Checks Passed") is deliberately **not** indirected. It is
the check branch protection requires, it runs for three seconds, and a single
self-hosted runner serves one job at a time — putting the merge gate behind the
same queue as the test jobs would delay every PR for a fraction of a cent.

## Security rules

!!! danger "Never register a runner on the public mirror"
    A self-hosted runner on a public repository lets any fork pull request
    execute arbitrary code on your machine. `AllenCell/biofile-segmentation` is
    public. Register runners **only** on `derekthirstrup/BFS`.

Even on the private repo, set **Settings → Actions → General → Fork pull request
workflows** to require approval for outside collaborators.

## Registering the native Windows runner

Get the current download command and token from **Settings → Actions → Runners →
New self-hosted runner → Windows** — the version and checksum change, so use the
page rather than a copied snippet. Then configure it with labels:

From an **elevated** PowerShell in the runner directory:

```powershell
./config.cmd --url https://github.com/AllenCell/biofile-segmentation `
             --token <TOKEN> `
             --labels bfs-win,gpu `
             --name bfs-win --unattended --runasservice
```

`--runasservice` is required with `--unattended`: interactive `config.cmd` asks
whether to install the service, and the unattended path skips that prompt, so
without the flag you get a runner that only runs while a console is open. Manage
it afterwards with the Windows helper `svc.cmd` (`status` / `stop` / `start` /
`uninstall`) or through Windows Services — `svc.sh` is the Linux and macOS
helper and does not exist here.

Then set `WINDOWS_RUNNER=bfs-win` and `WINDOWS_GPU_RUNNER=bfs-win`.

Two Windows-specific settings on the box itself:

```powershell
git config --global core.autocrlf input
```

This repository uses LF everywhere (see `.gitattributes`). Without it a runner
checkout produces the 100k-line CRLF diff `CLAUDE.md` warns about.

If you ever want the `gui` marker to run, start the runner interactively with
`./run.cmd` instead of installing it as a service. A Windows service runs in
session 0 with no desktop, so Qt widget tests fail there. The workflows exclude
`gui` from the GPU suite for exactly this reason.

## Registering the WSL2 Linux runner

The runner is an ordinary Linux binary, so registration is the standard flow
inside the distro. Three WSL-specific pieces make it survive reboots.

**1. Enable systemd** so the runner can install as a service. In the distro:

```ini
# /etc/wsl.conf
[boot]
systemd=true
```

Then `wsl --shutdown` from Windows and reopen the distro.

**2. Register and install the service** (token from the same Settings page,
Linux tab):

```bash
./config.sh --url https://github.com/AllenCell/biofile-segmentation \
            --token <TOKEN> \
            --labels bfs-wsl,gpu \
            --name bfs-wsl --unattended
sudo ./svc.sh install
sudo ./svc.sh start
```

Set `LINUX_RUNNER=bfs-wsl` and `LINUX_GPU_RUNNER=bfs-wsl`.

**3. Start WSL at boot.** WSL2 does not launch a distro on its own, so systemd
never starts and the runner stays offline until you open a terminal. Add a
Windows Task Scheduler task triggered *At log on* (or at startup, if the runner
should come up before you sign in) running:

```
wsl.exe -d Ubuntu --exec /bin/true
```

Booting the distro is enough; systemd brings the runner up behind it.

### Cap WSL's CPU and memory

`test.yml` runs Test (Linux) and Test (Windows) in parallel, so both runners are
usually busy at once. Left alone they would each see all 32 cores and each spawn
32 xdist workers.

```ini
# %UserProfile%\.wslconfig
[wsl2]
processors=16
memory=48GB
```

This is the tidiest fix available, because the suite uses `-n logical`, which
reads `psutil.cpu_count(logical=True)` *inside* WSL. Capping the distro
automatically caps the worker count — no workflow change needed. Cap the Windows
side by editing its `pytest` invocation if it turns out to contend.

Memory, not cores, is the real ceiling for a 3D imaging suite: each xdist worker
holds its own volumes. If you see OOM kills, lower `processors` before anything
else.

### CUDA inside WSL

CUDA works in WSL2 through `/dev/dxg` and the **Windows** NVIDIA driver. Install
the CUDA toolkit inside the distro if you need `nvcc`, but never install a Linux
*display* driver there — it breaks the passthrough. Verify with `nvidia-smi`
inside WSL before setting `LINUX_GPU_RUNNER`.

Both cards are visible from both sides, and WSL2 shares the Windows GPU rather
than passing a device through, so a WSL job and a Windows job hitting the same
card contend for VRAM. The defaults pin them apart — `LINUX_GPU_DEVICES=0`,
`WINDOWS_GPU_DEVICES=1`.

!!! warning "Never set a GPU devices variable to an empty string"
    `CUDA_VISIBLE_DEVICES=""` hides *every* device rather than none of them, so
    the whole GPU suite would turn into silent skips — a green run that tested
    nothing. Leave the variable unset to take the default, or name a device.

## How the GPU jobs get their CUDA stack

`gpu-tests.yml` does not resolve cupy/torch/cellpose per job. It creates a venv
with `--system-site-packages` from an interpreter you point it at:

```
GPU_TEST_PYTHON_LINUX = /home/you/miniforge3/envs/bfs2/bin/python
GPU_TEST_PYTHON_WINDOWS = C:\Users\you\miniforge3\envs\bfs2\python.exe
```

The job inherits the multi-GB CUDA stack from that environment and installs only
`bfs2` (editable) plus the test tooling into the workspace venv. Nothing writes
outside the workspace, so the environment you develop in is not mutated.

This also sidesteps a real packaging problem: `cp_measure` pulls in
`centrosome`, which has no cp313 wheel on PyPI and needs a C compiler to build —
which is why `install.sh` and `install.ps1` stage a prebuilt wheel from this
repo's own releases. Inheriting a working environment avoids repeating that
dance on every CI run.

## Operating notes

**Jobs install into a workspace venv, not the system interpreter.** Every job in
`test.yml` now creates `.venv` and puts it on `PATH`. This is what stops CI from
mutating your workstation's Python. `actions/checkout` runs `git clean -ffdx`,
so the venv is rebuilt each job — cheap, because uv's cache persists in the
runner user's home between jobs.

**Actions Cache Storage is disabled when self-hosted.** `enable-cache` is gated
on the runner variable being empty. Uploading a cache to GitHub when it already
lives on the machine is a billed SKU and pure latency.

**Ephemeral vs persistent.** Adding `--ephemeral` to `config` makes the runner
handle one job then deregister, which is the strongest isolation but needs
re-registration automation. The workspace venv plus `git clean -ffdx` covers the
common cases, so persistent is a reasonable default here. Prune `_work` and the
uv cache periodically either way.

**If the box is off, jobs queue** — up to 24 hours, then fail. Clear the runner
variables if it will be down for a while.

**Docker builds still run hosted.** `docker.yml` and `docker-full.yml` use
`cache-to: type=gha`, which is the likely bulk of the Actions Cache Storage
line. Moving that build to a self-hosted runner and switching to `type=local`
would remove it, but it needs Docker and substantial free disk on the runner.

## Once the runners are live

`test.yml` currently skips Test (Windows) on `synchronize` events, because that
job was the single most expensive thing in the repository. On a self-hosted
runner it is free — revert that gate so Windows runs on every push again. The
draft-PR gate is still worth keeping: it saves the workstation's time, not just
GitHub's.
