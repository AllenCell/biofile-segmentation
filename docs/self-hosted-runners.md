# Self-Hosted CI Runners

GitHub-hosted runners are the repository's largest recurring cost, and they
cannot run the GPU test suite at any price tier. A single workstation registered
as a self-hosted runner solves both: self-hosted minutes are not metered, and
the `gpu` / `requires_cellpose` markers finally execute somewhere.

This page covers registering a native Windows runner and a WSL2 Linux runner on
the same machine, and the repository variables that switch CI over to them.

!!! note "Current host (since 2026-11-26)"
    One RTX 5090 (32 GB), 16 cores / 32 threads, 125 GB RAM, WSL distro
    `Ubuntu-26.04`. Runners `bfs-5090-wsl`, `bfs-5090-wsl-2`, `bfs-5090-wsl-3`
    (label `bfs-wsl`, in `~/actions-runner-wsl{,2,3}`) and `bfs-5090-win`
    (label `bfs-win`, in `C:\actions-runner-win`). The previous host, a
    64-thread, two-GPU Threadripper, is decommissioned; figures below that came
    from it are marked as such.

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
| `LINUX_RUNNER` | `test.yml`: Lint, Dependency Audit, Test (Linux), Docs Build | falls back to `ubuntu-latest` |
| `LINUX_RUNNER` | `docker.yml`: Docker Image Build & Push | job is **skipped** (no hosted fallback — a hosted runner cannot see the models tree) |
| `WINDOWS_RUNNER` | `test.yml`: Test (Windows) | falls back to `windows-latest` |
| `LINUX_GPU_RUNNER` | `gpu-tests.yml`: GPU Tests (WSL) | job is **skipped** |
| `WINDOWS_GPU_RUNNER` | `gpu-tests.yml`: GPU Tests (Windows) | job is **skipped** |
| `GPU_TEST_PYTHON_LINUX` | GPU Tests (WSL) | defaults to `python3` |
| `GPU_TEST_PYTHON_WINDOWS` | GPU Tests (Windows) | defaults to `python` |
| `LINUX_GPU_DEVICES` | GPU Tests (WSL) | defaults to `0` |
| `WINDOWS_GPU_DEVICES` | GPU Tests (Windows) | defaults to `1` |
| `WINDOWS_PYTEST_WORKERS` | `test.yml`: Test (Windows) `-n` | defaults to `logical` |
| `MODELS_CACHE_DIR` | `docker.yml`: local ext4 cache of the models bundle | **build fails** |
| `MODELS_SOURCE_DIR` | `docker.yml`: canonical models tree to re-sync from | **build fails** unless `MODELS_ALLOW_STALE=1` |
| `MODELS_ALLOW_STALE` | `docker.yml`: build from an unverifiable cache | unset = require verification |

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

```text
wsl.exe -d Ubuntu --exec /bin/true
```

Booting the distro is enough; systemd brings the runner up behind it.

### CPU: worker count and per-worker threads

`test.yml` runs Test (Linux) and Test (Windows) in parallel, so both runners are
usually busy at once. The Linux suite uses `-n logical`, which reads
`psutil.cpu_count(logical=True)` *inside* WSL — all 32 threads on the current
host — and Windows uses `WINDOWS_PYTEST_WORKERS` (currently `8`).

The bigger cost was not the worker count but the threads *inside* each worker:
every worker's numpy/OpenMP/numba pools sized themselves to every CPU, so 32
workers ran 11–21k native threads at load average 84–150. The two pytest steps
now pin `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`NUMEXPR_NUM_THREADS` and `NUMBA_NUM_THREADS` to `1` (#947). Measured on this
host with the exact Linux command from an ext4 checkout: 223 s → 170 s, load
average 84–90 → 54.

Do not cap the runner services with a systemd CPU quota to keep the desktop
responsive — it slows CI, which is the opposite of the point. A `.wslconfig`
`processors=` cap is an option, but it caps all of your own WSL work too:

```ini
# %UserProfile%\.wslconfig   (optional; requires `wsl --shutdown`)
[wsl2]
processors=16
```

Memory, not cores, is the real ceiling for a 3D imaging suite: each xdist worker
holds its own volumes. If you see OOM kills, reduce workers before anything
else.

!!! warning "Benchmark from ext4, never from `/mnt/c` or `/mnt/d`"
    The same full suite took 845 s from a `/mnt/d` worktree and 223 s from an
    ext4 one. The runner's `_work` directory is on ext4; a benchmark on a
    Windows drive measures the 9p filesystem, not the change.

### CUDA inside WSL

CUDA works in WSL2 through `/dev/dxg` and the **Windows** NVIDIA driver. Install
the CUDA toolkit inside the distro if you need `nvcc`, but never install a Linux
*display* driver there — it breaks the passthrough. Verify with `nvidia-smi`
inside WSL before setting `LINUX_GPU_RUNNER`.

WSL2 shares the Windows GPU rather than passing a device through, so a WSL job
and a Windows job hitting the same card contend for VRAM. The defaults
(`LINUX_GPU_DEVICES=0`, `WINDOWS_GPU_DEVICES=1`) assume a two-GPU host and pin
the jobs apart. **On a single-GPU host set `WINDOWS_GPU_DEVICES=0`** — device
`1` does not exist there, and the Windows GPU suite turns into silent skips.
The current host has one GPU, so both GPU jobs share it.

!!! warning "Never set a GPU devices variable to an empty string"
    `CUDA_VISIBLE_DEVICES=""` hides *every* device rather than none of them, so
    the whole GPU suite would turn into silent skips — a green run that tested
    nothing. Leave the variable unset to take the default, or name a device.

## How the GPU jobs get their CUDA stack

`gpu-tests.yml` does not resolve cupy/torch/cellpose per job. It creates a venv
with `--system-site-packages` from an interpreter you point it at:

```text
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

**Docker builds run self-hosted too.** `docker.yml` runs on `LINUX_RUNNER` (skipped when
it is unset) and builds with `podman build --layers`, so its build cache is podman's local
overlay store on the runner rather than `cache-to: type=gha`. The runner needs podman and
substantial free disk (the image is ~23 GB; the first cold build took 23.5 min).

- **Podman on a fresh Ubuntu defines no unqualified-search registries**, so the
  Dockerfile's `FROM nvidia/cuda:...` fails with `short-name ... did not resolve to an
  alias`. Add `unqualified-search-registries = ["docker.io"]` to
  `~/.config/containers/registries.conf` for the runner's user.
- **Enable linger** (`sudo loginctl enable-linger $USER`). The runner service has no
  login session, so `/run/user/<uid>` exists only while someone is logged in, and the
  docker job's environment step fails otherwise.
- **The models bundle is local**: `MODELS_SOURCE_DIR=/mnt/d/dev/bfs_models/models`,
  cache `~/bfs2-models-cache` (built with `scripts/sync_models_cache.sh`).

## Provisioning gaps a fresh box will hit

Registering both runners is necessary but not sufficient. A hosted runner image
ships a large amount of preinstalled state that a workstation does not, and each
gap below produced a green-looking setup that failed on the first real job.
All of these were hit provisioning this repository's own runners.

**`pwsh` is not installed for the service account.** Test (Windows) and GPU
Tests (Windows) both use `shell: pwsh`, which means PowerShell 7 — not the
PowerShell 5.1 that ships with Windows. Without it every step fails immediately.
A Microsoft Store (or `.msixbundle`) install does not count: it is per-user, and
`NETWORK SERVICE` cannot run it. PowerShell 7.7 ships no MSI, so unpack the
`PowerShell-<ver>-win-x64.zip` release asset into `C:\Program Files\PowerShell\7`,
add that directory to the machine PATH, and reboot (or restart the runner
service) so the service picks up the new PATH.

**Smart App Control blocks unsigned native modules.** A clean Windows 11 install
enables it, and it refused CuPy's `core.cp313-win_amd64.pyd` with
`An Application Control policy has blocked this file` — and would refuse any other
unsigned `.pyd`, including this repository's own prebuilt wheels. Check
`HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy\VerifiedAndReputablePolicyState`
(`1` = enforcing) and Code Integrity events 3033/3077. Turning it off is the only
fix, and it cannot be turned back on without reinstalling Windows.

**The Linux runner needs `libicu`.** `config.sh` stops with
`Libicu's dependencies is missing for Dotnet Core 6.0`; on Ubuntu 26.04 the
package is `libicu78`.

**`setup-python` may not be able to install Python as a service account.** When
the version is not already in the tool cache the action installs it, and on
Windows that path runs the python.org installer, which writes to `HKLM`. Under
`NT AUTHORITY\NETWORK SERVICE` that failed here with
`Remove-Item : Requested registry access is not allowed`, taking the job down at
step 4. A service account with the necessary privileges can get through it; if
yours cannot, pre-populate the tool cache so the action finds Python and never
installs:

```text
$RUNNER_TOOL_CACHE/Python/<x.y.z>/x64/          <- a real portable CPython
$RUNNER_TOOL_CACHE/Python/<x.y.z>/x64.complete  <- empty marker file
```

Resolve the root from the runner's own `RUNNER_TOOL_CACHE` (or whatever
`AGENT_TOOLSDIRECTORY` overrides it to) rather than assuming a path — it only
defaults to `<runner>\_work\_tool`.

Without the `.complete` marker the action ignores the directory. `uv python
install 3.13` produces a suitable tree to copy from; delete the
`Lib\EXTERNALLY-MANAGED` marker in the copy if you also intend to install into
it.

**`sh` is not on PATH.** Composite actions shell out to `sh`; the codecov action
does, and dies with `sh: command not found`. Git for Windows provides
`sh.exe` in `C:\Program Files\Git\bin`, but a default install only puts
`Git\cmd` on PATH. Add `Git\bin` to the machine PATH. It contains only
`bash.exe`, `git.exe` and `sh.exe`, so it shadows nothing.

**Symlink tests need `SeCreateSymbolicLinkPrivilege`.** `NETWORK SERVICE` does
not hold it, so `os.symlink` raises
`OSError: [WinError 1314] A required privilege is not held by the client`.
Enable Developer Mode (`HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\AppModelUnlock`
→ `AllowDevelopmentWithoutDevLicense=1`); CPython then retries with
`SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE`.

**Set `git config --system`, not `--global`.** The `core.autocrlf input` guard
against the 100k-line CRLF diff has to apply to the *service* account, not to
your user. Same for `core.longpaths true`.

## Building the Windows interpreter for the GPU job

Two constraints make this less obvious than the Linux side, where a conda env
just works.

**It must be a base interpreter, not a venv.** `uv venv --python <p>
--system-site-packages` resolves `<p>` through to its *base* and inherits that
site-packages. Point `GPU_TEST_PYTHON_WINDOWS` at an `install.ps1`-produced
`.venv` and the job's venv silently inherits an empty site-packages, then dies on
import. Check the child's `pyvenv.cfg`: `home =` must be the interpreter you
meant. A conda env or a standalone CPython qualifies; a venv does not.

**Install with `UV_LINK_MODE=copy`** — in PowerShell, `$env:UV_LINK_MODE = 'copy'`
in the same process that runs the install (set it for the service account too if
that account will install packages later). uv hardlinks from its cache by default, and
hardlinks share a single ACL — so packages installed into a machine-wide
location keep the *cache's* profile-only ACL (`SYSTEM`, `Administrators`, you)
and `NETWORK SERVICE` gets `PermissionError: [WinError 5] Access is denied`
loading `torch\lib\c10.dll`. Do not fix this by relaxing the ACL: the inode is
shared with your uv cache and any conda env installed from it, so you would be
editing your own dev environment. Reinstall with copies instead.

The dependency set comes from `install/requirements/locked/py313-windows.txt`,
installed with `--index-strategy unsafe-best-match` — the flag the lockfile was
compiled with, recorded in its header but not embedded in the file. Without it
`certifi` resolves only against the torch index and the solve fails. Pre-install
the SHA-pinned prebuilt `mahotas` wheel first (no cp313 win_amd64 on PyPI), and the
SHA-pinned `-pillow12` `centrosome` wheel (`install.ps1` has both pins): upstream
`centrosome==1.3.4` declares `pillow<12` and conflicts with the locked pillow 13.
Then add `cuda-toolkit[cublas,cudart,cufft,curand,cusolver,cusparse,nvrtc]==13.*`
(`CUPY_CTK_HEADER_SPEC` in `install/bfs2_installer.py`): the Windows lock carries
no CUDA headers, so without it CuPy imports but every kernel compile fails with
`Failed to find CUDA headers`. Smoke-test the interpreter with a CuPy kernel, a
torch `matmul` and a `bmm` before pointing `GPU_TEST_PYTHON_WINDOWS` at it.

The job installs `bfs2` with `--no-deps`, so this interpreter must carry the
*entire* dependency set, not just the CUDA stack.

## Once the runners are live

Test (Windows) skipping `synchronize` was a hosted-cost measure, so that gate is
now keyed to `vars.WINDOWS_RUNNER`. Set, Windows runs on every non-draft PR event
this workflow subscribes to — `opened`, `synchronize`, `reopened`,
`ready_for_review`. Unset, the mirror keeps the cost gate, which admits all of
those except `synchronize`. The draft-PR gate applies either way — it saves the
workstation's time, not just GitHub's.

Set `WINDOWS_PYTEST_WORKERS` once you see how the box behaves. `-n logical` reads
every logical CPU on the host and pins every core while the WSL runner is doing
the same beside it. It was 16 on the 64-thread Threadripper; it is 8 on the
current 32-thread host.

### Run more than one runner per machine

A runner serves **one job at a time**, so a single WSL runner makes every Linux
job queue behind the last — Lint, Dependency Audit, Test (Linux) and Docs Build
all target `LINUX_RUNNER`. Measured before the audit was split out, when there
were three: 48s + 10s + 141s of wall-clock for work with no ordering requirement
beyond `needs:`. Budget for four jobs now, and note that Dependency Audit is the
second-longest at roughly 48s.

Register additional runners in their own directories (`~/actions-runner-wsl2`,
`-wsl3`) with the *same* `bfs-wsl` label and distinct `--name`s; jobs then
distribute across them. They share one `~/.cache/uv`, which is safe — uv locks
it. Three runners covers the current four-job Linux fan-out, since Docs Build
(~10s) finishes long before the others.

Two things to watch when adding them:

- `config.sh` snapshots `$PATH` into `.path`, and `runsvc.sh` exports it verbatim
  for every job. Run `config.sh` from a shell with no conda env activated, or
  overwrite `.path` before `svc.sh start`, otherwise the runner bakes in your dev
  environment ahead of `/usr/bin` plus every `/mnt/c/...` Windows path (which
  makes each `PATH` lookup stat across the 9p filesystem). `svc.sh` only writes
  the systemd unit — it is not where this comes from, so re-installing the
  service does not fix a polluted `.path`.
- More runners means more jobs at once, so re-check the CPU maths: the Linux
  worker count (all logical CPUs WSL sees) plus `WINDOWS_PYTEST_WORKERS` is what
  competes for the host.

Removing the serialization only exposes whatever the next constraint is — here
it was `needs: lint`, which had been hidden behind the queue.
