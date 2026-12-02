# cp314t wheel builds

NVIDIA, pytorch/TensorRT and triton-windows publish cp313 and cp314 wheels but no
free-threaded **cp314t** ones, so BFS builds three wheels itself and the installer
downloads them from the public release repo `derekthirstrup/bfs2-wheels`:

| Wheel | Script(s) | Release tag | Installer pin (`install/bfs2_installer.py`) |
|---|---|---|---|
| `tensorrt-11.1.0.106-cp314-cp314t-{linux_x86_64,win_amd64}.whl` | `tensorrt_linux.sh`, `tensorrt_windows.ps1` | `tensorrt-wheels-v11.1.0.106` | `TENSORRT_CP314T_SHA256["linux_x86_64" / "win_amd64"]` |
| `torch_tensorrt-2.14.0-cp314-cp314t-{manylinux_2_39_x86_64,win_amd64}.whl` | `torch_tensorrt_linux.sh`, `torch_tensorrt_windows.sh` | `torch-tensorrt-wheels-v2.14.0` | `TORCH_TENSORRT_SHA256["cp314t"][<platform tag>]` |
| `triton_windows-3.8.0.post29-cp314-cp314t-win_amd64.whl` | `triton_windows.ps1` | `freethreaded-wheels-v1` | `TRITON_CP314T_SHA256["win_amd64"]` |

The GitHub workflows (`build-tensorrt-wheels.yml`, `build-torch-tensorrt-wheels.yml`,
`build-freethreaded-wheels.yml` job `build-triton-windows`) call these same scripts,
so a local build runs exactly the code CI runs and costs no Actions minutes.
Each script's header lists its environment variables / parameters; the defaults are
the versions above. Wheels land in `<repo>/dist/` (override with `DIST_DIR` / `-DistDir`).
None of the builds needs a GPU.

## Local, Linux or WSL2 (docker or podman)

```bash
install/wheel_builds/run_in_cuda_container.sh tensorrt_linux.sh        # ~15 min
install/wheel_builds/run_in_cuda_container.sh torch_tensorrt_linux.sh  # ~1-1.5 h
```

Runs in `nvidia/cuda:13.2.1-devel-ubuntu24.04` (override with `CUDA_IMAGE`; pick the
engine with `CONTAINER_ENGINE=podman`). Needs ~40 GB free for the torch-tensorrt build.

## Local, Windows workstation

Prerequisites: Visual Studio 2022 Build Tools (C++ workload, MSVC v143), CUDA 13.2
toolkit (sets `CUDA_PATH`), Git for Windows (Git Bash), PowerShell 7, `uv`, and for
torch-tensorrt `bazelisk` on `PATH` as `bazel`. Run from a **Developer PowerShell for
VS 2022** at the repo root:

```powershell
./install/wheel_builds/tensorrt_windows.ps1        # add -Python <python.org 3.14t python.exe> if uv's 3.14t lacks libs\python314t.lib
& "C:\Program Files\Git\bin\bash.exe" install/wheel_builds/torch_tensorrt_windows.sh
./install/wheel_builds/triton_windows.ps1
```

## GitHub Actions, hosted runners

Actions -> *Build tensorrt Wheels* / *Build torch-tensorrt Wheels* / *Build free-threaded
(cp314t) Wheels* -> Run workflow, defaults as-is. The `publish` job uploads to the release
(with `--clobber`) using the `WHEELS_REPO_PAT` secret and prints the SHA256s.
Note the free-threaded workflow also rebuilds and re-uploads every other cp314t wheel in
`freethreaded-wheels-v1`, which then all need re-pinning in `FREETHREADED_WHEELS`.

## GitHub Actions, self-hosted runners (no Actions minutes)

Same, with **self_hosted** ticked. The build jobs then run on `vars.LINUX_RUNNER` /
`vars.WINDOWS_RUNNER` (repository variables, as in `test.yml`); the job fails at once if
the variable is unset. Hosted-only steps (disk freeing, the Jimver CUDA install,
`choco install bazelisk`) are skipped, so the self-hosted machine must already have what the
"Local" sections list (Linux: docker or podman). The small `publish` job stays on
`ubuntu-latest`.

## Publish a local build

```bash
gh auth login   # an account with contents:write on derekthirstrup/bfs2-wheels
install/wheel_builds/publish_wheels.sh tensorrt-wheels-v11.1.0.106 dist/tensorrt-11.1.0.106-cp314-cp314t-*.whl
install/wheel_builds/publish_wheels.sh torch-tensorrt-wheels-v2.14.0 dist/torch_tensorrt-2.14.0-cp314-cp314t-*.whl
install/wheel_builds/publish_wheels.sh freethreaded-wheels-v1 dist/triton_windows-3.8.0.post29-cp314-cp314t-win_amd64.whl
```

The script prints each wheel's SHA256, creates the release if it is missing, and refuses to
overwrite an existing asset unless you pass `--clobber` first. Paste the SHA256s into
`install/bfs2_installer.py`: `TENSORRT_CP314T_SHA256`, `TORCH_TENSORRT_SHA256["cp314t"]`,
`TRITON_CP314T_SHA256`.
