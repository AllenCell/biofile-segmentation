# cp314t wheel builds

NVIDIA, pytorch/TensorRT, triton-windows and pywin32 publish cp313 and cp314 wheels but no
free-threaded **cp314t** ones (and Qt for Python publishes only abi3 wheels, which 3.14t cannot load), so BFS builds these wheels itself and the installer
downloads them from the public release repo `derekthirstrup/bfs2-wheels`:

| Wheel | Script(s) | Release tag | Installer pin (`install/bfs2_installer.py`) |
|---|---|---|---|
| `tensorrt-11.4.0.106-cp314-cp314t-{linux_x86_64,win_amd64}.whl` | `tensorrt_linux.sh`, `tensorrt_windows.ps1` (+ `make_wheel.{sh,ps1}`, `tensorrt_smoke.py`; see the TensorRT note below) | `tensorrt-wheels-v11.4.0.106` | `TENSORRT_CP314T_SHA256["linux_x86_64" / "win_amd64"]` |
| `torch_tensorrt-<ver>-cp314-cp314t-{manylinux_2_39_x86_64,win_amd64}.whl` (not installed for now, see below) | `torch_tensorrt_linux.sh`, `torch_tensorrt_windows.sh` | `torch-tensorrt-wheels-v<ver>` | none until torch-tensorrt returns |
| `triton_windows-3.9.0.post30-cp314-cp314t-win_amd64.whl` | `triton_windows.ps1` | `freethreaded-wheels-v1` | `TRITON_CP314T_SHA256["win_amd64"]` |
| `pywin32-312-cp314-cp314t-win_amd64.whl` | none (inline in the `build-pywin32` job; hosted CI only) | `freethreaded-wheels-v1` | `PYWIN32_CP314T_SHA256["win_amd64"]` |
| `shiboken6-6.12.0-cp314-cp314t-{win_amd64,manylinux_2_34_x86_64}.whl`, `pyside6_essentials-6.12.0-cp314-cp314t-{...}.whl` | `pyside6_windows.ps1`, `pyside6_linux.sh` (+ `pyside6_cp314t.patch`, `pyside6_wheel_gate.py`, `pyside6_smoke.py`) | `freethreaded-wheels-v1` | `PYSIDE6_CP314T_SHA256[<platform tag>]["shiboken6" / "pyside6_essentials"]` |

The GitHub workflows (`build-tensorrt-wheels.yml`, `build-torch-tensorrt-wheels.yml`,
`build-freethreaded-wheels.yml` jobs `build-triton-windows` and `build-pyside6-*`) call these same scripts,
so a local build runs exactly the code CI runs and costs no Actions minutes.
Each script's header lists its environment variables / parameters; the defaults are
the versions above.

**torch-tensorrt is not installed for now.** No release supports torch 2.15 and TensorRT
11.4 (2.14.0 needs torch < 2.15; the 2.15.0 test build needs TensorRT < 11.4). The
`torch_tensorrt_*` scripts and `build-torch-tensorrt-wheels.yml` still default to 2.14.0
and are kept for when torch-tensorrt 2.15 (targeting TensorRT 11.4) is released: bump
their defaults, rebuild, and restore the `TORCH_TENSORRT_*` pins and the
`_preinstall_torchtensorrt_py314` step in `install/bfs2_installer.py`.

**TensorRT: one version on every interpreter.** The cp314t wheel holds only NVIDIA's
pybind11 binding module plus NVIDIA's own `tensorrt/` Python files (byte-identical to
the `tensorrt-cu13-bindings` cp314 wheel), and declares
`Requires-Dist: tensorrt-cu13-libs==<version>`. libnvinfer, the builder resources and
Myelin therefore come from the same PyPI wheel on 3.13, 3.14 and 3.14t, which is why
pyproject's `[tensorrt]` extra pins `tensorrt==<version>` exactly instead of a range;
`tests/test_wheel_build_scripts.py` fails if that pin, `TENSORRT_CP314_VERSION`, these
scripts' defaults or the workflow's dispatch defaults disagree. Bump them together.

From tag `v11.4` the bindings build only through NVIDIA's top-level CMake build
(`-DBUILD_PYTHON=ON`; `python/CMakeLists.txt` is a subdirectory of it, and the old
standalone `TRT_BUILD_ENABLE_NEW_PYTHON_FLOW=OFF` flow is gone). The scripts configure it
with plugins, parsers and samples OFF, import the GA package through its CMake config
(`CMAKE_PREFIX_PATH`), and build only the `tensorrt_bindings_tensorrt_3.14` target, which
`make_wheel.{sh,ps1}` packages. Three things that build needs and the old one did not:

- **The whole GA package.** Its CMake config fails the configure if any file it imports
  is missing, including the per-arch builder-resource libraries and `trtexec`, so
  nothing is excluded on extraction any more. NVIDIA's 11.4 Windows zip itself omits
  `bin\tensorrt_player.exe`, which its config imports; `tensorrt_windows.ps1` writes an
  empty placeholder (nothing in the bindings build uses it).
- **A CUDA compiler.** The top-level project enables the CUDA language. The Linux image
  has nvcc; on Windows CMake is pointed at `CUDA_PATH` (`-T cuda=...`), which must hold
  the toolkit's Visual Studio integration (`extras\visual_studio_integration`).
- **`-DTRT_BUILD_PLATFORM=x86_64` on Windows.** The bindings CMake accepts only
  `x86_64`/`aarch64`, and its default, `CMAKE_SYSTEM_PROCESSOR`, is `AMD64` there.

The binding module does not declare `Py_MOD_GIL_NOT_USED`, so importing it re-enables
the GIL on 3.14t (NVIDIA's sources; the smoke test reports it). Wheels land in
`<repo>/dist/` (override with `DIST_DIR` / `-DistDir`). None of the builds needs a GPU;
`tensorrt_smoke.py` also builds a one-layer engine when a CUDA device is visible.

## Local, Linux or WSL2 (docker or podman)

```bash
install/wheel_builds/run_in_cuda_container.sh tensorrt_linux.sh        # ~15 min
install/wheel_builds/run_in_cuda_container.sh torch_tensorrt_linux.sh  # ~1-1.5 h
```

Runs in `nvidia/cuda:13.2.1-devel-ubuntu24.04` (override with `CUDA_IMAGE`; pick the
engine with `CONTAINER_ENGINE=podman`). Needs ~40 GB free for the torch-tensorrt build.
The wheels in `dist/` are handed back to you: they are chowned to the owner of the mounted
repository as the container sees it, which under rootless podman is root (0), not your uid.
If an older run left `dist/` owned by a sub-uid such as 100999, `podman unshare chown -R 0:0 dist`
returns it.

PySide6 (shiboken6 + PySide6_Essentials) builds in the manylinux image instead, ~10 min
at 16 jobs, and finishes with a napari Viewer smoke test under Xvfb:

```bash
CUDA_IMAGE=quay.io/pypa/manylinux_2_34_x86_64 install/wheel_builds/run_in_cuda_container.sh pyside6_linux.sh
```

## Local, Windows workstation

Prerequisites: Visual Studio 2022 Build Tools (C++ workload, MSVC v143), CUDA 13.2
toolkit (sets `CUDA_PATH`), Git for Windows (Git Bash), PowerShell 7, `uv`, and for
torch-tensorrt `bazelisk` on `PATH` as `bazel`. Run from a **Developer PowerShell for
VS 2022** at the repo root:

```powershell
./install/wheel_builds/tensorrt_windows.ps1        # add -Python <python.org 3.14t python.exe> if uv's 3.14t lacks libs\python314t.lib
& "C:\Program Files\Git\bin\bash.exe" install/wheel_builds/torch_tensorrt_windows.sh
./install/wheel_builds/triton_windows.ps1
./install/wheel_builds/pyside6_windows.ps1 -WorkDir C:\p6   # keep it short: the build tree is deep
```

`pyside6_windows.ps1` loads `vcvars64` itself (VS 2022 or newer) and bundles the MSVC
runtime of the compiler that built the wheels into `shiboken6/`, as the official wheels
do. Outside Actions its smoke test builds a napari `Viewer` with the native platform
plugin; under Actions it stops before the Viewer (Qt's offscreen plugin and a CI
service session have no OpenGL 2 context, which fails with the official abi3 wheels
too), so run it on a desktop once per new version. The release notes point LGPL
recipients at the build-script patch, so after publishing a new PySide6 version attach it
once, under a new name and never with `--clobber`:
`gh release upload freethreaded-wheels-v1 -R derekthirstrup/bfs2-wheels pyside6-<version>-cp314t-pyside-setup.patch`
(a copy of `pyside6_cp314t.patch`).

## GitHub Actions, hosted runners

Actions -> *Build tensorrt Wheels* / *Build torch-tensorrt Wheels* / *Build free-threaded
(cp314t) Wheels* -> Run workflow, defaults as-is. The `publish` job uploads to the release
(with `--clobber`) using the `WHEELS_REPO_PAT` secret and prints the SHA256s.
The free-threaded workflow is different: pick one package with **only** (`triton-windows`,
`pywin32`, `pyside6` (both platforms), `pyside6-windows`, `pyside6-linux`, or `all`), and its `publish` job refuses to run if any built wheel's filename is
already in `freethreaded-wheels-v1`, because released installers pin those SHA256s. A
rebuild of a published wheel therefore needs a new version or filename.

`pywin32-312-cp314-cp314t-win_amd64.whl` (pin: `PYWIN32_CP314T_SHA256["win_amd64"]`) is
built only by the `build-pywin32` job on the hosted `windows-2022` runner, from the
official `mhammond/pywin32` tag `b312`. It needs MSVC v143 with the C++ ATL and MFC
components (for Pythonwin/win32ui), which the self-hosted Windows runner does not have.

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
install/wheel_builds/publish_wheels.sh tensorrt-wheels-v11.4.0.106 dist/tensorrt-11.4.0.106-cp314-cp314t-*.whl
install/wheel_builds/publish_wheels.sh freethreaded-wheels-v1 dist/triton_windows-3.9.0.post30-cp314-cp314t-win_amd64.whl
```

The script prints each wheel's SHA256, creates the release if it is missing, and refuses to
overwrite an existing asset unless you pass `--clobber` first. Paste the SHA256s into
`install/bfs2_installer.py`: `TENSORRT_CP314T_SHA256`, `TRITON_CP314T_SHA256`,
`PYSIDE6_CP314T_SHA256`.
