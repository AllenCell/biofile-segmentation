# opencv-python-headless fork — Python 3.14t wheel build (staging)

This directory stages the files that need to land in a new
`derekthirstrup/opencv-python` GitHub repository to produce a real
cp314t-compatible wheel for `opencv-python-headless`. It is **not used
by BFS2 at runtime**; it exists only as a copy-paste source for the
fork repo.

## Why this exists

Upstream `opencv-python-headless` wheels are tagged `abi3` (the stable
ABI for GIL-enabled Python). On Windows free-threaded CPython 3.14t,
there is no `python3.dll` stable-ABI forwarder, so loading abi3
extensions fails with:

```text
ImportError: DLL load failed while importing cv2:
The specified module could not be found.
```

The fix is a **one-line change** in opencv-python's `setup.py` that
disables the Limited API when building under free-threaded Python,
producing a proper cp314t-tagged binary instead. The change is staged
upstream in <https://github.com/opencv/opencv-python/pull/1051> but
hasn't been merged.

Until upstream merges it, this thin fork applies the patch at build
time (sed) and publishes wheels we can pre-install in the BFS installer.

## What lives here

```text
install/opencv_python_fork/
├── README.md                              ← this file
└── _github/
    └── workflows/
        └── py-build-314.yml               ← copy into the fork as
                                              .github/workflows/py-build-314.yml
```

The leading `_github/` is a placeholder so this directory does **not**
accidentally trigger a workflow inside the BFS repo itself.

## One-time fork setup

1. On GitHub, create a new **empty** repository at
   `derekthirstrup/opencv-python` — do **not** fork upstream
   `opencv/opencv-python` directly. The thin-fork pattern keeps the
   repo tiny; the workflow clones upstream at build time.
2. Locally (Git Bash on Windows works):
   ```bash
   cd /c/dev
   git init opencv-python-fork && cd opencv-python-fork
   git branch -M main
   mkdir -p .github/workflows
   # Pull the workflow from the BFS main branch (substitute a different
   # ref if you need an in-flight branch's version).
   curl -sL -o .github/workflows/py-build-314.yml \
       "https://raw.githubusercontent.com/derekthirstrup/BFS/main/install/opencv_python_fork/_github/workflows/py-build-314.yml"
   # Or copy from your local BFS checkout:
   # cp /c/dev/BFS2_main_source/BFS/install/opencv_python_fork/_github/workflows/py-build-314.yml .github/workflows/
   echo "# opencv-python thin fork — cp314t wheel build via PR #1051 patch" > README.md
   git add .
   git commit -m "ci: add cp314t wheel build workflow (PR #1051 patch)"
   git remote add origin git@github.com:derekthirstrup/opencv-python.git
   git push -u origin main
   ```
3. Make the new repo **public** (Settings → Danger Zone) so the BFS
   installer can `urllib.request.urlretrieve` the wheel without auth.

## Building the wheel

1. Open https://github.com/derekthirstrup/opencv-python/actions
2. Run the **Build opencv-python-headless Python 3.14t Wheel** workflow.
   Inputs default to `version=93, package_version=5.0.0.93`, matching
   BFS2's pin (`opencv-python-headless>=5,<6`). Upstream tag `93` is
   PyPI 5.0.0.93 — note the build numbers are not chronological, so tag
   `94` is 4.14.0.94, **not** a newer 5.x.
3. Wait ~30–45 min. The **Windows** (`win_amd64`) and **Linux**
   (`manylinux_2_39_x86_64`) legs run in parallel; each does a full opencv
   C++ compile via CMake, which is the bulk of the wall time. The Linux
   leg additionally runs `auditwheel repair` to bundle opencv's shared
   libs and stamp the `manylinux_2_39` tag (ubuntu-24.04 == glibc 2.39,
   matching the BFS Docker base — the only Linux 3.14t target that needs
   this wheel).
4. The `publish-release` job creates a GitHub release at tag
   `v5.0.0.93+py314` with both wheels attached.

## Wiring the SHA into BFS

1. Download both released wheels locally:
   ```bash
   base="https://github.com/derekthirstrup/opencv-python/releases/download/v5.0.0.93%2Bpy314"
   curl -sL -o cv2-win.whl   "$base/opencv_python_headless-5.0.0.93-cp314-cp314t-win_amd64.whl"
   curl -sL -o cv2-linux.whl "$base/opencv_python_headless-5.0.0.93-cp314-cp314t-manylinux_2_38_x86_64.manylinux_2_39_x86_64.whl"
   ```
2. Compute their SHA256s:
   ```bash
   sha256sum cv2-win.whl cv2-linux.whl
   ```
3. Update the constants in `install/bfs2_installer.py`:
   - `OPENCV_CP314_RELEASE` → point at the new fork release URL
   - `OPENCV_CP314T_VERSION` → `5.0.0.93`
   - `OPENCV_CP314T_SHA256["win_amd64"]` → the Windows wheel SHA256
   - `OPENCV_CP314T_SHA256[OPENCV_CP314T_LINUX_PLATFORM_TAG]` → the Linux SHA256
   - `OPENCV_CP314T_LINUX_PLATFORM_TAG` → the platform tag **as it appears in
     the asset filename**. `auditwheel repair --plat manylinux_2_39_x86_64`
     emits the compound `manylinux_2_38_x86_64.manylinux_2_39_x86_64`, not the
     plain tag it was asked for, and the installer builds its download URL from
     this constant — so a plain-tag value 404s.

## Notes

- **No version stamping (no `+py314.fork`).** The wheel's
  internal version stays `5.0.0.93` (matches PyPI). What
  differentiates it from upstream is the fork release URL and the
  cp314t ABI tag. Tag the release as `v5.0.0.93+py314` to mirror the
  cupy fork's convention.
- **Windows + Linux.** The Linux leg builds on ubuntu-24.04 (glibc 2.39)
  and runs `auditwheel repair --plat manylinux_2_39_x86_64`, which bundles
  opencv's shared libs and tags the wheel for the BFS Docker base. Both
  platforms are pinned in `OPENCV_CP314T_SHA256`; leaving either empty makes
  `_preinstall_opencv_py314` skip with a "build it" pointer, and that target
  then ends up with no opencv at all (uv rejects the PyPI abi3 wheel on
  cp314t).
- **The Windows leg must stay on `windows-2022`.** `windows-latest` now
  resolves to the `windows-2025-vs2026` image, which ships Visual Studio 2026
  only. scikit-build's generator search stops at "Visual Studio 17 2022" and
  opencv's `setup.py` hardcodes that same generator under `CI_BUILD`, so the
  build dies in CMake configure with "could not find any instance of Visual
  Studio". Upstream opencv-python builds its own Windows wheels on
  `windows-2022` for the same reason.
- **Windows needs `/DPy_GIL_DISABLED=1` on top of PR #1051.** Windows
  `pyconfig.h` does not define that macro — unlike Linux, it leaves it to the
  build system. Without it every TU that includes `Python.h` compiles against
  the GIL-enabled `PyObject` layout (which lacks the leading `ob_tid` /
  `ob_flags` / `ob_mutex` fields), so `Py_TYPE()` reads the wrong offset. That
  links cleanly and only fails at import, as
  `RuntimeError: _ARRAY_API is not PyCapsule object` →
  `ImportError: numpy._core.multiarray failed to import`. The same macro picks
  the auto-link pragma, so its absence also produces
  `LNK1104: cannot open file 'python314.lib'`. **Do not "fix" that by copying
  `python314t.lib` to `python314.lib`** — the link then succeeds and ships a
  mixed-ABI wheel. To check a built wheel, dump its import table: a correct one
  pulls `_Py_DecRefShared` / `_Py_MergeZeroLocalRefcount`, a broken one pulls
  `_Py_Dealloc`. Because this is independent of the Limited API, the Windows
  half of this fork stays necessary even after upstream merges #1051.
- **`Python3_LIBRARY` is resolved before the build venv exists.** `uv python
  find` run from the build directory returns the venv's interpreter, not the
  toolchain install, and a venv has no `libs/` — which produced an
  unlinkable `.venv\Scripts\libs\python314t.lib` and an `LNK1181` failure at
  the final link, ~9 minutes into the compile. The pre-venv workaround step
  exports `PY314T_HOME` for the build step to use.
- **Smoke test runs `import cv2`** — same import that fails on the
  retagged abi3 wheel. If it succeeds in CI, the wheel works.
- **When upstream PR #1051 merges**, this fork becomes redundant —
  you can just `pip install opencv-python-headless` directly on cp314t.
  Tear down the fork release + remove the BFS pre-install method.
