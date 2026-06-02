# cupy fork — Python 3.14 wheel build (staging)

This directory stages the files that need to land in a new
`derekthirstrup/cupy` GitHub repository to produce cp314t wheels for
`cupy-cuda13x` (and its build dep `fastrlock`). It is **not used by BFS2
at runtime**; it exists only as a copy-paste source for the fork repo.

Upstream tracking: <https://github.com/cupy/cupy/issues/8998>
(no cp314t wheel on PyPI for `cupy-cuda13x==14.0.1`).

## What lives here

```
install/cupy_fork/
├── README.md                              ← this file
└── _github/
    └── workflows/
        └── py-build-314.yml               ← copy into the fork as .github/workflows/py-build-314.yml
```

The leading `_github/` is a placeholder so this directory does **not**
accidentally trigger a workflow inside the BFS repo itself. The path under
the fork is `.github/workflows/py-build-314.yml`.

## One-time fork setup

1. On GitHub, create a new **empty** repository at
   `derekthirstrup/cupy` — do **not** fork upstream `cupy/cupy` directly.
   The thin-fork pattern (see `pylibczirw` precedent) keeps the repo tiny;
   the workflow clones upstream cupy at build time.
2. Locally:
   ```bash
   git init derekthirstrup-cupy && cd derekthirstrup-cupy
   git remote add origin git@github.com:derekthirstrup/cupy.git
   mkdir -p .github/workflows
   cp /path/to/BFS/install/cupy_fork/_github/workflows/py-build-314.yml \
      .github/workflows/py-build-314.yml
   # Optionally copy this README as the fork's top-level README, edited down.
   git add . && git commit -m "ci: add Python 3.14 wheel build workflow"
   git push -u origin main
   ```

## Building the wheels

1. Open the fork's Actions tab → **Build Python 3.14 Wheels** →
   **Run workflow** → leave `version` at `14.0.1` (or set to the upstream
   cupy tag you want to mirror).
2. Wait ~30–50 min for both jobs to complete:
   - Linux × cp314t (manylinux_2_39_x86_64)
   - Windows × cp314t (win_amd64)

   cp314 (regular GIL) wheels are already on PyPI — only cp314t needs a
   fork build. Unlike PyTorch, cupy ships a single `cupy-cuda13x` binary
   that's forward-compatible across all CUDA 13.x drivers, so one wheel
   per (OS, ABI) covers everyone.
3. The `publish-release` job uploads both wheels to a single GitHub
   release tagged `v14.0.1+py314` (created or updated in place).

## Wiring the new SHAs back into BFS2

1. Download each released `.whl` locally:
   ```bash
   gh release download v14.0.1+py314 --repo derekthirstrup/cupy
   ```
2. Compute hashes:
   ```bash
   sha256sum cupy_cuda13x-*.whl
   ```
3. Edit `install/bfs2_installer.py` and fill in both cp314t SHA256 maps
   for artifacts produced by this workflow:
   - `CUPY_CP314T_SHA256` (wheels: `cupy_cuda13x-*-cp314-cp314t-*.whl`)
   - `FASTRLOCK_CP314T_SHA256` (wheels: `fastrlock-*-cp314-cp314t-*.whl`)

   Each map takes `win_amd64` and `manylinux_2_39_x86_64` keys.
4. Run `/verify` and `/verify-app` on a 3.14t install per
   `CLAUDE.md`'s verification workflow.

## Why this pattern

Two fork patterns exist in the BFS2 lineage:

- `aicspylibczi` — full source mirror in the fork, workflow operates
  on in-tree code, triggered by tag push.
- `pylibczirw` — **thin fork**; workflow clones upstream at build time
  and sed-patches the version. Triggered manually via
  `workflow_dispatch` with a version input.

CuPy is too large to mirror (multi-GB source tree, submodules, vendored
CUDA helpers). The thin-fork pattern keeps `derekthirstrup/cupy` tiny
and lets a single workflow rebuild against any future upstream cupy
tag by passing a different `version` input.

## Notes on the build

- **CUDA Toolkit**: `Jimver/cuda-toolkit@v0.2.30` installs CUDA 13.0.0
  via the local installer (`method: "local"`). The network method was
  flaky on both runners. The `sub-packages` list trims the ~3 GB full
  install to the ~1 GB nvcc + math-libs slice that cupy actually needs.
- **Cython 3.1+** is required for cp314t — older 3.0.x emits code that
  fails to compile under `Py_GIL_DISABLED`. Pinned in the workflow's
  build-deps step.
- **CUDA shared libs are NOT bundled** in the manylinux repair step.
  They come from the user's NVIDIA driver/toolkit at runtime, matching
  upstream `cupy-cuda13x` wheel behavior on PyPI.
- **Smoke test is import-only.** GH runners have no GPU, so kernel
  execution can't be tested in CI. Real verification happens on a BFS2
  install on a GPU machine (`cupy.cuda.runtime.runtimeGetVersion()`).

## When to delete this directory

Once CuPy upstream publishes cp314t wheels for `cupy-cuda13x` to PyPI,
this whole directory (and the corresponding pre-install logic in
`install/bfs2_installer.py`) can be deleted. Track via
<https://github.com/cupy/cupy/issues/8998>.
