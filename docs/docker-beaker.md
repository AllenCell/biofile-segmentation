# Docker & Beaker Guide

Run BFS2 batch processing on local multi-GPU workstations and AI2 Beaker H100 clusters using the same Docker image. The containerized pipeline runs the exact same `bfs batch` command used locally — no code changes needed.

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Docker Image](#docker-image)
  - [Pull Pre-Built Image](#pull-pre-built-image)
  - [Build Locally](#build-locally)
  - [Image Architecture](#image-architecture)
  - [TensorRT in the image](#tensorrt-in-the-image)
- [Running Locally with Docker](#running-locally-with-docker)
  - [Quick Start](#quick-start)
  - [Docker Compose](#docker-compose)
  - [S3 / Cloud Data](#s3--cloud-data)
  - [GPU Selection](#gpu-selection)
- [Running on Beaker](#running-on-beaker)
  - [Beaker Setup](#beaker-setup)
  - [Single-Node Job](#single-node-job)
  - [Multi-Node Jobs (Dataset Sharding)](#multi-node-jobs-dataset-sharding)
  - [Preemptible Jobs (Low Priority)](#preemptible-jobs-low-priority)
  - [Data Sources](#data-sources)
  - [Keeping TensorRT engines between Beaker jobs](#keeping-tensorrt-engines-between-beaker-jobs)
  - [Monitoring Jobs](#monitoring-jobs)
- [Checkpoint & Resume System](#checkpoint--resume-system)
  - [How It Works](#how-it-works)
  - [Resume After Crash or Preemption](#resume-after-crash-or-preemption)
  - [Checkpoint Files](#checkpoint-files)
  - [Clearing Checkpoints](#clearing-checkpoints)
- [Using Gantry (Quick Iteration)](#using-gantry-quick-iteration)
- [CI/CD: Automated Docker Builds](#cicd-automated-docker-builds)
- [Configuration Reference](#configuration-reference)
- [Troubleshooting](#troubleshooting)

---

## Overview

BFS2 provides a GPU-accelerated Docker image that packages the entire analysis pipeline:

```
┌──────────────────────────────────────────────────────┐
│  bfs2-gpu Docker Image                               │
│                                                      │
│  ┌────────────┐  ┌────────────┐                      │
│  │ .venv      │  │ .venv-cp3  │  Dual Python envs    │
│  │ Cellpose 4 │  │ Cellpose 3 │  (CP4 + CP3 denoise) │
│  │ CuPy       │  │            │                      │
│  │ PyTorch    │  └────────────┘                      │
│  └────────────┘                                      │
│                                                      │
│  bfs batch params.csv dataset.csv                    │
│  ├── preprocess (denoise, z-attenuation, crop)       │
│  ├── segment   (Cellpose 4, merge detection)         │
│  ├── features  (50+ measurements, GPU-accelerated)   │
│  ├── classify  (random forest, SVM, etc.)            │
│  └── track     (IoU, centroid, hybrid methods)       │
│                                                      │
│  GPU: NVIDIA CUDA 13.x  │  S3/fsspec: built-in      │
└──────────────────────────────────────────────────────┘
```

The same image runs:
- **Locally** with `docker run --gpus all`
- **On Beaker** via `bfs beaker spec` + `beaker experiment create`
- **Via Gantry** for quick development iteration

---

## Prerequisites

### For Local Docker

1. **Docker** (v20.10+): https://docs.docker.com/get-docker/
2. **NVIDIA Container Toolkit** (for GPU access):
   ```bash
   # Ubuntu/Debian
   distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
   curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
   curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
     sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
     sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```
3. **NVIDIA GPU drivers** — see [Driver Compatibility](#driver-compatibility) below for exact version requirements.

Verify GPU access:
```bash
docker run --rm --gpus all nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi
```

#### Driver Compatibility

The BFS2 Docker image is built on `nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04` and runs on `nvidia/cuda:13.2.1-base-ubuntu24.04`. Per the official [NVIDIA CUDA Toolkit Release Notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/), the native driver requirement table is:

| CUDA Toolkit    | Linux x86_64 driver | Windows x86_64 driver |
|-----------------|---------------------|-----------------------|
| CUDA 13.2 GA    | ≥ 595.45.04         | N/A                   |
| CUDA 13.1 U1    | ≥ 590.48.01         | N/A                   |
| CUDA 13.1 GA    | ≥ 590.44.01         | N/A                   |
| CUDA 13.0 U2    | ≥ 580.95.05         | N/A                   |
| CUDA 13.0 U1    | ≥ 580.82.07         | N/A                   |
| CUDA 13.0 GA    | ≥ 580.65.06         | N/A                   |

NVIDIA lists **N/A for Windows** on all CUDA 13.x releases because Windows users run cross-cut driver branches (e.g. R595) that aren't tied to specific toolkit GA releases. For Windows / WSL2, NVIDIA's R595 branch driver (e.g. **595.97 "optimized for Blackwell"**, released 2026-03-24) is the recommended path.

##### Minor Version Compatibility (MVC)

CUDA 13.x supports **Minor Version Compatibility**: any driver `>= 580` can run any CUDA 13.x toolkit, including 13.2, without upgrading the driver. This is guaranteed by NVIDIA's compatibility contract:

| CTK Version | MVC Driver Range (min → max) |
|-------------|------------------------------|
| **13.x**    | **>= 580** → no maximum      |

##### What this means for BFS2

| Host driver                   | Supported? | How |
|-------------------------------|-----------|-----|
| **Linux ≥ 595.45.04**         | ✅ Native | CUDA 13.2 native support |
| **Linux 580–594**             | ✅ MVC    | Forward compat via MVC |
| **Windows WSL2 / R595 (595.97)** | ✅ Native | R595 branch Blackwell-optimized |
| **Windows WSL2 / 580+**       | ✅ MVC    | Forward compat via MVC |
| **Linux < 580 / Windows < 580** | ❌ | Upgrade driver required |

The BFS2 Dockerfile sets `ENV NVIDIA_REQUIRE_CUDA="cuda>=13.2"` to override the base image's strict driver allowlist (which only lists 535/570/580/590 tested branches and would reject 595+ on strict evaluation). The override relies on NVIDIA's MVC guarantee so any driver ≥ 580 is accepted.

Check your host driver:
```bash
# Linux
nvidia-smi --query-gpu=driver_version --format=csv,noheader

# Windows (PowerShell, from host — not inside WSL)
nvidia-smi.exe --query-gpu=driver_version --format=csv,noheader
```

### For Beaker

1. **Python client** (`beaker-py`): bundled with BFS2 — powers all the
   `bfs beaker` commands (`hello`, `submit`, `status`) directly from Python,
   no extra install.
2. **Go `beaker` CLI** (optional): not required by any `bfs beaker` command
   anymore. Only install it if you prefer to run `beaker experiment create`
   yourself on a generated YAML spec. It is a **separate** binary —
   `pip install beaker-py` does *not* provide it (see the
   [Beaker CLI install docs](https://beaker-docs.allen.ai/start/install.html)).
3. **Beaker token**: set `BEAKER_TOKEN` or run `beaker configure`. Both the
   Python client and the Go CLI read the same `~/.beaker/config.yml`.
4. **Workspace access**: contact your AI2 team for workspace permissions.

#### Verify connectivity first

Before launching a real pipeline, run the zero-cost hello-world smoke test. It
submits a tiny public `hello-world` experiment via the Python client and streams
its logs, confirming your token, workspace, and cluster access all work:

```bash
bfs beaker hello --cluster ai1/octo-hub-aws-l40s --budget ai1/my-budget
```

Pick a cluster with free slots (run `beaker cluster list ai1`); the command
waits up to `--job-wait-timeout` seconds (default 300) for a job to attach and
fails fast instead of hanging if the cluster is full. See the README's
"Available clusters (`ai1/`)" table for the cluster names.

---

## Docker Image

### Pull Pre-Built Image

Every BFS2 release automatically builds and pushes a Docker image to GitHub Container Registry:

```bash
# Latest release
docker pull ghcr.io/allencell/bfs2-gpu:latest

# Specific version
docker pull ghcr.io/allencell/bfs2-gpu:2.36.0

# Specific commit
docker pull ghcr.io/allencell/bfs2-gpu:abc1234
```

### Build Locally

```bash
# Clone the repo
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS

# Build the slim bfs2-gpu image with the helper script
./scripts/docker_build.sh

# Or build directly
docker build -t bfs2-gpu .

# Build and push to GHCR
./scripts/docker_build.sh --push
```

**Engine-agnostic.** The model-bundle helper
[`scripts/build_models_image.sh`](https://github.com/AllenCell/biofile-segmentation/blob/main/scripts/build_models_image.sh)
auto-detects `docker`, then `podman`, then `buildah`, so you can build the
`FROM scratch` model and full images on a workstation that only has the
**daemonless** podman/buildah stack (no Docker Desktop / `dockerd`
required). The slim-image helper `docker_build.sh` still calls `docker`
directly; substitute `podman build` if that is all you have.

To build a **fully self-contained image with the models baked in**
(`bfs2-gpu-full`) on your own machine — and skip the ~1-hour GitHub
Actions build — see
[Build the full image locally](#c--build-locally-and-push-skip-ci-for-full-images).

### Image Architecture

The image uses a multi-stage build for minimal size:

| Stage | Base Image | Purpose | Size |
|-------|-----------|---------|------|
| Builder | `nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04` | Compile native extensions | ~8 GB |
| Runtime | `nvidia/cuda:13.2.1-base-ubuntu24.04` | Run BFS2 pipeline | ~0.5 GB base |

The runtime stage uses the plain CUDA base. PyTorch, CuPy and TensorRT load every CUDA library
they need (cuBLAS, cuFFT, NVRTC, cuDNN, ...) from the `nvidia-*` wheels inside the venvs, so the
`cudnn-runtime` base's system copies (2.3 GB) were never loaded.

**Dual Python environments:**
- `.venv` — Main: Cellpose 4, CuPy, PyTorch, all pipeline stages
- `.venv-cp3` — Denoising: Cellpose 3 (called as subprocess for denoise models)

Both venvs use the image's `PYTHON_VERSION` (3.13 by default). `.venv` pins PyTorch 2.14.1+cu132
through the `gpu` extra; `.venv-cp3` installs `cellpose>=3.0,<4.0` from the cu132 index without
pinning torch, so it gets whichever torch version Cellpose 3 resolves to.
Both venvs include TensorRT; see [TensorRT in the image](#tensorrt-in-the-image).
Files that are byte-identical in both venvs (the shared torch, CUDA and TensorRT libraries,
about 10 GB) are stored once as hardlinks.

**Pre-created mount points:**
| Path | Purpose |
|------|---------|
| `/data` | Input data (read-only) |
| `/config` | Processing parameters + dataset CSV |
| `/results` | Output directory (Beaker convention) |
| `/input` | Alternative input mount |
| `/app/models` | Cellpose / label-free / classification models bundle |
| `/var/cache/bfs2/trt` | TensorRT engine cache (`BFS2_TRT_CACHE_DIR`); mount a volume here |
| `/app/cellpose_cache` | Baked Cellpose built-in models (`CELLPOSE_LOCAL_MODELS_PATH`) |

### TensorRT in the image

Both environments include the TensorRT stack, so `seg_use_tensorrt` and
`denoise_use_tensorrt` can run on TensorRT inside the container, and the label-free
TensorRT backend has the packages it needs. Segmentation and denoise still fall back to
PyTorch if their engine cannot be built or saved (see the engine cache below):

- `.venv` installs `bfs2[headless,label-free,tensorrt]`: `onnx`, `tensorrt` 11.1 and
  `torch-tensorrt` 2.14.
- `.venv-cp3` installs `onnx` and `tensorrt` only. The denoise path builds its engine
  from ONNX and never uses `torch-tensorrt`. `onnx` is held below 1.19 there because
  Cellpose 3 caps NumPy below 2.1, and newer `onnx` needs an `ml_dtypes` that requires
  NumPy 2.1 on Python 3.13.

The build fails if `tensorrt` or `onnx` cannot be imported in either venv, or if
`torch_tensorrt` is missing from `.venv`. (`import torch_tensorrt` queries the GPU, so the
build only checks that the package is installed.)

**Engine cache.** TensorRT engines are built on the first run on a given GPU model and
saved in `BFS2_TRT_CACHE_DIR`, which the image sets to `/var/cache/bfs2/trt`. Every engine
kind uses it:

| Engine | Folder under `/var/cache/bfs2/trt` |
|--------|-------------------------------------|
| Built-in Cellpose segmentation model (`cpsam`, ...) | `segmentation/` |
| Custom segmentation weights | `segmentation/<weights name>-<hash>/` |
| CP3 denoise | `denoise/` (unless `denoise_trt_cache_dir` is set, which wins) |
| Label-free checkpoint | `labelfree/<checkpoint name>-<hash>/` |

Each of these holds one `trt_engines_<GPU name>_sm<compute capability>/` subfolder per GPU
model, and the plan file names carry the model, input channels, tile size, batch size and
precision. One cache can therefore be shared by containers on different GPUs: an H100 and an
L40S never load each other's engines. The `<hash>` is the start of the weights file's SHA-256,
so retrained or replaced weights get new engines and identical copies share them. Each file is
read once per process to compute it: 0.5-1 s for a 1.2 GB file, depending on whether it is
already in the page cache.

**Without a mount, every new container rebuilds every engine.** The cache folder is inside the
container, so `--rm` (and every Beaker job, which always starts a fresh container) throws the
engines away. Measured on an RTX PRO 5000 Blackwell, building took 23.6 s for the `cpsam`
segmentation engine and about 28 s for the `denoise_cyto3` engine; loading them from the volume
in the next container took 0.8 s and under 0.1 s. On a small test stack the whole
`preprocess,segment` run went from 83 s to 34 s. Each engine is built once per GPU model and
model, so a project using several models or GPU types pays this for each. Keep them with a
named volume:

```bash
docker run --rm --gpus all \
    -v bfs2-trt-cache:/var/cache/bfs2/trt \
    -v ./models:/app/models:ro \
    -v ./config:/config:ro -v ./output:/output \
    ghcr.io/allencell/bfs2-gpu:latest \
    batch /config/params.csv /config/dataset.csv --stages preprocess,segment --output-dir /output
```

A bind mount (`-v /path/on/host/trt_cache:/var/cache/bfs2/trt`) works too, and
`docker-compose.yml` already declares the `bfs2-trt-cache` volume. To put the cache somewhere
else, mount there and set `-e BFS2_TRT_CACHE_DIR=<path>`. For Beaker, see
[Keeping TensorRT engines between Beaker jobs](#keeping-tensorrt-engines-between-beaker-jobs).

Outside the container `BFS2_TRT_CACHE_DIR` is unset by default, and engines stay where they
always were: built-in models under `<project>/.trt_cache`, custom and label-free weights next
to the weights file, denoise in the Cellpose model folder.

An engine whose cache folder cannot be written is not saved. Segmentation and CP3 denoise then
run on PyTorch; label-free may instead keep an unsaved engine in memory and rebuild it on every
run. A plan the installed TensorRT cannot load (for example one built by a different TensorRT
version) is deleted and rebuilt, so a cache shared by two image versions with different
TensorRT releases rebuilds engines each time the version changes.

**Image size.** TensorRT's libraries (`tensorrt_libs`, 4.3 GB) are needed in both venvs, but
the copies are stored once. Measured with the same models bundle as the 2.36.0 release:

| Image | Size |
|-------|------|
| 2.36.0 release (no TensorRT) | 22.9 GB |
| TensorRT added to both venvs | 32.0 GB |
| + identical venv files hardlinked, venvs copied in one `COPY` (23.0 -> 12.6 GB) | ~21.7 GB |
| + duplicate weights in the models bundle hardlinked (5.8 -> 3.2 GB) | ~19.1 GB |
| + `cuda:13.2.1-base` instead of `cudnn-runtime` as the runtime base (-2.3 GB) | 16.8 GB |
| + Cellpose `cpsam`, `cpsam_v2` and `denoise_cyto3` baked in (+2.5 GB) | 19.3 GB |
| + `cpdino`, `cpdino-vitb` and `dinov3`, with the 2.37.2 models bundle and classifiers | **22.7 GB** |

The 21.7 and 19.1 GB rows are computed from layer sizes; 16.8 GB is a measured test image
with the first three changes, 19.3 GB was the 2.36-era built image, and 22.7 GB is the current
2.37.2 image. The last row also carries a newer models bundle, so its growth is not all Cellpose
weights.

### Models: bake into image vs. mount at runtime

The models bundle (typically >2 GB: Cellpose variants, label-free
checkpoints, classification `.pkl` files) is baked into the published
`bfs2-gpu` image at `/app/models`, every time: `docker.yml` passes its synced
bundle as `MODELS_SRC`, and a build with no bundle fails (see below).
That makes the image self-contained, and it is the one image to use locally and on Beaker.

**Bake into the image (every build).** Point the build script at
your models root, the folder holding `segmentation_models/`, `labelfree/` and
`classifiers/`:

```bash
scripts/docker_build.sh --models-dir /mnt/c/dev/models
```

It copies the tree into `.models-bake` inside the build context (gitignored;
`COPY` cannot reach a folder outside the context, which is also why `docker.yml`
stages its bundle the same way) and passes `--build-arg MODELS_SRC=.models-bake`.
The builder stage `COPY`s `MODELS_SRC` into `/app/models` and then fails if
`segmentation_models/` or `labelfree/` holds no files, so an unset `MODELS_SRC`
(the empty `install/.empty-models/` sentinel) is an error, not a silently empty
image. `docker_build.sh` always bakes a bundle; to build without one on purpose, call
the builder directly:

```bash
docker build --build-arg ALLOW_EMPTY_MODELS=1 -t bfs2-gpu:no-models .
```

**Mount a different bundle at runtime (optional).** A mount at `/app/models` hides the
baked bundle, which is useful for trying new weights without a rebuild. The default
`.dockerignore` excludes `models/` from the build context, and `docker-compose.yml`
mounts `./models` read-only at `/app/models` (override the source with
`BFS_MODELS_DIR=./my-models`). On Beaker, `--models-source <dataset-id>` on
`bfs beaker spec` adds the mount and exports `BFS2_MODELS_DIR`.

### Cellpose built-in models (cpsam, cpsam_v2, cpdino, cpdino-vitb)

Cellpose's four built-in models (`cpsam`, `cpsam_v2`, `cpdino`, `cpdino-vitb`)
download from HuggingFace on first use into `CELLPOSE_LOCAL_MODELS_PATH`
(default `~/.cellpose/models`). These are distinct from the custom/trained
bundle under `/app/models/segmentation_models` and are selectable in the
Segment page model dropdowns.

The Dockerfile bakes all four Cellpose 4 built-ins and the CP3 `denoise_cyto3` model
into `/app/cellpose_cache` (controlled by the `CACHE_CELLPOSE_MODELS` build arg, default `1`)
and sets `ENV CELLPOSE_LOCAL_MODELS_PATH=/app/cellpose_cache`, so segmentation and the default
denoise model run with no network access. This adds about 3.9 GB to the image (`cpsam`,
`cpsam_v2` and `cpdino` at 1.2 GB each, `cpdino-vitb` at 328 MB, `denoise_cyto3` at 26 MB). The
folder is deliberately outside `/app/models`, so the read-only models mount used by
`docker-compose.yml` and the examples on this page does not hide it. `cpdino` and `cpdino-vitb`
load through Meta's `dinov3` package, which the image installs from the same pinned archive as
`install.sh`, `install.ps1` and the bundled installer; earlier images left it out, so
those two models failed in a container while the same project ran on a desktop install.
Pass `--build-arg CACHE_CELLPOSE_MODELS=0` for a smaller image
that downloads the models at runtime.

Images up to 2.36.0 set `CELLPOSE_LOCAL_MODELS_PATH=/app/models/cellpose_cache` but left that
folder empty (the bake script cached the wrong models into the wrong folder), so built-in
models downloaded from HuggingFace on every new container.

To pre-populate a cache outside Docker (e.g. for an installer or an offline
mount), run:

```bash
python scripts/cache_cellpose_models.py --cache-dir /path/to/cellpose_cache
```

### Running the image with its baked models

`bfs2-gpu` needs **no models mount**: one `pull` gives you code and weights. The image
sets `ENV BFS2_MODELS_DIR=/app/models`, and the discovery helpers resolve the default
config paths (`models/segmentation_models`, `models/labelfree`, `models/classification`,
which also matches a `classifiers/` folder) against that root, so the baked models are
found with no extra configuration. It replaces the separate `bfs2-gpu-full` image,
which only existed to add the bundle.

```bash
# Run a batch job with the baked models (no -v ...:/app/models)
docker run --rm --gpus all \
    -v ./data:/data:ro \
    -v ./project:/output \
    -v ./processing_parameters.csv:/config/params.csv:ro \
    -v ./dataset.csv:/config/dataset.csv:ro \
    ghcr.io/allencell/bfs2-gpu:latest \
    batch /config/params.csv /config/dataset.csv \
        --stages preprocess,segment --output-dir /output

# Confirm the baked bundle resolves
docker run --rm --entrypoint /app/.venv/bin/python \
    ghcr.io/allencell/bfs2-gpu:latest -c "\
from bfs2.ui.streamlit_app.model_discovery import discover_cellpose_variants, list_classification_models
print('cellpose variants:', discover_cellpose_variants('models/segmentation_models'))
print('classifiers:', len(list_classification_models('models/classification')) - 1)"
```

On **Beaker**, upload this image (see [Private images on Beaker](#private-images-on-beaker))
and omit `--models-source`; there is nothing to mount because the weights are in the image.

> **Canonical folder name.** The Cellpose tree must live under
> `segmentation_models/` (renamed from the legacy `cellpose/`). The
> Streamlit UI tolerates the old name via a back-compat alias (with a
> warning), but **headless / Beaker** runs resolve the stored model path
> verbatim, so a baked bundle must use `segmentation_models/`.

### Expected models folder layout

Both paths (bake and mount) expect the bundle to follow the label-free
convention so the runtime discovery helpers pick it up automatically:

```text
models/
├── segmentation_models/
│   ├── {variant}/                      ← e.g. Nikon_40x_WI, ZSD_20x_air
│   │   ├── nuclei/<model_folder>/...
│   │   └── cell/<model_folder>/...
│   ├── nuclei/<model_folder>/...       ← flat fallback (single training run)
│   └── cell/<model_folder>/...
├── labelfree/
│   └── {variant}/
│       ├── nuclei/{config.yaml,model.ckpt}
│       └── cell/{config.yaml,model.ckpt}
└── classification/                     ← or classifiers/
    ├── <name>.pkl
    ├── <name>/classifier.pkl
    └── <project>/random_forest_classifier_<timestamp>.pkl
```

The classifier folder may be named `classification/` (the
`classification_model_dir` default) or `classifiers/`; when both exist,
`classification/` is used. A project folder holding several saved classifiers
lists each one as `<project>/<file stem>` in the Classification page's
model selector.

### Testing the models mount / bake end-to-end

After building or mounting, run a quick sanity check to prove the container
sees the bundle and that BFS2 discovery picks it up:

```bash
# 1. List what landed at /app/models (mount or bake — same command)
docker run --rm -v ./models:/app/models:ro --entrypoint sh \
    ghcr.io/allencell/bfs2-gpu:latest -c 'ls -R /app/models | head -40'

# 2. Verify the runtime resolves discovery against the mount point.
#    BFS2_MODELS_DIR is pre-set by the Dockerfile; override it if you
#    mounted somewhere other than /app/models.
docker run --rm -v ./models:/app/models:ro --entrypoint /app/.venv/bin/python \
    ghcr.io/allencell/bfs2-gpu:latest -c "\
from bfs2.ui.streamlit_app.model_discovery import discover_cellpose_variants, list_classification_models
print('cellpose variants:', discover_cellpose_variants('models/segmentation_models'))
print('classifiers:', [l for l, _ in list_classification_models('models/classification')])"

# 3. Real batch run, models mounted
docker run --rm --gpus all \
    -v ./data:/data:ro \
    -v ./project:/output \
    -v ./processing_parameters.csv:/config/params.csv:ro \
    -v ./dataset.csv:/config/dataset.csv:ro \
    -v ./models:/app/models:ro \
    ghcr.io/allencell/bfs2-gpu:latest \
    batch /config/params.csv /config/dataset.csv \
        --stages preprocess,segment --output-dir /output
```

Or with `docker-compose` (auto-mounts `./models` at `/app/models:ro`):

```bash
# Default: mount ./models read-only at /app/models
docker compose run --rm bfs-batch

# Point at a different models folder without editing the compose file
BFS_MODELS_DIR=/mnt/nfs/bfs2_models docker compose run --rm bfs-batch

# Use a self-contained image with baked-in models (remove the volume mount via override)
BFS_IMAGE=bfs2-gpu-full:latest docker compose -f docker-compose.yml \
    -f docker-compose.no-models-mount.yml run --rm bfs-batch
```

Note: `BFS_MODELS_DIR=` (empty) does **not** disable the volume mount — `${BFS_MODELS_DIR:-./models}` treats
empty and unset identically, both resolving to `./models`. To rely on baked-in models, remove the mount
via a `docker-compose.override.yml` that sets `volumes: []` for the `bfs-batch` service.

### Baking models into an image (example)

```bash
# One-off build with your training bundle included
docker build \
    --build-arg MODELS_SRC=./models \
    -t bfs2-gpu-full:$(date +%Y%m%d) \
    .

# Smoke-test the baked image (no mount needed)
docker run --rm --entrypoint /app/.venv/bin/python \
    bfs2-gpu-full:$(date +%Y%m%d) -c "\
import os, pathlib
root = pathlib.Path('/app/models')
print('models root:', root, 'contents:', sorted(p.name for p in root.iterdir()))"

# Push to your registry for reuse
docker tag bfs2-gpu-full:$(date +%Y%m%d) ghcr.io/<you>/bfs2-gpu-full:$(date +%Y%m%d)
docker push ghcr.io/<you>/bfs2-gpu-full:$(date +%Y%m%d)
```

### Baking models when CI builds the image (GitHub Actions)

`MODELS_SRC=./models` only works if the path exists in the Docker build
context. GitHub Actions runners don't have your local `models/` — they
only see what `actions/checkout` produced plus the default
`.dockerignore` (which excludes `models/` for slim builds). You have to
put the bundle on the runner before `docker build` runs. Three options,
in order of what we recommend:

#### A — Separate models image on GHCR (recommended)

Publish the bundle **once per retrain** as its own image, then `COPY
--from=...` it in a multi-stage build. The slim `bfs2-gpu:latest` image
keeps rebuilding on every commit; the `bfs2-models:vN` image only
rebuilds when you actually retrain. Same registry and auth as the main
image — no extra secrets.

This repo already ships everything wired:

- [`Dockerfile.models`](https://github.com/AllenCell/biofile-segmentation/blob/main/Dockerfile.models) — minimal `FROM scratch`
  image that copies `models/` to `/models`.
- [`Dockerfile.models.dockerignore`](https://github.com/AllenCell/biofile-segmentation/blob/main/Dockerfile.models.dockerignore)
  — empty companion so BuildKit does NOT apply the repo-wide
  `.dockerignore` (which excludes `models/` for slim builds).
- [`Dockerfile.full`](https://github.com/AllenCell/biofile-segmentation/blob/main/Dockerfile.full) — composes
  `bfs2-gpu:<bfs2_tag>` + `bfs2-models:<models_tag>` via
  `COPY --from=models /models /app/models`.
- [`.github/workflows/docker-full.yml`](https://github.com/AllenCell/biofile-segmentation/blob/main/.github/workflows/docker-full.yml)
  — `workflow_dispatch` job that builds and pushes
  `ghcr.io/<owner>/bfs2-gpu-full:<tag>` on demand.

**Step 1 (one-time, from your dev machine where `models/` lives).**
Publish the models image with the helper — it fails fast on a missing
Cellpose tree, canonicalizes a legacy `cellpose/` folder to
`segmentation_models/`, and auto-detects docker / podman / buildah:

```bash
# Defaults: source C:\dev\models (Windows path auto-converted under WSL),
# tag v1, owner derekthirstrup. Override with --tag / --owner / a path arg.
./scripts/build_models_image.sh --tag v1 --push      # after: <engine> login ghcr.io

# Or point at any models tree:
./scripts/build_models_image.sh /path/to/models --tag v2 --push
```

Equivalent raw command if you prefer not to use the helper (note the
build context is the models dir itself, since it may live outside the
repo):

```bash
docker build -f Dockerfile.models --build-arg MODELS_SRC=. \
    -t ghcr.io/<owner>/bfs2-models:v1 /path/to/models
docker push ghcr.io/<owner>/bfs2-models:v1
# podman/buildah work too: `podman build …` / `buildah bud …`
```

Repeat with a bumped tag (`v2`, `v3`, …) whenever you retrain. Old tags
stay available for reproducibility.

**Step 2 (every retrain, via the Actions UI).** Run the "Docker Full
Image (bfs2-gpu + baked models)" workflow, pass:

| Input        | Example     | Purpose |
|--------------|-------------|---------|
| `models_tag` | `v1`        | Tag of `ghcr.io/<owner>/bfs2-models` to bake in |
| `bfs2_tag`   | `latest`    | Tag of `ghcr.io/<owner>/bfs2-gpu` to base on |
| `image_tag`  | *(blank)*   | Resulting `bfs2-gpu-full` tag (blank = use `models_tag`) |
| `tag_latest` | `false`     | Also tag the result as `:latest` |

The workflow pulls the two source images from GHCR, runs the
`Dockerfile.full` compose (effectively a manifest merge — no heavy
build), and pushes
`ghcr.io/<owner>/bfs2-gpu-full:<image_tag>` (plus `:latest` if
requested). Each commit still rebuilds the cheap slim image via
`docker.yml`; the fat image rebuilds only when you trigger it.

#### B — Download from cloud storage before `docker build`

Good if you already have a canonical bucket (S3 / GCS / Weka) that
other tooling reads from. Pay the >2 GB download on every full-image
build.

```yaml
# Additional step in .github/workflows/docker.yml, before "Build and push"
      - name: Fetch models bundle from S3
        if: inputs.bake_models == 'true'
        env:
          AWS_ACCESS_KEY_ID:     ${{ secrets.MODELS_AWS_KEY }}
          AWS_SECRET_ACCESS_KEY: ${{ secrets.MODELS_AWS_SECRET }}
        run: |
          # Allow models/ into the build context for this run only.
          sed -i '/^models\/$/d' .dockerignore
          aws s3 sync s3://<your-bucket>/bfs2-models/ ./models/ --no-progress
          test -d ./models/segmentation_models || { echo "ERR: models/segmentation_models missing"; exit 1; }

      - name: Build and push (full)
        if: inputs.bake_models == 'true'
        uses: docker/build-push-action@v5
        with:
          context: .
          push: true
          build-args: |
            PYTHON_VERSION=3.13
            MODELS_SRC=./models
          tags: ghcr.io/${{ github.repository_owner }}/bfs2-gpu-full:${{ github.sha }}
```

Add a matching `workflow_dispatch` input:

```yaml
on:
  workflow_dispatch:
    inputs:
      bake_models:
        description: "Bake models into bfs2-gpu-full image"
        type: boolean
        default: false
```

Gotcha: `.dockerignore` still excludes `models/` for normal commits, so
the `sed` line is what lets the bundle into the CI build context. If you
prefer not to mutate `.dockerignore`, download into `./.bake-models/`
instead (not matched by `models/`) and use
`MODELS_SRC=./.bake-models`.

#### C — Build locally and push, skip CI for full images

The slim `bfs2-gpu` build takes **~1 hour** (CUDA 13.2 base + two Python
venvs with torch/cupy/cellpose). Running it on a workstation once per
release keeps that hour off the metered GitHub Actions budget — you can
still fall back to the Actions path (option A) any time.

This mirrors the CI design (`Dockerfile.full` = slim base + models image),
so the local and Actions outputs are interchangeable. Works with
**docker, podman, or buildah** — substitute your engine for `docker`
below.

```bash
# 1. Build the slim base (the ~1h step). Same Dockerfile CI uses.
docker build -f Dockerfile --build-arg PYTHON_VERSION=3.13 \
    -t ghcr.io/allencell/bfs2-gpu:v1 .

# 2. Build the models image from your local bundle (canonicalizes + fails fast).
./scripts/build_models_image.sh --tag v1          # builds ghcr.io/derekthirstrup/bfs2-models:v1

# 3. Compose base + models into the self-contained full image (fast — just a COPY).
docker build -f Dockerfile.full \
    --build-arg BFS2_IMAGE=ghcr.io/allencell/bfs2-gpu:v1 \
    --build-arg MODELS_IMAGE=ghcr.io/derekthirstrup/bfs2-models:v1 \
    -t ghcr.io/allencell/bfs2-gpu-full:v3 .

# 4. Push (any/all of the three). Log in once with a PAT that has write:packages.
docker login ghcr.io -u derekthirstrup
docker push ghcr.io/allencell/bfs2-gpu-full:v3
```

**podman/buildah note.** podman won't resolve the Dockerfile's short
`nvidia/cuda:…` base-image name without an unqualified-search registry.
One-time local config:

```bash
mkdir -p ~/.config/containers
echo 'unqualified-search-registries = ["docker.io"]' >> ~/.config/containers/registries.conf
```

Then run steps 1–4 with `podman build … ` / `podman push …` (or
`buildah bud …`). All three engines are daemonless-capable, so no Docker
Desktop is required.

**One-shot alternative.** If you'd rather bake in a single build (no
separate models image), re-include `models/` in your local
`.dockerignore` and pass `MODELS_SRC` to the main Dockerfile:

```bash
docker build --build-arg MODELS_SRC=./models \
    -t ghcr.io/allencell/bfs2-gpu-full:v3 .
```

Either way, keeps CI bandwidth at zero for the full image. Loses
reproducibility unless you pin the source state (tag the repo, record
`git describe`).

#### Which to pick

| Situation | Recommended |
|-----------|-------------|
| Models evolve independently of code (typical) | **A — separate models image** |
| You already have a models bucket + tooling | B — cloud storage sync |
| Full image built once per quarter | C — build locally, push manually |
| Running on Beaker and prefer not to bake at all | Mount via `bfs beaker spec --models-source …` (no bake needed) |

### Passing models to a Beaker job

Beaker runs use the same image as local Docker but pass models via a
`DataMount` rather than a volume. Generate the spec with `--models-source`:

```bash
# From a Beaker dataset
bfs beaker spec \
    --cluster ai2/jupiter-cirrascale-2 \
    --budget ai2/bfs2 \
    --input-data 01HXYZ...raw-data \
    --models-source 01HABC...bfs2-models \
    --params-csv 01HDEF...params \
    --dataset-csv 01HGHI...dataset \
    --output beaker-spec.yaml

# Or from Weka
bfs beaker spec \
    --cluster ai2/jupiter-cirrascale-2 \
    --input-data weka://ai2/bfs2-raw \
    --models-source weka://ai2/bfs2-models \
    --params-csv weka://ai2/bfs2-config \
    --dataset-csv weka://ai2/bfs2-dataset \
    --output beaker-spec.yaml

beaker experiment create beaker-spec.yaml
```

The generator emits a `datasets:` entry mounting `--models-source` at
`--models-mount` (default `/app/models`) and exports
`BFS2_MODELS_DIR=<mount-path>` so the in-container discovery picks up the
mounted bundle without any CSV edits. If you omit `--models-source` the
spec assumes models are baked into `--docker-image` (the full-image path).

### Private images on Beaker

A Beaker experiment spec's `ImageSource` carries only one of two fields —
`image: {docker: <tag>}` (pull from a registry) or `image: {beaker: <id>}`
(a Beaker-hosted image). **There is no inline registry-credential field in
the spec.** So there are two ways to run a private image:

#### Option A — Upload into Beaker's image store (recommended, no secret)

Beaker can always access images stored in Beaker itself, so this needs **no
registry credential, pull secret, or SSO**. Use this when the image is
private and an org policy blocks both public release and `internal`
visibility (the AllenCell case). End to end:

**1. Prerequisites.** A host with **Docker** (not just podman) and the
**Beaker CLI**, authenticated:

```bash
beaker account whoami        # confirms login; otherwise run: beaker configure
```

This repo's dev box is podman-only, so steps 2–3 run on a Docker host.

**2. Get the image onto that host's Docker daemon** — either pull it (needs
ghcr read on the private package) or transfer it from the podman box:

```bash
# Option 1: pull directly (read:packages token, SSO-authorized for the org)
echo "$GHCR_TOKEN" | docker login ghcr.io -u <user> --password-stdin
docker pull ghcr.io/allencell/bfs2-gpu-full:v3

# Option 2: export from the podman box, copy over, load on the Docker host
podman save ghcr.io/allencell/bfs2-gpu-full:v3 -o bfs2-full-v3.tar
scp bfs2-full-v3.tar <docker-host>:                 # then, on the Docker host:
docker load -i bfs2-full-v3.tar                     # -> ghcr.io/allencell/bfs2-gpu-full:v3
```

**3. Upload it into Beaker** (one-time per image build). The first argument is
the local Docker image as Docker sees it; upload it into the **same
workspace** you'll run in (or one the cluster can read):

```bash
beaker image create ghcr.io/allencell/bfs2-gpu-full:v3 \
  --name bfs2-gpu-full-v3 \
  --workspace ai2/<ws>
```

The ~19 GB upload takes a while. (Run `beaker image create --help` to confirm
flag names for your CLI version.)

**4. Note the Beaker image reference.** The create output prints the image's
full name `<username>/bfs2-gpu-full-v3` and an ID; list them anytime with
`beaker image list`. Use either form in the spec.

**5. Generate the spec** with `--beaker-image` (emits `image: {beaker: …}`,
overrides `--docker-image`):

```bash
bfs beaker spec ai2/<config> ai2/<config> \
  --beaker-image <username>/bfs2-gpu-full-v3 \
  --cluster ai2/jupiter-cirrascale-2 --gpu-count 8 --gpu-type h100 \
  --input-data <dataset> --input-mount /data \
  --stages preprocess,segment,features,track \
  --output beaker-spec.yaml
```

**6. Submit and monitor:**

```bash
beaker experiment create beaker-spec.yaml --workspace ai2/<ws>
# or: bfs beaker submit beaker-spec.yaml --workspace ai2/<ws>
bfs beaker status <experiment-id>
beaker experiment logs <experiment-id> --follow
```

**Re-uploading after a rebuild.** Beaker images are immutable, so when you
build a new `bfs2-gpu-full:vN`, repeat steps 2–3 with a **bumped** `--name`
(e.g. `bfs2-gpu-full-v3`) and point `--beaker-image` at the new name rather
than overwriting.

#### Option B — Pull a private external image (needs a registry pull secret)

To keep the image on `ghcr.io/<org>/…` and have the cluster pull it
directly, the **cluster/workspace must be configured with ghcr credentials**
— the underlying Kubernetes mechanism is a `kubernetes.io/dockerconfigjson`
image pull secret (a `~/.docker/config.json` with a `read:packages` token
for the registry). On AI2's shared clusters this is a **platform/admin
action, not a per-spec field**, so:

1. **Mint a read token:** a classic PAT with **`read:packages`**, SSO-authorized
   for the org that owns the package (e.g. AllenCell). Test it:
   `echo $TOKEN | docker login ghcr.io -u <user> --password-stdin` then
   `docker pull ghcr.io/<org>/bfs2-gpu-full:v3`.
2. **Register it with Beaker:** ask the **AI2 Beaker team** how registry
   pull credentials are attached to your workspace/cluster (it's typically an
   image pull secret installed on the cluster namespace, or a workspace-level
   registry credential). This step is gated behind Beaker's SSO-only docs and
   is **not** something `bfs beaker spec` can emit — confirm the exact CLI
   with them.
3. **Reference the image normally:** once the cluster can authenticate,
   `--docker-image ghcr.io/<org>/bfs2-gpu-full:v3` works as-is.

If you can't get registry credentials onto the cluster, fall back to
**Option A** — uploading to Beaker sidesteps the pull-secret requirement
entirely and is the more reliable path for private deployments.

---

## Running Locally with Docker

### Quick Start

```bash
# Run a batch job with all GPUs
docker run --gpus all \
  -v /path/to/params.csv:/config/params.csv:ro \
  -v /path/to/dataset.csv:/config/dataset.csv:ro \
  -v /path/to/data:/data:ro \
  -v /path/to/output:/output \
  bfs2-gpu batch /config/params.csv /config/dataset.csv \
    --stages preprocess,segment,features,track \
    --output-dir /output --gpu
```

Add `-v bfs2-trt-cache:/var/cache/bfs2/trt` to keep TensorRT engines between runs (see
[TensorRT in the image](#tensorrt-in-the-image)).

**What the arguments mean:**
- `--gpus all` — Give the container access to all NVIDIA GPUs
- `-v host:container:ro` — Mount host directories (`:ro` = read-only)
- `batch` — The BFS2 batch processing command
- `--stages` — Which pipeline stages to run
- `--output-dir` — Where to write results (mapped to host via volume)

### Docker Compose

For convenience, use the included `docker-compose.yml`:

```bash
# Set paths via environment variables
export BFS_DATA_DIR=/mnt/nas/microscopy
export BFS_OUTPUT_DIR=/mnt/nas/results
export BFS_PARAMS=/mnt/nas/configs/processing_parameters.csv
export BFS_DATASET=/mnt/nas/configs/file_list.csv

# Run
docker compose run bfs-batch
```

Or configure in a `.env` file:
```ini
BFS_DATA_DIR=/mnt/nas/microscopy
BFS_OUTPUT_DIR=/mnt/nas/results
BFS_PARAMS=./processing_parameters.csv
BFS_DATASET=./file_list.csv
BFS_STAGES=preprocess,segment,features,track
BFS_IMAGE=ghcr.io/allencell/bfs2-gpu:2.36.0
```

### S3 / Cloud Data

BFS2 natively supports S3 paths via fsspec — no data download needed:

```bash
# Dataset CSV contains S3 paths like: s3://bucket/experiment/file_001.nd2
docker run --gpus all \
  -e AWS_ACCESS_KEY_ID=$AWS_ACCESS_KEY_ID \
  -e AWS_SECRET_ACCESS_KEY=$AWS_SECRET_ACCESS_KEY \
  -e AWS_DEFAULT_REGION=us-west-2 \
  -v ./config:/config:ro \
  -v ./output:/output \
  bfs2-gpu batch /config/params.csv /config/dataset.csv \
    --stages preprocess,segment --output-dir /output
```

Supported remote path formats:
- `s3://bucket/path/file.nd2` — Amazon S3
- `gs://bucket/path/file.nd2` — Google Cloud Storage
- `https://server.com/path/file.nd2` — HTTP(S)

### GPU Selection

```bash
# Use only GPUs 0 and 1
docker run --gpus '"device=0,1"' ...

# Use 2 GPUs (Docker picks which ones)
docker run --gpus 2 ...

# Via environment variable
docker run --gpus all -e CUDA_VISIBLE_DEVICES=0,2,4,6 ...
```

---

## Running on Beaker

### Beaker Setup

```bash
# Install Beaker CLI
pip install beaker-py

# Configure authentication
beaker configure  # Enter your token when prompted

# Verify
beaker account whoami
```

### Tester quick-start — full image + public EMT example (copy/paste)

> **Use the `bfs2-gpu-full` image, not the slim `bfs2-gpu`.** The *full* image bakes the
> Cellpose + label-free models in at `/app/models`, so there is **no `--models-source` /
> DataMount to add and nothing to download** — `BFS2_MODELS_DIR=/app/models` is already set and
> the config's model paths resolve as-is. The slim `bfs2-gpu` image is only for runtime-mounted
> models and is **not** what testers should use.

**Image to test:** `ghcr.io/allencell/bfs2-gpu-full:v3` (rebuilt from current `main` — same
code as the latest slim `bfs2-gpu:latest`; the AllenCell mirror copy is
`ghcr.io/allencell/bfs2-gpu-full:v3`). This runs the **validated EMT timelapse** end-to-end,
streaming the **public** AllenCell OME-Zarr straight from S3 — no data upload, no private bucket,
no models mount. The only values you fill in are the three `<...>` Beaker account fields.

**Step 1 — make the config dataset.** Create a folder with exactly two files (the spec mounts the
dataset at `/config` and the container reads `/config/params.csv` + `/config/dataset.csv`, so the
filenames must match):

```bash
mkdir bfs2-emt-config

# dataset.csv — the public EMT OME-Zarr, streamed straight from S3:
cat > bfs2-emt-config/dataset.csv <<'CSV'
path
https://allencell.s3.amazonaws.com/aics/emt/3500006256_19_raw_converted.ome.zarr
CSV

# params.csv — the validated EMT config (see the Worked Example in pipeline-tuning.md).
# Copy the repo's validated config and rename it to params.csv:
cp project/configs/processing_parameters.csv bfs2-emt-config/params.csv
```

The validated config (nuclei = ch1 mEGFP, anisotropy ≈ 10.63, crop + black-ref + denoise +
label-free on) references the **baked** model paths that exist inside the full image —
`seg_model_nuc=/app/models/segmentation_models/nuclei/cpsam_20250926_160202` and
`cp3_python=/app/.venv-cp3/bin/python` — so no edits are needed. See
[Worked example — EMT timelapse from public S3](pipeline-tuning.md#worked-example--emt-timelapse-from-public-s3).

Upload it as a Beaker dataset:

```bash
beaker dataset create --name bfs2-emt-config ./bfs2-emt-config/
```

**Step 2 — generate + submit the Beaker job** (full image; **no** `--models-source`). Replace only
`<WORKSPACE>` (e.g. `ai2/your-workspace`), `<CLUSTER>` (e.g. `ai2/jupiter-cirrascale-2`), and
`<BUDGET>` (e.g. `ai2/your-budget`):

```bash
bfs beaker spec <WORKSPACE>/bfs2-emt-config <WORKSPACE>/bfs2-emt-config \
  --docker-image ghcr.io/allencell/bfs2-gpu-full:v3 \
  --cluster <CLUSTER> \
  --budget <BUDGET> \
  --gpu-count 1 \
  --gpu-type h100 \
  --memory 64GiB \
  --stages preprocess,segment,features,postprocess \
  --description "BFS2 full-image smoke test — public EMT timelapse"

beaker experiment create beaker-spec.yaml --workspace <WORKSPACE>
```

> If your cluster can't pull from GHCR (private image), first `beaker image create` the full image
> and pass `--beaker-image <user>/bfs2-gpu-full-v3` instead of `--docker-image` — see
> [Private images on Beaker](#private-images-on-beaker).

**Expected output** under `/results`: `preprocessed/` (`Raw_Crop`,
`FixedOffsetCorrected[_Denoised]_Crop`, `LabelFree_Crop`), `segmented/` masks,
`features/*.parquet`, and `ome_zarr/` + `manifests/`. A clean run with non-empty masks and a
populated `features/` parquet means the full image + baked models are working end-to-end.

---

### Single-Node Job

**Step 1: Upload config files as Beaker datasets**

```bash
# Upload your processing parameters and dataset CSV
beaker dataset create --name my-exp-config ./config/
# This creates a dataset containing params.csv and dataset.csv
```

**Step 2: Generate experiment spec**

```bash
bfs beaker spec my-workspace/my-exp-config my-workspace/my-exp-config \
  --docker-image ghcr.io/allencell/bfs2-gpu:2.36.0 \
  --cluster ai2/jupiter-cirrascale-2 \
  --gpu-count 8 \
  --gpu-type h100 \
  --memory 64GiB \
  --stages preprocess,segment,features,track \
  --budget ai2/my-budget \
  --description "Experiment 001: 48 files, full pipeline"
```

This creates `beaker-spec.yaml`:

```yaml
version: v2
description: 'Experiment 001: 48 files, full pipeline'
budget: ai2/my-budget
tasks:
- name: bfs2-batch
  image:
    docker: ghcr.io/allencell/bfs2-gpu:2.36.0
  command: [bfs]
  arguments:
  - batch
  - /config/params.csv
  - /config/dataset.csv
  - --stages
  - preprocess,segment,features,track
  - --output-dir
  - /results
  - --gpu
  result:
    path: /results
  resources:
    gpu_count: 8
    memory: 64GiB
    shared_memory: 16GiB
    cpu_count: 32.0
  context:
    priority: normal
  constraints:
    cluster: [ai2/jupiter-cirrascale-2]
  datasets:
  - source: {beaker: my-workspace/my-exp-config}
    mount_path: /config
  env_vars:
  - {name: BFS_LOG_LEVEL, value: INFO}
```

**Step 3: Submit**

```bash
bfs beaker submit beaker-spec.yaml --workspace ai2/my-workspace

# Or directly with beaker CLI
beaker experiment create beaker-spec.yaml --workspace ai2/my-workspace
```

### Multi-Node Jobs (Dataset Sharding)

For large datasets, split processing across multiple nodes. Each node automatically processes a disjoint subset of files:

```bash
bfs beaker spec my-workspace/config my-workspace/config \
  --docker-image ghcr.io/allencell/bfs2-gpu:2.36.0 \
  --cluster ai2/jupiter-cirrascale-2 \
  --gpu-count 8 --gpu-type h100 \
  --num-nodes 4 \
  --stages preprocess,segment,features,track \
  --budget ai2/my-budget
```

**How sharding works:**
- Beaker creates 4 replicas (nodes), each with `BEAKER_REPLICA_RANK=0..3`
- BFS2 auto-detects these environment variables
- Each node processes files at indices `rank, rank+N, rank+2N, ...` (interleaved)
- Example: 48 files, 4 nodes → each node processes 12 files
- Each node uses all 8 GPUs internally via `GPUDeviceScheduler`

```
Node 0 (rank=0): files 0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44
Node 1 (rank=1): files 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45
Node 2 (rank=2): files 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46
Node 3 (rank=3): files 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47
```

You can also shard manually (without Beaker):
```bash
bfs batch params.csv dataset.csv --shard-index 0 --num-shards 4 --output-dir /results
```

### Preemptible Jobs (Low Priority)

Run at low priority to use idle cluster capacity. Jobs can be preempted (killed) when higher-priority work arrives, then automatically restarted:

```bash
bfs beaker spec my-workspace/config my-workspace/config \
  --docker-image ghcr.io/allencell/bfs2-gpu:2.36.0 \
  --cluster ai2/jupiter-cirrascale-2 \
  --gpu-count 8 --gpu-type h100 \
  --num-nodes 4 \
  --preemptible \
  --max-retries 3 \
  --priority low \
  --budget ai2/my-budget
```

**What happens on preemption:**
1. Beaker kills the job
2. Beaker automatically restarts it (up to `max_retries` times)
3. BFS2's checkpoint system detects previously completed files
4. Processing resumes from where it left off — no wasted work

See [Checkpoint & Resume System](#checkpoint--resume-system) for details.

### Data Sources

BFS2 Beaker specs support three data source types:

| Source | Format | Example |
|--------|--------|---------|
| Beaker dataset | `workspace/dataset-name` | `ai2/my-experiment-data` |
| Weka filesystem | `weka://bucket-name` | `weka://microscopy-data` |
| Host path | `/absolute/path` | `/net/nfs/shared/data` |

```bash
# Beaker dataset
bfs beaker spec ai2/config ai2/config --input-data ai2/raw-images

# Weka filesystem
bfs beaker spec ai2/config ai2/config --input-data weka://microscopy --input-mount /data

# Host path (on-premise NFS)
bfs beaker spec ai2/config ai2/config --input-data /net/nfs/microscopy
```

**When your dataset CSV contains S3 paths**, you don't need to mount input data at all — BFS2 reads directly from S3 via fsspec:
```bash
bfs beaker spec ai2/config ai2/config \
  --gpu-count 8 --gpu-type h100
# No --input-data needed; S3 paths in the CSV work directly
```

#### S3 credentials on Beaker (private buckets)

A local `docker run` can forward `-e AWS_ACCESS_KEY_ID=…` (see
[S3 / Cloud Data](#s3--cloud-data)), but a Beaker job spec has no
host environment to inherit from. Inject credentials through
**Beaker workspace secrets** with `--env-secrets`, which maps an
environment variable name to the name of a secret stored in the
workspace:

```bash
# 1. Store the credentials as workspace secrets (once per workspace)
beaker secret write --workspace ai2/my-workspace AWS_KEY    "$AWS_ACCESS_KEY_ID"
beaker secret write --workspace ai2/my-workspace AWS_SECRET "$AWS_SECRET_ACCESS_KEY"

# 2. Reference them by name when generating the spec
bfs beaker spec ai2/config ai2/config \
  --gpu-count 8 --gpu-type h100 \
  --env-secrets '{"AWS_ACCESS_KEY_ID": "AWS_KEY", "AWS_SECRET_ACCESS_KEY": "AWS_SECRET"}'
```

This emits secret-backed `env_vars` in the spec — the values never
appear in the YAML:

```yaml
  env_vars:
  - {name: AWS_ACCESS_KEY_ID, secret: AWS_KEY}
  - {name: AWS_SECRET_ACCESS_KEY, secret: AWS_SECRET}
```

**What the credentials reach.** The fsspec-based readers (CZI,
OME-Zarr, and ND2 *metadata*) use the standard AWS credential chain
when credentials are present — so injected secrets are honored — and
fall back to anonymous access only for public buckets
(`bfs2/io/remote_file_utils.py::_s3_storage_options`).

> **⚠️ Private-S3 ND2: mount, don't stream.** ND2 **pixel/frame**
> reads use unsigned HTTP byte-range requests and therefore support
> only **public** `http(s)://` URLs — they cannot authenticate to a
> private bucket (an `s3://` or signed-HTTPS frame path is not yet
> implemented). For a **private** ND2 on Beaker, **mount the data** as
> a Beaker dataset / Weka / host path (`--input-data …`, see
> [Data Sources](#data-sources)) so the container reads it as a local
> file via the fast local path — no S3 streaming, no credentials in the
> read path. Reserve `--env-secrets` for the CZI / OME-Zarr / metadata
> paths and for any tooling in the job that needs AWS creds. Validate
> against your bucket's access policy before a large H100 run.

### Keeping TensorRT engines between Beaker jobs

Every Beaker job starts a fresh container, so without a writable mount each job rebuilds its
TensorRT engines (see [TensorRT in the image](#tensorrt-in-the-image)). Beaker datasets are
read-only once committed, so the cache must be a writable mount: a Weka bucket, or a host path
on on-prem clusters. `bfs beaker spec` has no option for it yet; add the mount and the variable
to the generated YAML:

```yaml
  datasets:
  - source: {weka: <your-bucket>}
    mount_path: /weka/<your-bucket>
  env_vars:
  - {name: BFS2_TRT_CACHE_DIR, value: /weka/<your-bucket>/bfs2-trt-cache}
```

One cache serves every cluster: engines are stored per GPU model. Engine files are written in
place, so before fanning a new image or GPU type out to many replicas, run one job to build the
engines first; replicas that start together would otherwise all build them.

### Monitoring Jobs

```bash
# Check status
bfs beaker status <experiment-id>

# Or use beaker CLI directly
beaker experiment get <experiment-id>
beaker experiment logs <experiment-id>

# Stream logs in real-time
beaker experiment logs <experiment-id> --follow
```

---

## Checkpoint & Resume System

### How It Works

BFS2 writes atomic completion markers after each file+stage succeeds. If a job is killed and restarted, it checks for these markers and skips completed work:

```
{output_dir}/.checkpoints/
├── preprocess/
│   ├── file_001.done    ← JSON: {success: true, completed_at: ..., duration: ...}
│   ├── file_002.done
│   └── file_003.done
├── segment/
│   ├── file_001.done
│   └── file_002.done    ← file_003 was processing when killed → not checkpointed
├── features/
└── track/
```

**Atomicity guarantee:** Checkpoints are written via `tempfile → os.replace()`. A crash during the write never leaves a corrupt `.done` file. On restart, corrupt or missing checkpoints cause the file to be reprocessed.

### Resume After Crash or Preemption

On restart, BFS2 prints what it's resuming from:

```
Loading parameters from: /config/params.csv
Loading dataset from: /config/dataset.csv

  Resuming from checkpoints:
    preprocess: 48 files already done
    segment: 23 files already done

Batch Processing Configuration:
  Parameters: 190 settings
  Files: 48
  Stages: preprocess, segment, features, track
  GPU: True

============================================================
Stage: preprocess (0 remaining, 48 checkpointed)
============================================================

============================================================
Stage: segment (25 remaining, 23 checkpointed)
============================================================

  [24/48] segment: file_024
  ...
```

### Checkpoint Files

Each `.done` file is a small JSON:
```json
{
  "success": true,
  "stage": "segment",
  "file_stem": "file_024",
  "config_hash": "",
  "duration_seconds": 142.7,
  "completed_at": "2026-04-09T14:32:01"
}
```

A checkpoint is only considered valid if:
1. The `.done` file exists
2. It contains valid JSON
3. The `success` field is `true`

### Clearing Checkpoints

To reprocess everything from scratch:
```bash
# Remove all checkpoints
rm -rf /output/.checkpoints/

# Or remove checkpoints for a specific stage
rm -rf /output/.checkpoints/segment/
```

---

## Using Gantry (Quick Iteration)

For rapid development without rebuilding Docker images:

```bash
pip install beaker-gantry

# Run directly from your local code
gantry run \
  --gpu-type h100 --gpus 8 \
  --cluster ai2/jupiter-cirrascale-2 \
  --dataset 'my-workspace/my-config:/config' \
  -- bfs batch /config/params.csv /config/dataset.csv \
     --stages preprocess,segment --output-dir /results

# With custom Docker base image
gantry run \
  --docker-image ghcr.io/allencell/bfs2-gpu:latest \
  --system-python \
  --gpu-type h100 --gpus 8 \
  -- bfs batch /config/params.csv /config/dataset.csv \
     --output-dir /results
```

**When to use Gantry vs Docker:**
- **Gantry**: Iterating on parameters, testing pipeline changes, small experiments
- **Docker**: Production runs, reproducible experiments, large-scale batch processing

---

## CI/CD: Automated Docker Builds

Docker images are built automatically as part of the BFS2 release pipeline:

```
Push to main → Release Please → Creates release PR
                                       ↓
                              Merge release PR
                                       ↓
                              Release created (v2.1.5)
                                       ↓
                    ┌──────────────────┼──────────────────┐
                    ↓                  ↓                  ↓
            Build Installers    Build Docker Image   (other jobs)
            (Windows + Linux)   (GHCR push)
                    ↓                  ↓
            Upload to release   Tags: 2.1.5, 2.1, latest, <sha>
```

**Triggered by:**
- **Release tags** (`v*`): Pushed to GHCR with version tags
- **Pull requests**: Build-only (no push) to validate Dockerfile changes
- **Manual dispatch**: For ad-hoc builds

**Image tags generated:**
| Tag | When | Example |
|-----|------|---------|
| `latest` | Every release | `ghcr.io/allencell/bfs2-gpu:latest` |
| `{version}` | Every release | `ghcr.io/allencell/bfs2-gpu:2.36.0` |
| `{major}.{minor}` | Every release | `ghcr.io/allencell/bfs2-gpu:2.1` |
| `{sha}` | Every build | `ghcr.io/allencell/bfs2-gpu:abc1234` |

---

## Configuration Reference

### `bfs beaker spec` Options

| Flag | Default | Description |
|------|---------|-------------|
| `--docker-image` | `ghcr.io/allencell/bfs2-gpu:latest` | Docker image tag (registry pull) |
| `--beaker-image` | (none) | Beaker-hosted image (e.g. `user/bfs2-gpu-full-v3` from `beaker image create`). Emits `image: {beaker: …}` instead of a registry pull. Takes precedence over `--docker-image`. See [Private images on Beaker](#private-images-on-beaker). |
| `--cluster` | (any) | Beaker cluster name |
| `--budget` | (none) | Beaker budget account |
| `--gpu-count` | 8 | GPUs per node |
| `--gpu-type` | h100 | GPU type constraint |
| `--memory` | 64GiB | Memory per node |
| `--shared-memory` | 16GiB | Shared memory (/dev/shm) |
| `--cpu-count` | 32 | CPUs per node |
| `--num-nodes` | 1 | Parallel nodes (enables sharding) |
| `--stages` | preprocess,segment,features,track | Pipeline stages |
| `--output` | beaker-spec.yaml | Output YAML path |
| `--input-data` | (none) | Raw data source |
| `--input-mount` | /input | Mount point for input data |
| `--models-source` | (none) | Models bundle: Beaker dataset ID, Weka bucket (`weka://...`), or host path. Empty = rely on models baked into the image. |
| `--models-mount` | /app/models | Mount point for the models bundle; also exported as `BFS2_MODELS_DIR` for runtime discovery. |
| `--priority` | normal | Task priority |
| `--preemptible` | false | Allow preemption |
| `--max-retries` | 3 | Auto-retries on preemption |
| `--timeout-hours` | 0 (none) | Max runtime per node |
| `--env-secrets` | (none) | JSON map of env-var name → Beaker secret name, e.g. `'{"AWS_ACCESS_KEY_ID": "AWS_KEY"}'`. Injects credentials (e.g. for private S3) without writing values into the spec. See [S3 credentials on Beaker](#s3-credentials-on-beaker-private-buckets). |

### `bfs batch` Sharding Options

| Flag | Default | Description |
|------|---------|-------------|
| `--shard-index` | (auto) | Shard index (0-based). Auto-detected from `BEAKER_REPLICA_RANK` |
| `--num-shards` | (auto) | Total shards. Auto-detected from `BEAKER_REPLICA_COUNT` |

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `BEAKER_REPLICA_RANK` | Set by Beaker: replica index (0 to N-1) |
| `BEAKER_REPLICA_COUNT` | Set by Beaker: total replicas |
| `CUDA_VISIBLE_DEVICES` | Limit which GPUs are used |
| `AWS_ACCESS_KEY_ID` | S3 authentication |
| `AWS_SECRET_ACCESS_KEY` | S3 authentication |
| `BFS2_CP3_PYTHON` | Path to Cellpose 3 Python (set in Docker image) |
| `BFS2_TRT_CACHE_DIR` | One folder for every TensorRT engine (set to `/var/cache/bfs2/trt` in the Docker image; unset elsewhere). Mount a volume there to keep engines between containers. `denoise_trt_cache_dir` still overrides it for denoise. |
| `CELLPOSE_LOCAL_MODELS_PATH` | Where Cellpose 3 and 4 look for built-in model weights (set to `/app/cellpose_cache` in the Docker image) |
| `BFS_MODELS_DIR` | **Host-side** override for `docker-compose.yml` — picks the directory bind-mounted into the container at `/app/models`. Defaults to `./models`. Read only on the host when launching Compose; **not** visible inside the container. |
| `BFS2_MODELS_DIR` | **In-container** root of the mounted models bundle (set by the Dockerfile and by `bfs beaker spec` when `--models-source` is supplied). Overrides the relative CSV defaults for `cellpose_model_dir`, `label_free_model_dir`, and `classification_model_dir`. |
| `BFS_LOG_LEVEL` | Logging level (DEBUG, INFO, WARNING, ERROR) |

!!! note "`BFS_MODELS_DIR` vs `BFS2_MODELS_DIR`"
    The two variables live on opposite sides of the container boundary. Set
    `BFS_MODELS_DIR=/path/on/host` before `docker compose up` to change
    **where the host mount points**; set `BFS2_MODELS_DIR=/path/in/container`
    inside the container (or let Beaker/Dockerfile do it) to change **where
    discovery looks**. They are not aliases — setting only the latter does
    not change the Compose bind source.

---

## Troubleshooting

### Docker: GPU not available

```bash
# Verify NVIDIA runtime is configured
docker run --rm --gpus all nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi

# If "could not select device driver", install nvidia-container-toolkit:
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### Docker: Out of shared memory

Cellpose and PyTorch use shared memory for data loading. Increase it:
```bash
docker run --gpus all --shm-size=16g ...
```
The `docker-compose.yml` already sets `shm_size: "16gb"`.

### Beaker: Job stuck in "pending"

- Check cluster capacity: `beaker cluster utilization <cluster>`
- Try a different cluster or set `--preemptible`
- Reduce `--gpu-count` if requesting too many GPUs

### Beaker: Job keeps getting preempted

- Increase `--max-retries` (up to 10)
- Run during off-peak hours
- The checkpoint system ensures no work is lost between retries

### Checkpoint: Want to reprocess a specific file

Delete its checkpoint:
```bash
rm /output/.checkpoints/segment/file_042.done
# Next run will reprocess file_042 for the segment stage
```

### S3: Authentication errors

```bash
# Verify AWS credentials are set
aws sts get-caller-identity

# Pass them to Docker
docker run --gpus all \
  -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY -e AWS_DEFAULT_REGION \
  bfs2-gpu batch ...
```
