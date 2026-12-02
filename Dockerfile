# =============================================================================
# BFS2 Docker Image - GPU-accelerated bioimage analysis pipeline
# =============================================================================
# Multi-stage build with dual Python environments:
#   - bfs2 (main): Cellpose 4, CuPy, PyTorch, full pipeline
#   - bfs2-cp3:    Cellpose 3 for denoising (subprocess)
#
# TensorRT engines are cached in $BFS2_TRT_CACHE_DIR (/var/cache/bfs2/trt).
# Mount a volume there or every new container rebuilds them:
#   docker run --gpus all -v bfs2-trt-cache:/var/cache/bfs2/trt ... bfs2-gpu batch ...
#
# Build:
#   docker build -t bfs2-gpu .
#   docker build -t bfs2-gpu --build-arg PYTHON_VERSION=3.13 .
#
# Run:
#   docker run --gpus all bfs2-gpu batch /config/params.csv /config/dataset.csv
#   docker run --gpus all -v ./data:/data -v ./output:/output bfs2-gpu \
#     batch /config/params.csv /data/dataset.csv --output-dir /output
# =============================================================================

# ---------------------------------------------------------------------------
# Stage 1: Builder - install BFS2 with GPU dependencies
# ---------------------------------------------------------------------------
FROM nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04 AS builder

ARG PYTHON_VERSION=3.13
ARG DEBIAN_FRONTEND=noninteractive

# Path (relative to the build context) to the models folder baked into the image
# under /app/models/: the fine-tuned Cellpose weights (segmentation_models/) and
# the label-free models (labelfree/), plus classifiers. Every image bakes them.
# CI stages its synced bundle as .models-bake (.github/workflows/docker.yml), and
# scripts/docker_build.sh --models-dir <dir> stages a local tree the same way.
# The install/.empty-models default exists only so the check below can name the
# fix: a build without a bundle FAILS unless ALLOW_EMPTY_MODELS=1 is passed, so a
# models-less image cannot be built by accident.
ARG MODELS_SRC=install/.empty-models
ARG ALLOW_EMPTY_MODELS=0

# Whether to bake Cellpose's four built-in models (cpsam, cpsam_v2, cpdino,
# cpdino-vitb; Cellpose 4) and the default denoise_cyto3 model (Cellpose 3) into
# /app/cellpose_cache, so segmentation and denoise run offline with no first-run
# download. Pass
#   docker build --build-arg CACHE_CELLPOSE_MODELS=0 .
# for an ad-hoc build that downloads them at runtime instead.
ARG CACHE_CELLPOSE_MODELS=1

# System dependencies for building native extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    ca-certificates \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libffi-dev \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Install uv (fast Python package manager)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Models FIRST, above the source copies. Layers invalidate downward, so with this
# below the source a code-only commit would re-run a multi-GB copy into the
# builder layer on every build. The models tree changes far less often than the
# code, so it belongs in the more stable position. (The runtime stage orders
# these the same way, for the same reason.)
COPY ${MODELS_SRC} /app/models/
RUN missing=""; \
    for d in segmentation_models labelfree; do \
        [ -n "$(find /app/models/$d -type f 2>/dev/null | head -n 1)" ] || missing="$missing $d/"; \
    done; \
    if [ -n "$missing" ] && [ "$ALLOW_EMPTY_MODELS" != "1" ]; then \
        echo "FATAL: the models bundle has no files in:$missing (MODELS_SRC=${MODELS_SRC})." >&2; \
        echo "Build with scripts/docker_build.sh --models-dir <models folder>, or pass" >&2; \
        echo "--build-arg MODELS_SRC=<folder inside the build context>; --build-arg ALLOW_EMPTY_MODELS=1 builds without them." >&2; \
        exit 1; \
    fi; \
    echo "[OK] models bundle: $(find /app/models -type f | wc -l) files, $(du -sh /app/models | cut -f1)"
# The bundle carries the same weights under more than one folder (cellpose/ and
# segmentation_models/ hold identical files: 2.4 GB on the 2.36.0 bundle).
# Hardlinking identical files keeps every path and stores the bytes once; the
# runtime stage's single COPY of /app/models keeps the links.
RUN hardlink --ignore-time /app/models

# Copy project files
COPY pyproject.toml .
COPY bfs2/ bfs2/
COPY install/ install/
COPY scripts/cache_cellpose_models.py scripts/cache_cellpose_models.py

# Create main BFS2 virtual environment with GPU deps
#
# IMPORTANT: we pass --python explicitly to every `uv pip install` instead of
# relying on `. .venv/bin/activate`. Activation scripts from relocatable venvs
# do not always export VIRTUAL_ENV correctly inside a RUN step, and when
# VIRTUAL_ENV is unset, `uv pip install` falls back to discovering `.venv` in
# the current directory — which means a later install targeting `.venv-cp3`
# can silently write to `.venv` instead. Explicit --python avoids the
# ambiguity entirely.
#
# Wheel downloads go to a cache MOUNT rather than into the layer. The old
# `--no-cache` existed so downloads would not double disk usage and exhaust a
# GitHub-hosted runner; this build is self-hosted, and a cache mount is strictly
# better on both counts — the cache lives outside the image (so layers stay the
# same size) and survives between builds (so a dependency bump no longer
# re-downloads ~3 GB of torch/cupy wheels). podman/buildah supports
# RUN --mount=type=cache, and with --layers the cache persists across runs.
# --relocatable makes venv use relative paths so it works after COPY to runtime stage.
#
# torch index: without an explicit PyTorch index, `torch==2.15.0` resolves to
# PyPI's default wheel, which is the +cu132 build — diverging from the Windows
# installers and the install/requirements/requirements.txt lockfile, both of
# which use +cu134. Pass the cu134 wheel index (and the same unsafe-best-match
# strategy the lockfile was compiled with) so the image installs torch
# 2.15.0+cu134 to match. See pyproject.toml [project.optional-dependencies].gpu.
# cu134 runs on the Beaker H200 nodes' R580 (CUDA 13.0) driver through CUDA 13.x
# minor version compatibility — see NVIDIA_REQUIRE_CUDA below.
#
# TensorRT: the `tensorrt` extra (onnx, tensorrt) makes seg_use_tensorrt and
# the label-free TRT backend actually run on TensorRT; without it both silently
# fall back to PyTorch. pypi.nvidia.com serves the tensorrt-cu13 packages, and
# unsafe-best-match lets uv take each package from whichever index has its best
# wheel. Same specs and indexes as the desktop installer's _install_tensorrt_stack.
# torch-tensorrt is not installed until a release supports torch 2.15 + TensorRT
# 11.4 (see pyproject [tensorrt]); the check below asserts it stays absent.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv .venv --python ${PYTHON_VERSION} --relocatable && \
    uv pip install --python /app/.venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu134 \
        --extra-index-url https://pypi.nvidia.com \
        --index-strategy unsafe-best-match \
        -e ".[headless,label-free,tensorrt]" && \
    uv pip install --python /app/.venv/bin/python fsspec[s3] s3fs boto3 && \
    uv pip install --python /app/.venv/bin/python "https://github.com/facebookresearch/dinov3/archive/346f38fee679c56a6888f91c51670fae61d364e0.zip" && \
    /app/.venv/bin/python -c "import dinov3; print('[OK] main venv: dinov3 (Cellpose cpdino backbone)')" && \
    /app/.venv/bin/python -m compileall -q bfs2/ && \
    /app/.venv/bin/python -c "import cellpose, bfs2; assert cellpose.version.startswith('4'), f'FATAL: main venv got cellpose {cellpose.version}, expected 4.x'; print(f'[OK] main venv: bfs2 {bfs2.__version__}, cellpose {cellpose.version}')" && \
    /app/.venv/bin/python -c "import importlib.util as iu, tensorrt, onnx, torch; assert not iu.find_spec('torch_tensorrt'), 'FATAL: main venv has torch_tensorrt'; assert torch.version.cuda == '13.4', f'FATAL: main venv torch is CUDA {torch.version.cuda}, expected 13.4'; print(f'[OK] main venv: torch {torch.__version__}, tensorrt {tensorrt.__version__}, onnx {onnx.__version__}')"

# Bake Cellpose's built-in models so the runtime image segments offline. The
# runtime sets CELLPOSE_LOCAL_MODELS_PATH to /app/cellpose_cache. Deliberately
# NOT under /app/models: docker-compose.yml and the docs mount the host models
# folder read-only over /app/models, which would hide a cache baked there.
# All four built-ins: cpdino and cpdino-vitb load through Meta's dinov3, installed
# above from the same pinned archive as install.sh, install.ps1 and the bundled
# installer (DINOV3_ARCHIVE_URL). The script fails the build if a file did not
# land. Downloads go to a cache mount so a code-only rebuild does not fetch them again.
ARG CACHE_CELLPOSE_MODELS
RUN --mount=type=cache,target=/root/.cache/bfs2-cellpose-models \
    mkdir -p /app/cellpose_cache && \
    if [ "$CACHE_CELLPOSE_MODELS" = "1" ]; then \
        /app/.venv/bin/python scripts/cache_cellpose_models.py \
            --cache-dir /root/.cache/bfs2-cellpose-models --models cpsam cpsam_v2 cpdino cpdino-vitb && \
        for m in cpsam cpsam_v2 cpdino cpdino-vitb; do \
            cp -a "/root/.cache/bfs2-cellpose-models/$m" /app/cellpose_cache/ && \
            chmod a+r "/app/cellpose_cache/$m" || exit 1; \
        done; \
    fi

# Create Cellpose 3 environment for denoising (separate venv because CP3 and
# CP4 are incompatible — different Python API, different dependency pins).
# Same --python discipline as above.
# `packaging` is required by cellpose's denoise import — uv does not pull it in
# transitively here, and without it `from cellpose import denoise` fails with
# "No module named 'packaging'", silently disabling ALL denoising in the
# container. The verify step below imports denoise so a future regression fails
# the build instead of surfacing only at runtime.
# `requests`: the runner's GPU tiler path imports bfs2.io.remote_file_utils,
# which imports requests at module level.
#
# onnx + tensorrt make denoise_use_tensorrt work: the CP3 runner builds its
# ONNX -> TensorRT engine inside this venv, and without them it logs
# "TensorRT unavailable" and denoises on PyTorch (~2.1x slower,
# docs/performance-benchmark.md). The denoise path never uses torch-tensorrt.
# Same split as the desktop installer's _install_cp3_tensorrt_stack.
#
# onnx is capped below 1.19 here, unlike in .venv: cellpose 3 pins numpy<2.1,
# ml-dtypes 0.5+ needs numpy>=2.1 on Python 3.13, and onnx 1.19+ declares an
# unbounded ml_dtypes while needing 0.5's float4_e2m1fn. Uncapped, uv resolves
# onnx 1.19 with ml-dtypes 0.4.1 and `import onnx` fails with AttributeError.
# onnx 1.18 does not depend on ml_dtypes and ships cp313 wheels. The desktop
# installer's CP3 env is Python 3.12, where ml-dtypes 0.5 accepts numpy 2.0.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv .venv-cp3 --python ${PYTHON_VERSION} --relocatable && \
    uv pip install --python /app/.venv-cp3/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu134 \
        --extra-index-url https://pypi.nvidia.com \
        --index-strategy unsafe-best-match \
        "cellpose>=3.0,<4.0" numpy scipy packaging requests \
        "onnx>=1.17,<1.19" "tensorrt==11.4.0.106" && \
    /app/.venv-cp3/bin/python -c "import cellpose; from cellpose import denoise; assert cellpose.version.startswith('3'), f'FATAL: cp3 venv got cellpose {cellpose.version}, expected 3.x'; print(f'[OK] cp3 venv: cellpose {cellpose.version} (+denoise import)')" && \
    /app/.venv-cp3/bin/python -c "import tensorrt, onnx; print(f'[OK] cp3 venv: tensorrt {tensorrt.__version__}, onnx {onnx.__version__}')"

# The default denoise model (denoise_model=denoise_cyto3, 26 MB) into the same
# cache, so denoise also runs offline. Loaded exactly as the CP3 runner loads it;
# Cellpose 3 reads CELLPOSE_LOCAL_MODELS_PATH at import.
RUN if [ "$CACHE_CELLPOSE_MODELS" = "1" ]; then \
        CELLPOSE_LOCAL_MODELS_PATH=/app/cellpose_cache /app/.venv-cp3/bin/python -c \
            "from cellpose import denoise; denoise.DenoiseModel(gpu=False, model_type='denoise_cyto3', nchan=1, chan2=False)" && \
        test -s /app/cellpose_cache/denoise_cyto3 && chmod a+r /app/cellpose_cache/denoise_cyto3 && \
        ls -l /app/cellpose_cache; \
    fi

# Aggressive cleanup of both venvs before the multi-stage COPY.
#
# CuPy wheels and PyTorch wheels both bundle nvidia-* CUDA libraries
# (cublas, cufft, curand, cusolver, cusparse, cudnn, nccl). These are
# duplicated in the main .venv (one set from cupy-cuda13x, one set from
# torch) and in .venv-cp3 (another full set from cellpose 3's torch dep).
# Combined, this previously hit "no space left on device" during the
# image export phase.
#
# Safe removals:
#  - All __pycache__ / *.pyc (regenerated on demand)
#  - *.pyi stub files (only used by type checkers, not runtime)
#  - tests/ test/ directories inside site-packages (not needed in
#    production)
#  - *.dist-info/RECORD (hash files, not needed at runtime)
#  - Unused locale files
#
# NOTE: We deliberately do NOT delete "testing" directories. Several
# packages ship a public, runtime-imported ``testing`` submodule —
# e.g. ``xarray/__init__.py`` does ``from xarray import ... testing``,
# and ``numpy``/``cupy`` expose ``.testing`` as public API — so removing
# it breaks ``import xarray`` (and others) with a misleading
# "partially initialized module / circular import" error. Only the
# ``tests``/``test`` suites are safe to strip. (Previously this matched
# ``testing`` too and required an ever-growing ``-not -path`` exclude
# list — torch, numpy, then cupy — and still missed xarray.)
#
# NOTE: ``mahotas/tests`` is kept too. ``mahotas/__init__.py`` does
# ``from .tests import run as test`` at import time, so stripping it makes
# ``import mahotas`` fail -> ``import cp_measure.bulk`` fail (measuretexture
# imports mahotas) -> ``HAS_CP_MEASURE`` False, which silently turns every
# CellProfiler feature off while the run still reports success (v2.40.0).
# The import check at the end of the loop makes the next such removal fail
# the build instead.
#
# Then the two venvs move under /venvs and identical files are hardlinked.
# Both run torch 2.15.0+cu134 with the same nvidia-* CUDA wheels, and both carry
# tensorrt_libs (4.3 GB), so ~10 GB of .venv-cp3 is byte-identical to .venv.
# The runtime stage copies /venvs/ in ONE COPY, which keeps the hardlinks
# (verified in the built image: one inode, link count 2); two separate COPYs
# would store every shared byte twice. Nothing writes into site-packages at
# runtime, so sharing an inode between the venvs is safe.
RUN set -eux; \
    for VENV in /app/.venv /app/.venv-cp3; do \
        test -d "$VENV"; \
        test -d "$VENV/lib"; \
        find "$VENV" -type d -name "__pycache__" -exec rm -rf {} +; \
        find "$VENV" -type f -name "*.pyc" -delete; \
        find "$VENV" -type f -name "*.pyo" -delete; \
        find "$VENV/lib" -type d \( -name "tests" -o -name "test" \) \
            -not -path "*/mahotas/tests" \
            -prune -exec rm -rf {} +; \
        if "$VENV/bin/python" -c 'import importlib.util as u, sys; sys.exit(0 if u.find_spec("cp_measure") else 1)'; then \
            "$VENV/bin/python" -c "import cp_measure.bulk"; \
        fi; \
    done; \
    mkdir /venvs; \
    mv /app/.venv /app/.venv-cp3 /venvs/; \
    hardlink --ignore-time /venvs; \
    # Show final venv sizes for the build log (du counts a hardlinked file once)
    du -sh /venvs/.venv /venvs/.venv-cp3

# Copy the uv-managed Python installation so the runtime stage has the interpreter
RUN cp -a /root/.local/share/uv/python /app/.uv-python

# ---------------------------------------------------------------------------
# Stage 2: Runtime - slim image with pre-built environments
# ---------------------------------------------------------------------------
#
# The plain CUDA base, not cudnn-runtime: every CUDA library the venvs load comes
# from the nvidia-* wheels (torch, CuPy and TensorRT find them through their own
# paths), so cudnn-runtime's /usr/local/cuda libraries and system cuDNN were
# 2.3 GB nobody loaded. Checked on this base: CuPy elementwise, NVRTC RawKernel
# with cuda_fp16.h, FFT and cuBLAS; torch matmul/bmm and cuDNN conv in both venvs;
# a TensorRT engine build; and a bfs batch denoise + segment run on TensorRT.
FROM nvidia/cuda:13.2.1-base-ubuntu24.04 AS runtime

ARG DEBIAN_FRONTEND=noninteractive

# Runtime system dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the uv-managed Python so venv symlinks resolve
COPY --from=builder /app/.uv-python /root/.local/share/uv/python

# Copy both virtual environments in ONE COPY so the hardlinks between them
# survive (see the dedup step in the builder). Lands as /app/.venv and
# /app/.venv-cp3.
COPY --from=builder /venvs/ /app/

# Copy models bundle (real or empty sentinel) from builder stage.
#
# ORDERING: this MUST stay above the source COPY. Layers invalidate downward,
# so with the models layer below the code layer every commit would rebuild and
# re-push the whole bundle (~6.6 GB once MODELS_SRC points at a real tree).
# Above it, the models layer is unchanged by a code-only commit and the registry
# dedups it away on push.
COPY --from=builder /app/models /app/models

# Cellpose built-in models (CACHE_CELLPOSE_MODELS), outside /app/models so a
# read-only models mount does not hide them. Also above the source COPY.
COPY --from=builder /app/cellpose_cache /app/cellpose_cache

# Copy BFS2 source
COPY --from=builder /app/bfs2 /app/bfs2
COPY --from=builder /app/pyproject.toml /app/pyproject.toml

# Verify BOTH venvs survived the COPY correctly.
# Main venv must have Cellpose 4 (for segmentation with cpsam model).
# CP3 venv must have Cellpose 3 (for denoising subprocess).
# Both must still carry TensorRT after the cleanup step and the COPY.
# If either assertion fails, the build fails immediately — no broken images.
RUN /app/.venv/bin/python -c "\
import bfs2, cellpose; \
assert cellpose.version.startswith('4'), f'FATAL: main venv has cellpose {cellpose.version}, expected 4.x'; \
print(f'[runtime] main venv OK: bfs2 {bfs2.__version__}, cellpose {cellpose.version}')" && \
    /app/.venv/bin/python -c "import tensorrt, onnx; print(f'[runtime] main venv OK: tensorrt {tensorrt.__version__}, onnx {onnx.__version__}')" && \
    /app/.venv-cp3/bin/python -c "\
import cellpose; \
assert cellpose.version.startswith('3'), f'FATAL: cp3 venv has cellpose {cellpose.version}, expected 3.x'; \
print(f'[runtime] cp3 venv OK: cellpose {cellpose.version}')" && \
    /app/.venv-cp3/bin/python -c "import tensorrt, onnx; print(f'[runtime] cp3 venv OK: tensorrt {tensorrt.__version__}')" && \
    echo "[runtime] tensorrt_libs/libnvinfer.so.11 link count (2 = shared by both venvs): $(stat -c %h /app/.venv/lib/python*/site-packages/tensorrt_libs/libnvinfer.so.11)"

# Environment setup
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app"
ENV PYTHONUNBUFFERED=1

# NVIDIA container runtime
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Override the base image's NVIDIA_REQUIRE_CUDA compat allowlist.
#
# Per the official NVIDIA CUDA Toolkit Release Notes driver table:
#   CUDA 13.2 GA  →  Linux >= 595.45.04 (native)
#   CUDA 13.1 U1  →  Linux >= 590.48.01
#   CUDA 13.0 GA  →  Linux >= 580.65.06
#   CUDA 13.x MVC →  Driver >= 580 (Minor Version Compatibility, no max)
#
# The nvidia/cuda:13.2.1-base-ubuntu24.04 base image's default
# NVIDIA_REQUIRE_CUDA lists tested driver branches (535.x, 570.x, 580.x,
# 590.x) but does NOT list 595+, so the NVIDIA Container Runtime would
# reject hosts running the Linux 595+ drivers that NVIDIA actually
# recommends for CUDA 13.2.
#
# Require cuda>=13.0, not 13.2. The runtime compares this against the CUDA
# version the HOST DRIVER reports, and a 580-594 driver reports 13.0 (or
# 13.1), so "cuda>=13.2" refused exactly the hosts the MVC guarantee below
# covers: the AI Hub H200 nodes run 580.105.08 and every Beaker job failed
# with "unsatisfied condition: cuda>=13.2" before the container started.
# NVIDIA's Minor Version Compatibility lets any driver >= 580 run any CUDA
# 13.x toolkit, and 13.0 is the oldest version a 580 driver reports, so
# this still refuses drivers < 580. It accepts:
#   - Hosts with native CUDA 13.2 drivers (>= 595.45.04 Linux)
#   - Older LTS hosts (580–594) via MVC forward compat
#   - Windows WSL2 hosts running R595 branch drivers (e.g. 595.97)
#   - Future driver branches without requiring image rebuilds
ENV NVIDIA_REQUIRE_CUDA="cuda>=13.0"

# BFS2-specific: tell denoising subprocess where CP3 env lives
ENV BFS2_CP3_PYTHON="/app/.venv-cp3/bin/python"

# Default results directory (Beaker convention)
ENV BFS2_DEFAULT_OUTPUT="/results"

# Root for bundled Cellpose/label-free/classification models. Runtime code
# (and Beaker specs) can override with a volume mount + BFS2_MODELS_DIR env.
ENV BFS2_MODELS_DIR="/app/models"

# Where both Cellposes look for (and download) built-in model weights. Matches
# the cache dir the builder baked them into (CACHE_CELLPOSE_MODELS) so
# segmentation and denoise run offline; override at runtime to point at a
# mounted cache.
ENV CELLPOSE_LOCAL_MODELS_PATH="/app/cellpose_cache"

# One writable cache for every TensorRT engine (built-in and custom
# segmentation, CP3 denoise, label-free). Engines are built on first use and
# saved here, under a trt_engines_<GPU name>_sm<arch>/ folder per GPU model, so
# one volume serves mixed GPUs. Mount a volume here to keep them across
# containers: -v bfs2-trt-cache:/var/cache/bfs2/trt
ENV BFS2_TRT_CACHE_DIR="/var/cache/bfs2/trt"

# Create standard mount points
RUN mkdir -p /data /config /results /input /var/cache/bfs2/trt

# Health check — validates both venvs have the correct Cellpose major version.
# Catches accidental CP3/CP4 swaps that would break segmentation or denoising.
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD /app/.venv/bin/python -c "import bfs2, cellpose; assert cellpose.version.startswith('4')" && \
        /app/.venv-cp3/bin/python -c "import cellpose; assert cellpose.version.startswith('3')" || exit 1

ENTRYPOINT ["bfs"]
CMD ["--help"]
