# =============================================================================
# BFS2 Docker Image - GPU-accelerated bioimage analysis pipeline
# =============================================================================
# Multi-stage build with dual Python environments:
#   - bfs2 (main): Cellpose 4, CuPy, PyTorch, full pipeline
#   - bfs2-cp3:    Cellpose 3 for denoising (subprocess)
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
FROM nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04 AS builder

ARG PYTHON_VERSION=3.13
ARG DEBIAN_FRONTEND=noninteractive

# Path (relative to the build context) to a models folder that will be baked
# into the image under /app/models/. Defaults to install/.empty-models which
# ships an empty sentinel so the COPY always succeeds. Override to bake a real
# bundle into the image:
#   docker build --build-arg MODELS_SRC=./models -t bfs2-gpu-full .
# Leave the default for slim CI images; mount models at runtime instead
# (docker-compose volume or Beaker DataMount — see docs/docker-beaker.md).
ARG MODELS_SRC=install/.empty-models

# Whether to bake cellpose's built-in models (cpsam, cpsam_v2, cpdino,
# cpdino-vitb) into the image so segmentation works offline with no first-run
# HuggingFace download. Adds several GB to the image; pass
#   docker build --build-arg CACHE_CELLPOSE_MODELS=0 .
# for slim CI images that download/mount models at runtime instead.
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

# Copy project files
COPY pyproject.toml .
COPY bfs2/ bfs2/
COPY install/ install/
COPY scripts/cache_cellpose_models.py scripts/cache_cellpose_models.py

# Optional: bake models into the image when MODELS_SRC points at a real bundle.
# The default sentinel (install/.empty-models) keeps the slim image tiny.
COPY ${MODELS_SRC} /app/models/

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
# --no-cache avoids storing wheel downloads alongside installed packages,
# which would double disk usage and exhaust the GitHub Actions runner.
# --relocatable makes venv use relative paths so it works after COPY to runtime stage.
#
# torch index: without an explicit PyTorch index, `torch==2.12.1` resolves to
# PyPI's default wheel, which is the +cu130 build — diverging from the Windows
# installers and the install/requirements/requirements.txt lockfile, both of
# which use +cu132. Pass the cu132 wheel index (and the same unsafe-best-match
# strategy the lockfile was compiled with) so the image installs torch
# 2.12.1+cu132 to match. See pyproject.toml [project.optional-dependencies].gpu.
RUN uv venv .venv --python ${PYTHON_VERSION} --relocatable && \
    uv pip install --no-cache --python /app/.venv/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu132 \
        --index-strategy unsafe-best-match \
        -e ".[headless,label-free]" && \
    uv pip install --no-cache --python /app/.venv/bin/python fsspec[s3] s3fs boto3 && \
    /app/.venv/bin/python -m compileall -q bfs2/ && \
    /app/.venv/bin/python -c "import cellpose, bfs2; assert cellpose.version.startswith('4'), f'FATAL: main venv got cellpose {cellpose.version}, expected 4.x'; print(f'[OK] main venv: bfs2 {bfs2.__version__}, cellpose {cellpose.version}')"

# Bake cellpose's built-in models into the bundle so the runtime image segments
# offline. Writes into the models tree the runtime stage COPYs; runtime sets
# CELLPOSE_LOCAL_MODELS_PATH to this dir. Gated by CACHE_CELLPOSE_MODELS so slim
# images can skip the multi-GB download.
ARG CACHE_CELLPOSE_MODELS
RUN if [ "$CACHE_CELLPOSE_MODELS" = "1" ]; then \
        /app/.venv/bin/python scripts/cache_cellpose_models.py \
            --cache-dir /app/models/cellpose_cache --no-gpu; \
    fi

# Create Cellpose 3 environment for denoising (separate venv because CP3 and
# CP4 are incompatible — different Python API, different dependency pins).
# Same --python discipline as above.
# `packaging` is required by cellpose's denoise import — uv does not pull it in
# transitively here, and without it `from cellpose import denoise` fails with
# "No module named 'packaging'", silently disabling ALL denoising in the
# container. The verify step below imports denoise so a future regression fails
# the build instead of surfacing only at runtime.
RUN uv venv .venv-cp3 --python ${PYTHON_VERSION} --relocatable && \
    uv pip install --no-cache --python /app/.venv-cp3/bin/python \
        --extra-index-url https://download.pytorch.org/whl/cu132 \
        --index-strategy unsafe-best-match \
        "cellpose>=3.0,<4.0" numpy scipy packaging && \
    /app/.venv-cp3/bin/python -c "import cellpose; from cellpose import denoise; assert cellpose.version.startswith('3'), f'FATAL: cp3 venv got cellpose {cellpose.version}, expected 3.x'; print(f'[OK] cp3 venv: cellpose {cellpose.version} (+denoise import)')"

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
RUN set -eux; \
    for VENV in /app/.venv /app/.venv-cp3; do \
        test -d "$VENV"; \
        test -d "$VENV/lib"; \
        find "$VENV" -type d -name "__pycache__" -exec rm -rf {} +; \
        find "$VENV" -type f -name "*.pyc" -delete; \
        find "$VENV" -type f -name "*.pyo" -delete; \
        find "$VENV/lib" -type d \( -name "tests" -o -name "test" \) \
            -prune -exec rm -rf {} +; \
    done; \
    # Show final venv sizes for the build log
    du -sh /app/.venv /app/.venv-cp3

# Copy the uv-managed Python installation so the runtime stage has the interpreter
RUN cp -a /root/.local/share/uv/python /app/.uv-python

# ---------------------------------------------------------------------------
# Stage 2: Runtime - slim image with pre-built environments
# ---------------------------------------------------------------------------
FROM nvidia/cuda:13.2.0-cudnn-runtime-ubuntu24.04 AS runtime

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

# Copy virtual environments from builder
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/.venv-cp3 /app/.venv-cp3

# Copy BFS2 source
COPY --from=builder /app/bfs2 /app/bfs2
COPY --from=builder /app/pyproject.toml /app/pyproject.toml

# Copy models bundle (real or empty sentinel) from builder stage
COPY --from=builder /app/models /app/models

# Verify BOTH venvs survived the COPY correctly.
# Main venv must have Cellpose 4 (for segmentation with cpsam model).
# CP3 venv must have Cellpose 3 (for denoising subprocess).
# If either assertion fails, the build fails immediately — no broken images.
RUN /app/.venv/bin/python -c "\
import bfs2, cellpose; \
assert cellpose.version.startswith('4'), f'FATAL: main venv has cellpose {cellpose.version}, expected 4.x'; \
print(f'[runtime] main venv OK: bfs2 {bfs2.__version__}, cellpose {cellpose.version}')" && \
    /app/.venv-cp3/bin/python -c "\
import cellpose; \
assert cellpose.version.startswith('3'), f'FATAL: cp3 venv has cellpose {cellpose.version}, expected 3.x'; \
print(f'[runtime] cp3 venv OK: cellpose {cellpose.version}')"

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
# The nvidia/cuda:13.2.0-cudnn-runtime-ubuntu24.04 base image's default
# NVIDIA_REQUIRE_CUDA lists tested driver branches (535.x, 570.x, 580.x,
# 590.x) but does NOT list 595+, so the NVIDIA Container Runtime would
# reject hosts running the Linux 595+ drivers that NVIDIA actually
# recommends for CUDA 13.2.
#
# Setting a simple "cuda>=13.2" requirement relies on NVIDIA's Minor
# Version Compatibility guarantee: any driver >= 580 can run any CUDA
# 13.x toolkit. This accepts:
#   - Hosts with native CUDA 13.2 drivers (>= 595.45.04 Linux)
#   - Older LTS hosts (580–594) via MVC forward compat
#   - Windows WSL2 hosts running R595 branch drivers (e.g. 595.97)
#   - Future driver branches without requiring image rebuilds
ENV NVIDIA_REQUIRE_CUDA="cuda>=13.2"

# BFS2-specific: tell denoising subprocess where CP3 env lives
ENV BFS2_CP3_PYTHON="/app/.venv-cp3/bin/python"

# Default results directory (Beaker convention)
ENV BFS2_DEFAULT_OUTPUT="/results"

# Root for bundled Cellpose/label-free/classification models. Runtime code
# (and Beaker specs) can override with a volume mount + BFS2_MODELS_DIR env.
ENV BFS2_MODELS_DIR="/app/models"

# Where cellpose looks for its built-in model weights. Matches the cache dir the
# builder baked the models into (CACHE_CELLPOSE_MODELS) so segmentation runs
# offline; override at runtime to point at a mounted cache.
ENV CELLPOSE_LOCAL_MODELS_PATH="/app/models/cellpose_cache"

# Create standard mount points
RUN mkdir -p /data /config /results /input

# Health check — validates both venvs have the correct Cellpose major version.
# Catches accidental CP3/CP4 swaps that would break segmentation or denoising.
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD /app/.venv/bin/python -c "import bfs2, cellpose; assert cellpose.version.startswith('4')" && \
        /app/.venv-cp3/bin/python -c "import cellpose; assert cellpose.version.startswith('3')" || exit 1

ENTRYPOINT ["bfs"]
CMD ["--help"]
