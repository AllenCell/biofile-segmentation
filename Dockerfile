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

# Create main BFS2 virtual environment with GPU deps
# --no-cache avoids storing wheel downloads alongside installed packages,
# which would double disk usage and exhaust the GitHub Actions runner.
# --relocatable makes venv use relative paths so it works after COPY to runtime stage.
RUN uv venv .venv --python ${PYTHON_VERSION} --relocatable && \
    . .venv/bin/activate && \
    uv pip install --no-cache -e ".[headless]" && \
    uv pip install --no-cache fsspec[s3] s3fs boto3 && \
    .venv/bin/python -m compileall -q bfs2/

# Create Cellpose 3 environment for denoising
RUN uv venv .venv-cp3 --python ${PYTHON_VERSION} --relocatable && \
    . .venv-cp3/bin/activate && \
    uv pip install --no-cache "cellpose>=3.0,<4.0" numpy scipy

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

# Verify bfs2 is importable (editable install links preserved from builder)
RUN /app/.venv/bin/python -c "import bfs2; print('bfs2', bfs2.__version__)"

# Environment setup
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app"
ENV PYTHONUNBUFFERED=1

# NVIDIA container runtime
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# BFS2-specific: tell denoising subprocess where CP3 env lives
ENV BFS2_CP3_PYTHON="/app/.venv-cp3/bin/python"

# Default results directory (Beaker convention)
ENV BFS2_DEFAULT_OUTPUT="/results"

# Create standard mount points
RUN mkdir -p /data /config /results /input

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import bfs2; print(bfs2.__version__)" || exit 1

ENTRYPOINT ["bfs"]
CMD ["--help"]
