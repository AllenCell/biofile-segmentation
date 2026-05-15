# Docker & Beaker Guide

Run BFS2 batch processing on local multi-GPU workstations and AI2 Beaker H100 clusters using the same Docker image. The containerized pipeline runs the exact same `bfs batch` command used locally — no code changes needed.

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Docker Image](#docker-image)
  - [Pull Pre-Built Image](#pull-pre-built-image)
  - [Build Locally](#build-locally)
  - [Image Architecture](#image-architecture)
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
docker run --rm --gpus all nvidia/cuda:13.2.0-base-ubuntu24.04 nvidia-smi
```

#### Driver Compatibility

The BFS2 Docker image is built on `nvidia/cuda:13.2.0-cudnn-*-ubuntu24.04`. Per the official [NVIDIA CUDA Toolkit Release Notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/), the native driver requirement table is:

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

1. **Beaker CLI**: `pip install beaker-py`
2. **Beaker token**: Set `BEAKER_TOKEN` environment variable or run `beaker configure`
3. **Workspace access**: Contact your AI2 team for workspace permissions

---

## Docker Image

### Pull Pre-Built Image

Every BFS2 release automatically builds and pushes a Docker image to GitHub Container Registry:

```bash
# Latest release
docker pull ghcr.io/allencell/bfs2-gpu:latest

# Specific version
docker pull ghcr.io/allencell/bfs2-gpu:2.1.5

# Specific commit
docker pull ghcr.io/allencell/bfs2-gpu:abc1234
```

### Build Locally

```bash
# Clone the repo
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS

# Build with the helper script
./scripts/docker_build.sh

# Or build directly
docker build -t bfs2-gpu .

# Build and push to GHCR
./scripts/docker_build.sh --push
```

### Image Architecture

The image uses a multi-stage build for minimal size:

| Stage | Base Image | Purpose | Size |
|-------|-----------|---------|------|
| Builder | `nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04` | Compile native extensions | ~8 GB |
| Runtime | `nvidia/cuda:13.2.0-cudnn-runtime-ubuntu24.04` | Run BFS2 pipeline | ~4 GB |

The **cudnn** variants include NVIDIA cuDNN which is required by PyTorch and Cellpose for GPU acceleration of convolutional neural networks.

**Dual Python environments:**
- `.venv` — Main: Cellpose 4, CuPy, PyTorch, all pipeline stages
- `.venv-cp3` — Denoising: Cellpose 3 (called as subprocess for denoise models)

**Pre-created mount points:**
| Path | Purpose |
|------|---------|
| `/data` | Input data (read-only) |
| `/config` | Processing parameters + dataset CSV |
| `/results` | Output directory (Beaker convention) |
| `/input` | Alternative input mount |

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
BFS_IMAGE=ghcr.io/allencell/bfs2-gpu:2.1.5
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
  --docker-image ghcr.io/allencell/bfs2-gpu:2.1.5 \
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
    docker: ghcr.io/allencell/bfs2-gpu:2.1.5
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
  - {name: NVIDIA_VISIBLE_DEVICES, value: all}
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
  --docker-image ghcr.io/allencell/bfs2-gpu:2.1.5 \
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
  --docker-image ghcr.io/allencell/bfs2-gpu:2.1.5 \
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
| `{version}` | Every release | `ghcr.io/allencell/bfs2-gpu:2.1.5` |
| `{major}.{minor}` | Every release | `ghcr.io/allencell/bfs2-gpu:2.1` |
| `{sha}` | Every build | `ghcr.io/allencell/bfs2-gpu:abc1234` |

---

## Configuration Reference

### `bfs beaker spec` Options

| Flag | Default | Description |
|------|---------|-------------|
| `--docker-image` | `ghcr.io/allencell/bfs2-gpu:latest` | Docker image tag |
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
| `--priority` | normal | Task priority |
| `--preemptible` | false | Allow preemption |
| `--max-retries` | 3 | Auto-retries on preemption |
| `--timeout-hours` | 0 (none) | Max runtime per node |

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
| `BFS_LOG_LEVEL` | Logging level (DEBUG, INFO, WARNING, ERROR) |

---

## Troubleshooting

### Docker: GPU not available

```bash
# Verify NVIDIA runtime is configured
docker run --rm --gpus all nvidia/cuda:13.2.0-base-ubuntu24.04 nvidia-smi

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
