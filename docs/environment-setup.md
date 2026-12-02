# BFS2 Environment Setup Guide

Comprehensive guide to setting up the dual environment system required for BFS2.

## Table of Contents

- [Why Two Environments?](#why-two-environments)
- [Quick Setup](#quick-setup)
- [Detailed Setup](#detailed-setup)
- [Environment Management](#environment-management)
- [Verification](#verification)
- [Troubleshooting](#troubleshooting)
- [Advanced Configuration](#advanced-configuration)

---

## Why Two Environments?

BFS2 requires **two separate conda environments** due to conflicting Cellpose versions:

1. **bfs2-cp3**: Cellpose 3 environment
   - Purpose: Denoising only
   - Cellpose version: 3.1.x (`cellpose>=3.1,<4.0`)
   - Usage: `python -m cellpose --denoise`

2. **bfs2**: Main environment
   - Purpose: All other operations (segmentation, tracking, GUI)
   - Cellpose version: 4.0.7+ (latest)
   - Nellie: 1.0.3+ (organelle segmentation, one extra install step — see below)
   - Usage: Main pipeline, Streamlit GUI

```
┌─────────────────────────────────────────────────────────┐
│                    BFS2 Workflow                        │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────────┐    ┌────────────────────────────┐   │
│  │ Raw Data.nd2 │───>│ Step 1: DENOISE            │   │
│  └──────────────┘    │ Environment: bfs2-cp3      │   │
│                      │ Cellpose 3.1.x             │   │
│                      └────────────┬───────────────┘   │
│                                   │                    │
│                      ┌────────────▼───────────────┐   │
│                      │ Step 2-N: EVERYTHING ELSE  │   │
│                      │ Environment: bfs2          │   │
│                      │ Cellpose 4.0.7             │   │
│                      │ - Segmentation             │   │
│                      │ - Tracking                 │   │
│                      │ - Features                 │   │
│                      │ - GUI                      │   │
│                      └────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

**Why This Is Necessary:**
- Cellpose 3 and 4 have conflicting dependencies
- Cellpose 3 is required for specific denoising algorithms
- Cellpose 4 provides improved segmentation models
- Installing both in one environment causes conflicts

---

## Quick Setup

### Prerequisites

- Conda or Mamba installed
- Windows 10/11, macOS 10.14+, or Linux (Ubuntu 20.04+)
- 10GB+ free disk space
- (Optional) NVIDIA GPU with CUDA 13.x for GPU acceleration

### Installation

```bash
# 1. Clone repository
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS

# 2. Create Cellpose 3 environment
conda env create -f install/environments/environment-cp3.yml

# 3. Create main BFS2 environment
conda env create -f install/environments/environment-bfs2.yml
# OR for GPU support:
conda env create -f install/environments/environment-bfs2-gpu.yml

# 3b. Add Nellie (organelle segmentation) without its GUI dependencies.
# Required: the environment files leave it out because nellie declares
# `napari[all]`, which pulls GPL-3.0 PyQt6 into an otherwise BSD-3 install.
# BFS2 only uses nellie headlessly, and every dependency it needs is already
# in the environment, so --no-deps installs it cleanly.
conda activate bfs2   # or bfs2-gpu
pip install --no-deps "nellie>=1.0.3"

# 4. Verify installations
conda activate bfs2-cp3
python -c "import cellpose; print(f'CP3: {cellpose.__version__}')"
# Expected: 3.1.x

conda activate bfs2
python -c "import cellpose; print(f'CP4: {cellpose.__version__}')"
# Expected: 4.x.x
```

**That's it!** You now have both environments installed.

---

## Detailed Setup

### Step 1: Install Conda

If you don't have conda installed:

**Option A: Miniconda (Minimal)**

Download from: https://docs.conda.io/en/latest/miniconda.html

```bash
# Linux/macOS
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# Follow prompts, accept license, choose install location
```

**Option B: Mambaforge (Faster, Recommended)**

Download from: https://github.com/conda-forge/miniforge#mambaforge

```bash
# Linux/macOS
wget https://github.com/conda-forge/miniforge/releases/latest/download/Mambaforge-Linux-x86_64.sh
bash Mambaforge-Linux-x86_64.sh

# Follow prompts
```

**Verify installation:**
```bash
conda --version
# Should output: conda 23.x.x or similar
```

---

### Step 2: Create Cellpose 3 Environment

The CP3 environment is used **only for denoising**.

```bash
# Create environment from file
conda env create -f install/environments/environment-cp3.yml

# This takes 5-10 minutes
# Creates environment named: bfs2-cp3
```

**What gets installed:**
- Python 3.12 (not 3.13+: Cellpose 3 caps `numpy<2.1`, which has no cp313 wheel)
- Cellpose 3 (latest 3.x; the CP3 environment file in `install/environments/environment-cp3.yml` is the source of truth)
- PyTorch (for Cellpose)
- NumPy, SciPy, scikit-image
- bioio and plugins
- Basic I/O utilities

**Verify installation:**
```bash
conda activate bfs2-cp3

# Check Cellpose version (should be 3.x)
python -c "import cellpose; print(cellpose.__version__)"

# Check imports
python << EOF
from cellpose import models, denoise
import numpy as np
print("All imports successful!")
EOF
```

---

### Step 3: Create Main BFS2 Environment

The main environment for all operations except denoising.

**Option A: CPU-only (Most users)**

```bash
conda env create -f install/environments/environment-bfs2.yml

# This takes 10-15 minutes
# Creates environment named: bfs2
```

**Option B: GPU-enabled (If you have NVIDIA GPU)**

```bash
# First, verify GPU and CUDA
nvidia-smi  # Should show GPU info

# Create GPU environment
conda env create -f install/environments/environment-bfs2-gpu.yml

# This takes 10-15 minutes
# Creates environment named: bfs2-gpu
```

**Then, for either option, add Nellie (organelle segmentation):**

```bash
conda activate bfs2        # or bfs2-gpu
pip install --no-deps "nellie>=1.0.3"
```

Nellie is deliberately left out of the environment files: it declares
`napari[all]`, which pulls in GPL-3.0 PyQt6 and is incompatible with BFS2's
BSD-3-Clause licence. BFS2 only uses Nellie's headless modules, which never
import napari, and every dependency Nellie actually needs is already installed
by the environment — so `--no-deps` gives a complete, working install. Skip this
step if you don't use organelle/structure segmentation.

**What gets installed:**
- Python 3.13 (3.14 also supported)
- Cellpose 4.2.1.1+ (`cellpose>=4.2.1.1,<5` in `pyproject.toml`)
- Image I/O libraries (bioio + nd2/zarr/tiff plugins, plus pylibczirw for CZI).
  The GPL-3.0 `bioio-czi` plugin is **not** installed — see
  [Optional: Zeiss CZI plugin support](installation.md#optional-zeiss-czi-plugin-support)
  for the few cases that need it (a CZI on `gs://`/`az://`, or a `.czi` read
  directly by feature extraction, channel alignment or
  `run_pixel_offset_subtraction`).
- Streamlit (GUI)
- Napari (visualization)
- Tracking and feature extraction tools
- Testing and development tools

**Verify installation:**
```bash
conda activate bfs2  # or bfs2-gpu

# Check Cellpose version (should be 4.x)
python -c "import cellpose; print(cellpose.__version__)"
# Should output: 4.1.1 or higher

# Check GPU (if GPU environment)
python << EOF
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
EOF

# Check all imports
python << EOF
from BFS.preprocessing import crop, denoise, black_reference
from BFS.segmentation import segment
from BFS.tracking import track
from BFS.features import extract_features
import streamlit
import napari
print("All BFS2 imports successful!")
EOF
```

---

## Environment Management

### Activating Environments

**For denoising:**
```bash
conda activate bfs2-cp3
```

**For everything else:**
```bash
conda activate bfs2  # or bfs2-gpu
```

### Switching Environments

```bash
# Start in CP3 for denoising
conda activate bfs2-cp3
python -m BFS.preprocessing.denoise --params_csv params.csv

# Switch to main for rest of pipeline
conda activate bfs2
python -m BFS.segmentation.segment --params_csv params.csv
python -m BFS.tracking.track --params_csv params.csv

# Run GUI
streamlit run BFS.py
```

### Listing Environments

```bash
# Show all conda environments
conda env list

# Should show:
# bfs2-cp3        /path/to/conda/envs/bfs2-cp3
# bfs2            /path/to/conda/envs/bfs2
# bfs2-gpu        /path/to/conda/envs/bfs2-gpu  # if created
```

### Updating Environments

```bash
# Update CP3 environment
conda activate bfs2-cp3
conda env update -f install/environments/environment-cp3.yml --prune

# Update main environment
conda activate bfs2
conda env update -f install/environments/environment-bfs2.yml --prune
```

### Removing Environments

```bash
# Remove CP3 environment
conda env remove -n bfs2-cp3

# Remove main environment
conda env remove -n bfs2

# Remove GPU environment
conda env remove -n bfs2-gpu
```

---

## Verification

### Complete Verification Script

Save as `verify_setup.sh`:

```bash
#!/bin/bash

echo "=========================================="
echo "BFS2 Environment Verification"
echo "=========================================="

# Check CP3 environment
echo -e "\n1. Checking bfs2-cp3 environment..."
conda activate bfs2-cp3 2>/dev/null
if [ $? -eq 0 ]; then
    echo " bfs2-cp3 environment exists"

    python -c "import cellpose; assert cellpose.__version__.startswith('3.'), 'Wrong version'; print(f' Cellpose {cellpose.__version__}')" 2>/dev/null
    if [ $? -eq 0 ]; then
        echo " Cellpose 3 installed correctly"
    else
        echo " Cellpose 3 installation issue"
    fi
else
    echo " bfs2-cp3 environment not found"
fi

# Check main environment
echo -e "\n2. Checking bfs2 environment..."
conda activate bfs2 2>/dev/null
if [ $? -eq 0 ]; then
    echo " bfs2 environment exists"

    python -c "import cellpose; assert cellpose.__version__.startswith('4.'), 'Wrong version'; print(f' Cellpose {cellpose.__version__}')" 2>/dev/null
    if [ $? -eq 0 ]; then
        echo " Cellpose 4 installed correctly"
    else
        echo " Cellpose 4 installation issue"
    fi

    # Check GPU
    python -c "import torch; print(f' GPU available: {torch.cuda.is_available()}')" 2>/dev/null

    # Check BFS2 imports
    python -c "from BFS.preprocessing import crop; print(' BFS2 preprocessing imports')" 2>/dev/null
    python -c "import streamlit; print(' Streamlit installed')" 2>/dev/null
else
    echo " bfs2 environment not found"
fi

echo -e "\n=========================================="
echo "Verification complete!"
echo "=========================================="
```

Run it:
```bash
chmod +x verify_setup.sh
./verify_setup.sh
```

---

## Troubleshooting

### Environment Creation Fails

**Problem:** `ResolvePackageNotFound` or dependency conflicts

**Solution 1: Update conda**
```bash
conda update -n base conda
conda clean --all
```

**Solution 2: Use mamba (faster solver)**
```bash
conda install mamba -n base
mamba env create -f install/environments/environment-bfs2.yml
```

**Solution 3: Check internet connection**
```bash
# Test conda forge access
conda search numpy -c conda-forge
```

---

### Wrong Cellpose Version

**Problem:** CP4 installed in bfs2-cp3 or vice versa

**Solution: Remove and recreate**
```bash
# Remove problematic environment
conda env remove -n bfs2-cp3

# Recreate from file
conda env create -f install/environments/environment-cp3.yml

# Verify
conda activate bfs2-cp3
python -c "import cellpose; print(cellpose.__version__)"
```

---

### Import Errors

**Problem:** `ModuleNotFoundError: No module named 'BFS'`

**Solution:**
```bash
# Ensure in correct environment
conda activate bfs2

# Install BFS2 in editable mode
cd /path/to/BFS
uv pip install --system -e .

# Verify
python -c "from BFS.preprocessing import crop; print('OK')"
```

---

### GPU Not Detected

**Problem:** `torch.cuda.is_available()` returns `False`

**Solution 1: Check drivers**
```bash
nvidia-smi
# Should show GPU and CUDA version
```

**Solution 2: Reinstall PyTorch with CUDA**
```bash
conda activate bfs2-gpu

# Uninstall existing
pip uninstall torch torchvision

# Reinstall with CUDA 13.2 (default — R580+ drivers, Blackwell-optimized)
pip3 install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132

# Verify
python -c "import torch; print(torch.cuda.is_available())"
```

**Solution 3: Check driver / CUDA version compatibility**
```bash
# Check driver version (the toolkit ships with the wheel)
nvidia-smi --query-gpu=driver_version --format=csv,noheader

# Pick the wheel index based on driver major version:
# - R580+ → cu132 (default; full Blackwell perf for Cellpose 4)
pip3 install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu132
# - R570-R579 → cu130 (fallback)
pip3 install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
# - Older → upgrade the driver first; CUDA 12.x is no longer supported.
```

---

## Advanced Configuration

### Custom Environment Location

```bash
# Specify custom location
conda env create -f install/environments/environment-bfs2.yml -p /custom/path/BFS

# Activate with full path
conda activate /custom/path/BFS
```

### Minimal Installation (Core Only)

If you want minimal installation without GUI:

```bash
# Create base environment
conda create -n bfs2-minimal python=3.13 -y
conda activate bfs2-minimal

# Install only core dependencies
pip install numpy scipy pandas scikit-image
pip install bioio bioio-nd2 tifffile
pip install "cellpose>=4.2.1.1,<5"

# Verify
python -c "from BFS.preprocessing import crop; print('OK')"
```

### Adding Development Tools

```bash
conda activate bfs2

# Install development dependencies
uv pip install --system -r install/requirements/requirements-dev.txt

# Verify
pytest --version
black --version
ruff --version
```

---

## Environment File Reference

> The blocks below are illustrative. The authoritative environment files
> live under `install/environments/` and are regenerated by
> `scripts/sync_deps.py` from `pyproject.toml` — always use those for real
> installs.

### install/environments/environment-cp3.yml

```yaml
name: bfs2-cp3
channels:
  - conda-forge
  - defaults
dependencies:
  # 3.12, NOT 3.13+: Cellpose 3 caps numpy<2.1, and numpy 2.0.2 (the newest release under
  # that cap) ships no cp313 wheel, so 3.13+ forces a source build that fails on Windows.
  # Matches install/environments/environment-cp3.yml.
  - python=3.12
  # Same cap as the comment above and as environment-cp3.yml: Cellpose 3 requires <2.1.
  - numpy>=2.0,<2.1
  - pip
  - pip:
      - cellpose>=3.1,<4.0  # CP3 line for denoising
      - bioio>=3.2
```

### install/environments/environment-bfs2.yml

```yaml
name: bfs2
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.13
  - numpy>=2.4,<3
  - pip
  - pip:
      # torch is installed from the CPU wheel index, not the pytorch channel.
      - --extra-index-url https://download.pytorch.org/whl/cpu
      - cellpose>=4.2.1.1,<5
      - streamlit>=1.62
      # The pyside6 extra selects napari's LGPL Qt binding; plain `napari`
      # ships none, and napari[all]/napari[pyqt] would pull GPL-3.0 PyQt6.
      - napari[pyside6]>=0.9,<0.10
      - PySide6>=6.10,!=6.11.0,!=6.11.1,<6.12
```

### install/environments/environment-bfs2-gpu.yml

```yaml
name: bfs2-gpu
channels:
  - conda-forge
  - defaults
dependencies:
  - python=3.13
  - numpy>=2.4,<3
  - pip
  - pip:
      # torch/torchvision come from the CUDA 13.2 wheel index (R580+ drivers).
      # environment-bfs2-gpu-cu130.yml is the same file against cu130, for
      # R570-R579 drivers.
      - --extra-index-url https://download.pytorch.org/whl/cu132
      - cupy-cuda13x>=14.2,<15     # GPU acceleration (CUDA 13.x)
      - cellpose>=4.2.1.1,<5
      - streamlit>=1.62
      - napari[pyside6]>=0.9,<0.10
      - PySide6>=6.10,!=6.11.0,!=6.11.1,<6.12
```

---

## Best Practices

### DO:

 **Keep environments separate**
```bash
# Never install CP3 and CP4 in same environment!
```

 **Use environment files**
```bash
# Reproducible installations
conda env create -f install/environments/environment-bfs2.yml
```

 **Verify before running**
```bash
# Always check you're in correct environment
conda env list
which python
```

 **Update regularly**
```bash
# Keep environments up to date
conda env update -f install/environments/environment-bfs2.yml --prune
```

### DON'T:

 **Mix Cellpose versions**
```bash
# This will break!
pip install cellpose==3.0.11 cellpose==4.0.7
```

 **Forget to switch environments**
```bash
# Wrong environment for operation
conda activate bfs2-cp3
streamlit run BFS.py  # Won't work!
```

 **Modify environment files manually**
```bash
# Use conda/pip to manage dependencies
conda install new-package
# Then update environment file
```

---

## Quick Reference Card

```
┌──────────────────────────────────────────────────────────┐
│              BFS2 Environment Quick Reference            │
├──────────────────────────────────────────────────────────┤
│                                                          │
│  DENOISING (CP3)                                        │
│  ──────────────────────────────────────────────         │
│  conda activate bfs2-cp3                                │
│  python -m BFS.preprocessing.denoise --params params.csv│
│                                                          │
│  EVERYTHING ELSE (CP4)                                  │
│  ──────────────────────────────────────────────         │
│  conda activate bfs2  # or bfs2-gpu                     │
│  python -m BFS.segmentation.segment --params params.csv│
│  python -m BFS.tracking.track --params params.csv      │
│  streamlit run BFS.py                         │
│                                                          │
│  VERIFY SETUP                                           │
│  ──────────────────────────────────────────────         │
│  conda env list                                         │
│  conda activate bfs2-cp3                                │
│  python -c "import cellpose; print(cellpose.__version__)"│
│  # Should print: 3.1.x                                  │
│                                                          │
│  conda activate bfs2                                    │
│  python -c "import cellpose; print(cellpose.__version__)"│
│  # Should print: 4.x.x                                  │
│                                                          │
└──────────────────────────────────────────────────────────┘
```

---

## Next Steps

After successful environment setup:

1. **Test Installation:** [Quickstart Guide](quickstart.md)
2. **Run Tests:** [Testing Guide](testing/index.md)
3. **Start Processing:** Run Streamlit GUI

---

## Support

If you encounter issues:
- Check [Troubleshooting Guide](troubleshooting.md)
- Search [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- Ask in [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
