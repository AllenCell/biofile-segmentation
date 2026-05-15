# Installation Guide

Complete installation instructions for BFS2, including dual environment setup for Cellpose 3 and Cellpose 4.

## System Requirements

### Minimum Requirements
- **OS:** Windows 10/11 or Linux (Ubuntu 20.04+)
- **Python:** 3.12
- **RAM:** 32GB minimum
- **Disk Space:** 10GB for environments and dependencies

### Recommended Requirements
- **RAM:** 32GB (for large 3D datasets)
- **GPU:** NVIDIA GPU with 6GB+ VRAM (for GPU acceleration)
- **CUDA:** 13.1 drivers (for GPU support)
- **Disk Space:** 50GB+ (for data and outputs)

### GPU Requirements (Optional but Recommended)
- NVIDIA GPU with compute capability ≥ 6.0 (Pascal or newer)
- NVIDIA driver **595.71+** required for CUDA 13.1 (Blackwell/Ada/Hopper recommended)
  - Windows: [Download driver 595.71+](https://www.nvidia.com/en-us/drivers/details/265219/)
- CUDA 13.1 drivers installed
- At least 6GB VRAM (8GB+ recommended for large volumes)
- **NVComp 5.1.0** (optional, for postprocessing compression):
  - Windows: [Download NVComp 5.1.0](https://developer.nvidia.com/nvcomp-downloads?target_os=Windows&target_arch=x86_64&target_version=11&target_type=exe_local)

To check GPU compatibility:
```bash
nvidia-smi
```

---

## Installation Overview

BFS2 uses Cellpose 4 for segmentation and optionally Cellpose 3 for denoising. Because CP3 and CP4 have conflicting dependencies, denoising requires a **separate Python environment** that BFS2 calls as a subprocess.

```mermaid
graph LR
    A[BFS2 Installation] --> B[Environment 1: CP3]
    A --> C[Environment 2: Main]
    B --> D[Cellpose 3<br/>Denoising Only]
    C --> E[Cellpose 4<br/>Main Pipeline + GUI]

    style B fill:#FFE4B5
    style C fill:#90EE90
```

---

## Quick Install (Recommended): Install Scripts

The easiest way to install BFS2 is with the provided install scripts. **No Python, conda, or uv needs to be pre-installed** — the scripts download everything automatically.

### Windows
```powershell
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
.\install.bat
```

### Linux/WSL
```bash
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
chmod +x install.sh
./install.sh
```

The installer will:
1. Download and install `uv` (fast Python package manager)
2. Download Python (your choice of 3.12, 3.13, or 3.14)
3. Create `.venv` with all BFS2 dependencies (Cellpose 4, PyTorch, etc.)
4. Optionally create `.venv-cp3` for Cellpose 3 denoising
5. Configure GPU support if selected

See the project README for a step-by-step walkthrough with screenshots.

### Verify Installation

```bash
# Activate (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate (Linux/Mac)
source .venv/bin/activate

# Check BFS2 imports
python -c "from bfs2.preprocessing import crop, denoise; print('BFS2 imports successful')"

# Check Cellpose 4
python -c "import cellpose; print(f'Cellpose version: {cellpose.__version__}')"

# Check GPU (if GPU install)
python -c "import torch; print(f'GPU available: {torch.cuda.is_available()}')"
```

### Run Tests (Optional)

```bash
pytest -m "unit and not slow" -v
```

---

## Alternative: Conda Installation

For labs already standardized on conda/mamba. This installs the same core packages as the install scripts but through conda channels.

### Step 1: Install Conda/Mamba

If you don't have conda installed:

**Option A: Miniconda (Minimal)**
```bash
# Download and install from:
# https://docs.conda.io/en/latest/miniconda.html
```

**Option B: Mambaforge (Faster, Recommended)**
```bash
# Download and install from:
# https://github.com/conda-forge/miniforge#mambaforge
```

### Step 2: Clone Repository

```bash
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
```

### Step 3: Create Environments

**Main BFS2 environment (GPU-enabled):**
```bash
conda env create -f environment-bfs2-gpu.yml
conda activate bfs2-gpu
```

**OR Main BFS2 environment (CPU-only):**
```bash
conda env create -f environment-bfs2.yml
conda activate bfs2
```

**Cellpose 3 environment (for denoising):**
```bash
conda env create -f environment-cp3.yml
```

### Step 4: Verify Installation

```bash
# Activate main environment
conda activate bfs2

# Check BFS2 imports
python -c "from bfs2.preprocessing import crop, denoise; print('BFS2 imports successful')"

# Check Cellpose 4
python -c "import cellpose; print(f'Cellpose version: {cellpose.__version__}')"

# Check GPU (if using GPU environment)
python -c "import torch; print(f'GPU available: {torch.cuda.is_available()}')"
```

**Expected output:**
```
BFS2 imports successful
Cellpose version: 4.0.7
GPU available: True  # (if using GPU environment)
```

### Step 5: Run Tests (Optional)

```bash
# Quick test to verify setup
pytest -m "unit and not slow" -v
```

---

## Detailed Installation

### Method 1: Using Environment Files (Recommended)

This method uses the provided YAML files for reproducible installation.

#### 1.1 Main Environment (CPU)

```bash
# Create environment
conda env create -f environment-bfs2.yml

# Activate
conda activate bfs2

# Verify
python -c "import cellpose; print(cellpose.__version__)"
# Expected: 4.0.7 or higher
```

#### 1.2 Main Environment (GPU)

```bash
# Ensure CUDA 13.1 drivers are installed
nvidia-smi

# Create GPU environment
conda env create -f environment-bfs2-gpu.yml

# Activate
conda activate bfs2-gpu

# Verify GPU
python -c "import torch; print(torch.cuda.is_available())"
# Expected: True

python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"
# Expected: 1 (or number of GPUs)
```

#### 1.3 Cellpose 3 Environment

```bash
# Create CP3 environment
conda env create -f environment-cp3.yml

# Activate
conda activate bfs2-cp3

# Verify
python -c "import cellpose; print(cellpose.__version__)"
# Expected: 3.0.11
```

### Method 2: Manual Installation

If you need to customize the installation:

#### 2.1 Main Environment (Manual)

```bash
# Create base environment
conda create -n bfs2 python=3.12 -y
conda activate bfs2

# Install PyTorch (CPU)
conda install pytorch torchvision cpuonly -c pytorch

# OR PyTorch (GPU with CUDA 13.x)
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# Install uv for fast package management
pip install uv

# Install core dependencies
uv pip install --system -r requirements.txt

# Install GPU dependencies (if GPU environment)
uv pip install --system -r requirements-gpu.txt

# Install BFS2 in development mode
uv pip install --system -e .
```

#### 2.2 Cellpose 3 Environment (Manual)

```bash
# Create CP3 environment
conda create -n bfs2-cp3 python=3.12 -y
conda activate bfs2-cp3

# Install PyTorch
conda install pytorch torchvision -c pytorch

# Install uv for fast package management
pip install uv

# Install Cellpose 3 (exact version)
uv pip install --system cellpose==3.0.11

# Install minimal dependencies
uv pip install --system numpy scipy scikit-image tifffile bioio bioio-nd2 tqdm
```

---

## Development Installation

For contributing to BFS2:

```bash
# Clone repository
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS

# Create environment
conda env create -f environment-bfs2.yml
conda activate bfs2

# Install uv for fast package management
pip install uv

# Install development dependencies
uv pip install --system -r requirements-dev.txt

# Install BFS2 in editable mode
uv pip install --system -e .

# Verify development setup
pytest -m "unit and not slow"
black --check bfs2/
ruff check bfs2/
```

---

## Platform-Specific Instructions

### Windows

**Prerequisites:**
- Visual Studio Build Tools (for some dependencies)
- CUDA 13.1 drivers (for GPU support) — [Download NVIDIA driver 595.71+](https://www.nvidia.com/en-us/drivers/details/265219/)
- **NVComp 5.1.0** (optional, for postprocessing compression) — [Download for Windows](https://developer.nvidia.com/nvcomp-downloads?target_os=Windows&target_arch=x86_64&target_version=11&target_type=exe_local)

```bash
# Use Anaconda Prompt or PowerShell

# Create environments
conda env create -f environment-bfs2.yml
conda env create -f environment-cp3.yml

# Activate
conda activate bfs2
```

**Common Issues:**
- Long path errors: Enable long paths in Windows settings
- Permission errors: Run Anaconda Prompt as Administrator
- CUDA not found: Ensure CUDA_PATH environment variable is set

### macOS

**Prerequisites:**
- Xcode Command Line Tools
- Note: GPU support not available on macOS (no NVIDIA GPUs)

```bash
# Install Xcode tools
xcode-select --install

# Create CPU environment only
conda env create -f environment-bfs2.yml
conda env create -f environment-cp3.yml

# Activate
conda activate bfs2
```

**Common Issues:**
- SSL certificate errors: `conda config --set ssl_verify false`
- Qt platform errors: `pip install pyqt5`

### Linux (Ubuntu/Debian)

**Prerequisites:**
```bash
# Update system
sudo apt-get update

# Install build essentials
sudo apt-get install build-essential

# Install CUDA (for GPU support)
# Follow NVIDIA CUDA installation guide for your distribution
```

**Installation:**
```bash
# Create environments
conda env create -f environment-bfs2-gpu.yml
conda env create -f environment-cp3.yml

# Activate
conda activate bfs2-gpu
```

**Common Issues:**
- CUDA library errors: Check LD_LIBRARY_PATH includes CUDA libs
- Display errors: Set `export QT_QPA_PLATFORM=offscreen` for headless servers

---

## Verification and Testing

### Basic Verification

```bash
# Activate main environment
conda activate bfs2

# Test imports
python << EOF
from bfs2.preprocessing import crop, denoise, black_reference, z_attenuation
from bfs2.segmentation import segment
from bfs2.tracking import track
from bfs2.features import extract_features
print("All imports successful!")
EOF
```

### Run Test Suite

```bash
# Quick tests (2-3 minutes)
pytest -m "unit and not slow"

# Full tests (5-10 minutes)
pytest

# With coverage
pytest --cov=bfs2 --cov-report=html
```

### Test GPU Setup

```bash
# Activate GPU environment
conda activate bfs2-gpu

# Test PyTorch GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device: {torch.cuda.get_device_name(0)}')"

# Test CuPy GPU
python -c "import cupy as cp; x = cp.array([1, 2, 3]); print(f'CuPy array on GPU: {x.device}')"

# Test Cellpose GPU
python -c "from cellpose import core; print(f'Cellpose GPU enabled: {core.use_gpu()}')"
```

### Test Dual Environment Setup

```bash
# Test CP3 environment
conda activate bfs2-cp3
python -c "import cellpose; assert cellpose.__version__.startswith('3.'), 'Wrong Cellpose version!'; print('CP3 environment OK')"

# Test main environment
conda activate bfs2
python -c "import cellpose; assert cellpose.__version__.startswith('4.'), 'Wrong Cellpose version!'; print('BFS2 environment OK')"
```

---

## Troubleshooting

### Environment Creation Fails

**Error:** `ResolvePackageNotFound` or dependency conflicts

**Solution:**
```bash
# Clear conda cache
conda clean --all

# Update conda
conda update -n base conda

# Try with mamba (faster solver)
conda install mamba -n base
mamba env create -f environment-bfs2.yml
```

### Import Errors

**Error:** `ModuleNotFoundError: No module named 'bfs2'`

**Solution:**
```bash
# Ensure you're in the correct environment
conda activate bfs2

# Install in editable mode
uv pip install --system -e .
```

### GPU Not Detected

**Error:** `torch.cuda.is_available()` returns `False`

**Solution:**
```bash
# Check NVIDIA drivers
nvidia-smi

# Check CUDA version
nvcc --version

# Reinstall PyTorch with correct CUDA version
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

### Cellpose Version Conflicts

**Error:** Both CP3 and CP4 installed in same environment

**Solution:**
```bash
# DO NOT try to install both versions in one environment!
# Use separate environments:

# For denoising (CP3)
conda activate bfs2-cp3

# For main pipeline (CP4)
conda activate bfs2
```

### Out of Memory Errors

**Error:** CUDA out of memory during processing

**Solution:**
```python
# Reduce batch size in parameters
seg_workers = 2  # Instead of 6

# Process smaller volumes
# Or use CPU mode (slower but uses system RAM)
```

For more troubleshooting, see [troubleshooting.md](troubleshooting.md).

---

## Next Steps

After installation:

1. **Quick Start:** Follow [quickstart.md](quickstart.md) to run your first analysis
2. **Parameter Guide:** Read [BFS2_Parameter_Guide.md](BFS2_Parameter_Guide.md)
3. **Testing:** See [testing/running-tests.md](testing/running-tests.md)
4. **GUI Tutorial:** Launch Streamlit interface with `streamlit run BFS.py`

---

## Updating BFS2

To update to the latest version:

```bash
# Activate environment
conda activate bfs2

# Pull latest code
git pull origin main

# Update dependencies
conda env update -f environment-bfs2.yml --prune

# Reinstall BFS2
uv pip install --system -e .

# Run tests to verify
pytest -m "unit and not slow"
```

---

## Uninstalling

To completely remove BFS2:

```bash
# Remove environments
conda env remove -n bfs2
conda env remove -n bfs2-gpu
conda env remove -n bfs2-cp3

# Remove repository
rm -rf BFS/

# Clean conda cache
conda clean --all
```

---

## Support

If you encounter issues:
- Check [troubleshooting.md](troubleshooting.md)
- Search [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- Ask in [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
- Contact the development team
