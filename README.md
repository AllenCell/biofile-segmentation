# BFS2: Bioimage Feature Suite 2

[![Tests](https://github.com/AllenCell/biofile-segmentation/workflows/Tests/badge.svg)](https://github.com/AllenCell/biofile-segmentation/actions)
[![Coverage](https://codecov.io/gh/AllenCell/biofile-segmentation/branch/main/graph/badge.svg)](https://codecov.io/gh/AllenCell/biofile-segmentation)
[![Documentation](https://github.com/AllenCell/biofile-segmentation/workflows/Deploy%20Documentation/badge.svg)](https://allencell.github.io/biofile-segmentation/)
[![Python](https://img.shields.io/badge/python-3.12--3.14-blue)](https://www.python.org)
[![License](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)

**BFS2** is a comprehensive pipeline for 3D bioimage analysis, specializing in nuclei and cell segmentation, tracking, and feature extraction from microscopy data.

---

##  Key Features

-  **Advanced Segmentation**: Cellpose 4 integration for state-of-the-art 3D nuclei segmentation
-  **Intelligent Denoising**: Cellpose 3 denoising in isolated environment for optimal results
-  **GPU-Accelerated Processing**: CUDA-optimized tracking and feature extraction
-  **Dual Interface**: Streamlit GUI for interactive use + Python API for automation
-  **Comprehensive Tracking**: Nucleus tracking with mitosis detection and gap closing
-  **Rich Feature Extraction**: 50+ morphological, intensity, and texture features
-  **Multi-Format Support**: ND2, CZI, OME-TIFF, and standard TIFF files
-  **Scalable**: Batch processing with parallel execution support
-  **Well-Documented**: 150+ parameters with detailed guides and examples
-  **Thoroughly Tested**: 151 tests with 92% coverage

---

##  Quick Start

### First-Time Installation

The installer will automatically download Python and all required packages. No programming experience required!

#### Prerequisites
- **Git** must be installed ([Download Git](https://git-scm.com/downloads))
- **Windows**: Install "Git for Windows" which includes Git Bash
- **Linux**: Install via `sudo apt install git` (Ubuntu/Debian) or `sudo yum install git` (CentOS/RHEL)

---

#### Windows Installation (Step-by-Step)

**Step 1: Open Git Bash**
- Search for **"Git Bash"** in the Start menu and open it
- (Alternatively, right-click in a folder and select "Git Bash Here")

**Step 2: Choose where to install and clone the repository**
```bash
cd /c/Users/YourName
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
git checkout refactor/unified-architecture-v1
```
*Replace `YourName` with your Windows username*

**Step 3: Open PowerShell in the BFS folder**
- Close Git Bash
- Open **File Explorer** and navigate to the BFS folder you just cloned
- Hold `Shift` and right-click in the folder, then select **"Open PowerShell window here"**
- Or open PowerShell and type:
```powershell
cd C:\Users\YourName\BFS
```

**Step 4: Run the installer**
```powershell
.\install.bat
```

> **If you get a "scripts disabled" error:** Windows may block PowerShell scripts by default. Use `install.bat` instead (shown above), or run this command first:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Then try `.\install.ps1` again.

**Step 5: Follow the prompts**
- Select Python version (press `2` for recommended, then Enter)
- Select GPU support (press `1` for GPU, `2` for CPU-only, then Enter)
- Wait for installation to complete (5-10 minutes)

**Step 6: Launch BFS2**
```powershell
.\.venv\Scripts\Activate.ps1
bfs-ui
```
A browser window will open with the BFS2 interface.

---

#### Linux/WSL Installation (Step-by-Step)

**Step 1: Open a Terminal**
- Press `Ctrl + Alt + T` or search for "Terminal" in applications

**Step 2: Choose where to install and clone the repository**
```bash
cd ~
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
git checkout refactor/unified-architecture-v1
```
*This will create a BFS folder in your home directory*

**Step 3: Make the installer executable**
```bash
chmod +x install.sh
```

**Step 4: Run the installer**
```bash
./install.sh
```

**Step 5: Follow the prompts**
- Select Python version (press `2` for recommended, then Enter)
- Select GPU support (press `1` for GPU, `2` for CPU-only, then Enter)
- Wait for installation to complete (5-10 minutes)

**Step 6: Launch BFS2**
```bash
source .venv/bin/activate
bfs-ui
```
A browser window will open with the BFS2 interface.

---

### Launching BFS2 (After Installation)

Once installed, you only need these commands to start BFS2 each time:

#### Windows
Open **Command Prompt** or **PowerShell** and run:
```cmd
cd C:\Users\YourName\BFS
.venv\Scripts\activate.bat
bfs-ui
```
*Replace `YourName` with your Windows username*

> **PowerShell users:** If activation fails, use `.\.venv\Scripts\Activate.ps1` instead, or run Command Prompt (`cmd`).

#### Linux/WSL
Open a Terminal and run:
```bash
cd ~/BFS
source .venv/bin/activate
bfs-ui
```

> **Tip:** Your browser will open automatically at http://localhost:8501. If it doesn't open, copy this URL into your browser.

---

### Updating BFS2

To get the latest version:

#### Windows (Git Bash)
```bash
cd /c/Users/YourName/BFS
git pull origin refactor/unified-architecture-v1
```
Then run the installer again if dependencies changed.

#### Linux/WSL
```bash
cd ~/BFS
git pull origin refactor/unified-architecture-v1
```
Then run the installer again if dependencies changed.

> **Note:** This project is currently on the `refactor/unified-architecture-v1` branch. Once merged to `main`, you can use `git pull` without specifying the branch.

---

### Installation Options

For advanced users or automated deployments:

| Option | Windows | Linux | Description |
|--------|---------|-------|-------------|
| Specific Python | `.\install.ps1 -PythonVersion 3.13` | `./install.sh --python 3.13` | Choose Python version |
| CPU only | `.\install.ps1 -NoGpu` | `./install.sh --no-gpu` | Skip GPU support |
| Non-interactive | `.\install.ps1 -NoPrompt` | `./install.sh --no-prompt` | Use defaults (CI/CD) |
| With dev tools | `.\install.ps1 -Dev` | `./install.sh --dev` | Include testing tools |

See [DEPLOY.md](DEPLOY.md) for full deployment options including CI/CD integration.

---

### Which Installation Method Should I Use?

BFS2 offers three installation paths. **Most users should use the install scripts** (described above). The alternatives below are for specific situations:

| Method | Prerequisites | Creates CP3 env? | Best For |
|--------|--------------|-------------------|----------|
| **Install scripts** (above) | Git only | Yes (optional) | Everyone — fresh machines, no Python needed |
| **Manual UV** (below) | `uv` installed | Manual step | Developers who want fine-grained control |
| **Conda** (below) | conda/mamba | Manual step | Labs already standardized on conda |

All three methods install the same core dependencies (Cellpose 4, PyTorch, numpy, scipy, etc.) from the same `pyproject.toml` source. The install scripts simply automate what the manual methods do by hand.

> **Denoising (Cellpose 3) note:** BFS2 uses a separate Python environment for Cellpose 3 denoising because CP3 and CP4 have conflicting dependencies. The install scripts handle this automatically (creating `.venv-cp3`). For the manual methods, you must create the CP3 environment yourself — see [Cellpose 3 Environment Setup](#cellpose-3-environment-for-denoising) below.

---

### Alternative: Manual UV Installation

[UV](https://docs.astral.sh/uv/) is the fast Python package manager that the install scripts use internally. Use this method if you want manual control over the process.

**Prerequisites:**
- Git
- CUDA 13.x drivers (for GPU support)

**Step 1: Install UV**
```bash
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Linux/Mac
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Step 2: Clone the repository**
```bash
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
```

**Step 3: Create virtual environment**

UV can download Python automatically — no conda or system Python required:

```bash
# Let uv download Python 3.13 (recommended, works on any machine)
uv venv .venv --python 3.13

# Or use an existing Python if you have one
uv venv .venv --python /path/to/your/python3.12
```

> **Note:** Do NOT name the venv `bfs2` — it would shadow the `bfs2/` package directory.

**Step 4: Activate the environment**
```bash
# Windows CMD
.venv\Scripts\activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux/Mac
source .venv/bin/activate
```

**Step 5: Install all packages**
```bash
uv pip install -r requirements-uv.txt --index-strategy unsafe-best-match
uv pip install -e .
```

**Step 6: Launch BFS2**
```bash
bfs-ui
```

---

### Alternative: Conda Installation

For labs already using conda/mamba:

```bash
# Main environment (GPU)
conda env create -f environment-bfs2-gpu.yml
conda activate bfs2

# Or CPU-only
conda env create -f environment-bfs2.yml
conda activate bfs2

# Launch
streamlit run BFS.py
```

---

### Cellpose 3 Environment (for Denoising)

Denoising requires Cellpose 3 in a **separate** environment (CP3 and CP4 have conflicting dependencies). If you used the install scripts, this was handled automatically. For manual installs:

**With UV:**
```bash
uv venv .venv-cp3 --python 3.13
# Windows: .venv-cp3\Scripts\activate  |  Linux: source .venv-cp3/bin/activate
uv pip install "cellpose>=3.0,<4.0" numpy scipy scikit-image tifffile bioio bioio-nd2 tqdm torch
```

**With Conda:**
```bash
conda env create -f environment-cp3.yml
```

After creating the CP3 environment, update `bfs2/config/processing_parameters.csv` with the path to the CP3 Python executable so BFS2 can call it as a subprocess.

 **See [Installation Guide](docs/installation.md) for detailed setup instructions**

### Quick Python API Example

```python
from bfs2.preprocessing import denoise_cp3
from bfs2.segmentation import segment_nuclei_3d
from bfs2.tracking import NucleusTracker

# Denoise raw data (uses CP3 environment)
denoise_cp3(
    raw_path="data/experiment.nd2",
    output_dir="output/denoised",
    params={"denoise_channels": "0,1"}
)

# Segment nuclei (uses CP4)
segment_nuclei_3d(
    input_dir="output/denoised",
    output_dir="output/segmentation",
    model_path="models/nuclei_model.pth"
)

# Track nuclei over time
tracker = NucleusTracker()
tracks = tracker.track(
    masks_dir="output/segmentation",
    method="hybrid"
)
```

---

##  System Requirements

### Minimum Requirements
- **OS**: Windows 10+, Ubuntu 20.04+, or macOS 11+
- **Python**: 3.12 - 3.14 (installer downloads automatically)
- **RAM**: 32GB recommended for large datasets
- **Storage**: 10GB+ for software and models

### Supported Python Versions
| Version | Status | Notes |
|---------|--------|-------|
| 3.12 | Stable | Maximum compatibility |
| 3.13 | Recommended | Best balance of features and stability |
| 3.14 | Supported | Latest Python features |
| 3.14t | Experimental | Free-threading (GIL disabled) |

### GPU Requirements (Recommended)
- **GPU**: NVIDIA GPU with 6GB+ VRAM (compute capability >= 6.0)
- **CUDA**: 12.x or 13.x
- **Drivers**: Latest NVIDIA drivers

### No Pre-installed Python Required
The installer uses `uv` which automatically downloads and manages Python versions.

---

##  Features Overview

### Preprocessing Pipeline

**Denoising** (Cellpose 3)
- Dynamic or constant intensity rescaling
- Multi-channel support
- Parallel processing across timepoints

**Black Reference Subtraction**
- Auto-detection of dark frame files
- Camera-specific noise removal
- Multi-channel support

**Z-Attenuation Correction**
- Depth-dependent signal recovery
- Photobleaching correction
- GPU-accelerated computation

**Test Cropping**
- Fast iteration during development
- XY-only or full 3D cropping
- ROI-based region selection

### Segmentation

**Cellpose 4 Integration**
- 2D stitched and 3D flow methods
- Custom model support
- ROI detection with temporal smoothing
- Merged nuclei detection and re-segmentation
- Multi-colony (multi-ROI) support

**Advanced Features**
- Percentile-based normalization
- 3D anisotropy handling
- Object filtering by size and Z-span
- Async I/O for performance

### Tracking

**Multi-Method Tracking**
- Overlap-based tracking
- Hungarian algorithm matching
- Hybrid approach (recommended)

**Advanced Capabilities**
- Mitosis detection
- Gap closing (missing detections)
- Track length filtering
- Cost function customization

**Visualization**
- Track lineage graphs
- Temporal color coding
- Export to CSV, JSON, and Pickle

### Feature Extraction

**50+ Measurements per Nucleus**
- Morphology: volume, surface area, sphericity, elongation
- Intensity: mean, median, std, percentiles (per channel)
- Texture: Haralick features, contrast, correlation
- Position: centroid (X, Y, Z)
- Track properties: track ID, parent/children

**CellProfiler Measurements (cp_measure)**
- Full integration with cp_measure package
- Type 1: Intensity, Size/Shape, Texture, Granularity, Radial Distribution, Zernike
- Type 2: Colocalization (Pearson, Manders, Costes, RWC)
- Type 3: Multi-mask (Neighbors, Overlap)

**GPU Acceleration**
- CuPy 13.x with CUDA 12.x optimized measurements
- Custom CUDA kernels for GLCM texture computation
- 5-50x speedup on texture, granularity, and colocalization
- Enable via "GPU Acceleration" checkbox in GUI

---

##  Documentation

- **[Full Documentation](https://allencell.github.io/biofile-segmentation/)** - Complete guides and API reference
- **[Parameter Guide](docs/BFS2_Parameter_Guide.md)** - All 150+ parameters explained
- **[Installation Guide](docs/installation.md)** - Detailed setup for all platforms
- **[Quick Start Tutorial](docs/quickstart.md)** - 5-minute walkthrough
- **[Testing Guide](TESTING.md)** - For contributors and developers
- **[Environment Setup](docs/environment-setup.md)** - Dual environment configuration

---

##  Usage

### Streamlit GUI

```bash
conda activate bfs2
streamlit run BFS.py
```

**Features:**
- Interactive parameter configuration
- Real-time processing feedback
- Napari visualization integration
- Parameter presets and CSV import/export

### Python API

```python
from bfs2.workflows import full_pipeline

# Run complete pipeline
results = full_pipeline(
    raw_path="data/experiment.nd2",
    output_root="output/",
    params_csv="parameters.csv"
)
```

### Command-Line Interface

BFS 2.0 supports headless command-line execution for automated batch processing:

```bash
# Run full pipeline from CSV configurations
python BFS_cli.py configs/processing_parameters.csv data/dataset_paths.csv

# With custom log file
python BFS_cli.py params.csv paths.csv --log-file my_pipeline.log
```

See [CLI_README.md](CLI_README.md) for detailed CLI documentation.

---

##  Example Workflows

### Basic Segmentation

```python
from bfs2.segmentation import segment_nuclei_3d

segment_nuclei_3d(
    input_dir="denoised_images/",
    output_dir="segmentation/",
    model_path="models/nuclei_model.pth",
    params={
        "seg_method": "2d_stitched",
        "seg_workers": 6,
        "seg_roi_enable": True
    }
)
```

### Batch Processing from CSV

```python
import pandas as pd
from bfs2.preprocessing import denoise_batch_from_csv

# Load dataset paths
dataset_paths = pd.read_csv("datasets.csv")

# Batch denoise
denoise_batch_from_csv(
    dataset_paths=dataset_paths,
    output_base_dir="batch_output/denoised",
    params={"denoise_channels": "0"}
)
```

### Complete Pipeline with Tracking

```python
from bfs2.workflows import run_full_analysis

# End-to-end analysis
results = run_full_analysis(
    raw_path="experiment.nd2",
    output_root="analysis/",
    denoise_enabled=True,
    segment_enabled=True,
    track_enabled=True,
    features_enabled=True,
    params_csv="my_params.csv"
)

print(f"Analyzed {results['num_tracks']} nuclei across {results['num_timepoints']} timepoints")
```

---

##  Project Structure

```
bfs2_refactor/
├── bfs2/                      # Main package
│   ├── config/               # Configuration management
│   ├── features/             # Feature extraction
│   ├── io/                   # File I/O utilities
│   ├── preprocessing/        # Denoise, black ref, z-atten
│   ├── segmentation/         # Cellpose 4 wrappers
│   ├── tracking/             # Nucleus tracking
│   ├── utils/                # Helper functions
│   ├── visualization/        # Napari integration
│   └── workflows/            # End-to-end pipelines
├── tests/                     # Test suite (151 tests)
├── docs/                      # MkDocs documentation
├── scripts/                   # Utility scripts
├── .github/workflows/         # CI/CD pipelines
├── BFS.py                    # GUI entry point
├── environment-cp3.yml       # Cellpose 3 environment
├── environment-bfs2.yml      # BFS2 main environment
├── environment-bfs2-gpu.yml  # BFS2 with GPU support
└── pyproject.toml            # Package configuration
```

---

##  Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

**Quick Contribution Workflow:**
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make your changes with tests
4. Run tests: `pytest tests/ --cov=bfs2`
5. Submit a pull request

**Development Setup:**
```bash
# Clone repository
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS

# Run installer with dev dependencies
./install.sh --dev              # Linux/WSL
# or
.\install.ps1 -Dev              # Windows

# Activate environment
source .venv/bin/activate       # Linux/WSL
# or
.\.venv\Scripts\Activate.ps1    # Windows

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/ -v
```

---

## Claude Code Development Setup

This project uses **Claude Code CLI** for AI-assisted development with custom slash commands that ensure consistent quality across all machines and contributors.

### What's Version Controlled

All Claude Code configuration is checked into git:

```
.claude/
├── commands/               # Slash commands (version controlled)
│   ├── verify.md          # /verify - tests, linting, type checking
│   ├── verify-app.md      # /verify-app - runtime app testing
│   ├── simplify.md        # /simplify - code cleanup
│   ├── commit-push-pr.md  # /commit-push-pr - git workflow
│   ├── audit-deadcode.md  # /audit-deadcode - find unused code
│   └── repo-hygiene.md    # /repo-hygiene - codebase sweep
├── hooks/                  # Auto-formatting hooks
│   └── auto_format.py     # Runs ruff format after edits
├── settings.json          # Team settings (permissions, hooks)
├── settings.local.json    # Personal overrides (gitignored)
└── WORKFLOW.md            # Detailed workflow documentation
```

### Installing Claude Code CLI

**Step 1: Install Claude Code**
```bash
# npm (recommended)
npm install -g @anthropic-ai/claude-code

# or yarn
yarn global add @anthropic-ai/claude-code

# or pnpm
pnpm add -g @anthropic-ai/claude-code
```

**Step 2: Authenticate**
```bash
claude login
```

**Step 3: Clone the repository (if not already done)**
```bash
git clone https://github.com/AllenCell/biofile-segmentation.git
cd BFS
```

**Step 4: Verify setup**
```bash
# Start Claude Code in the project directory
claude

# Test that slash commands work
/verify
```

That's it! All slash commands, permissions, and hooks are automatically loaded from `.claude/` in the repository.

### Available Slash Commands

| Command | Purpose | When to Use |
|---------|---------|-------------|
| `/verify` | Run tests, linting, type checking | Before every commit |
| `/verify-app` | Actually use the Streamlit app | After UI/state changes |
| `/simplify` | Clean up and refactor code | After feature complete |
| `/commit-push-pr` | Commit and create/update PR | When ready to submit |
| `/audit-deadcode` | Find unused code (4-phase workflow) | Before refactors, quarterly |
| `/repo-hygiene` | Sweep for redundant code | Quarterly maintenance |

### Standard Development Workflow

Every commit and PR should go through the same process:

```bash
# 1. Make your changes
# 2. Verify everything works
/verify

# 3. If you changed UI/Streamlit code
/verify-app

# 4. Clean up if needed
/simplify
/verify  # Re-verify after simplification

# 5. Commit and create PR
/commit-push-pr
```

### Syncing Between Machines

Since all configuration is in git, syncing is automatic:

```bash
# On your other machine
cd BFS
git pull origin main  # or your feature branch

# Start Claude Code - commands are ready
claude
```

**Personal settings** (in `.claude/settings.local.json`) are gitignored and won't sync. This is intentional - use this file for machine-specific paths or personal preferences.

### Workflow Documentation

See **[.claude/WORKFLOW.md](.claude/WORKFLOW.md)** for:
- Detailed command descriptions
- Recommended workflows for different scenarios
- Decision tree for which command to use
- Command dependency diagrams
- Common mistakes to avoid

### Pre-Configured Permissions

Team-shared permissions in `.claude/settings.json` allow common safe commands without prompts:
- `pytest`, `ruff`, `mypy` - Testing and linting
- `git add/commit/push` - Version control
- `streamlit run` - App testing
- All slash commands

You won't be prompted for these operations, ensuring consistent workflow across all machines.

### Auto-Formatting Hook

A PostToolUse hook automatically runs `ruff format` after Claude edits Python files. This ensures:
- Consistent formatting without manual intervention
- No CI failures due to formatting issues
- Team consistency across all contributors

---

##  Testing

BFS2 has comprehensive test coverage:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=bfs2 --cov-report=html

# Run specific test types
pytest -m unit          # Fast unit tests
pytest -m integration   # Integration tests
pytest -m gui           # GUI tests
```

**Test Statistics:**
- **Total Tests**: 151
- **Coverage**: 92%
- **Test Types**: Unit, Integration, GUI (AppTest + Selenium)
- **CI/CD**: Multi-OS (Ubuntu, Windows, macOS), Python 3.12-3.14

See [TESTING.md](TESTING.md) for detailed testing documentation.

---

##  Citation

If you use BFS2 in your research, please cite:

```bibtex
@software{bfs2_2025,
  author = {Thirstrup, Derek},
  title = {BFS2: Bioimage Feature Suite 2},
  year = {2025},
  url = {https://github.com/AllenCell/biofile-segmentation}
}
```

**Cellpose Citations:**

This software uses Cellpose 3 and 4. Please cite:

- Cellpose 3 (denoising): Pachitariu & Stringer (2022) Nature Methods
- Cellpose 4 (segmentation): Latest Cellpose version

---

##  License

BFS2 is licensed under the **BSD 3-Clause License**. See [LICENSE](LICENSE) for details.

**Dependencies:**
- Cellpose: BSD 3-Clause License
- NumPy, SciPy, pandas: BSD licenses
- Streamlit: Apache 2.0 License

---

## Support

- **Issues**: [GitHub Issues](https://github.com/AllenCell/biofile-segmentation/issues)
- **Discussions**: [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)
- **Documentation**: [Full Docs](https://allencell.github.io/biofile-segmentation/)

---

## Troubleshooting

### Napari OME-Zarr Viewing Issues

If you experience issues viewing OME-Zarr files in napari with the `napari-ome-zarr` plugin:

**Black images or IndexError when switching to 3D view:**
- Go to napari **Settings** (gear icon) → **Experimental** → Enable **"Render Images Asynchronously"**
- This resolves a known napari bug with 2D/3D view switching for chunked data

**Images appear black with all pixel values showing 0:**
- This was caused by a `dimension_separator` mismatch between zarr writers and ome-zarr reader
- Fixed in BFS2 v2.0.0+ - regenerate your zarr files if they were created with an older version

---

##  Acknowledgments

- **Cellpose Team**: For the excellent segmentation and denoising models
- **Napari Team**: For the powerful visualization framework
- **Streamlit**: For the intuitive GUI framework
- **Allen Institute for Cell Science**: Original BFS v1 development
- **Contributors**: All contributors to this project

---

##  Roadmap

### Current Version (v2.0.0)
- Complete refactored architecture
- Dual environment support (CP3 + CP4)
- Comprehensive testing (92% coverage)
- Full documentation
- CLI interface for headless batch processing
- OME-Zarr support (S3 and HTTPS URLs)
- Image preview in GUI (single path and CSV modes)
- Debug output options for preprocessed crops and segmentation masks
- Pre-loaded model support for efficient batch processing
- Improved preprocessing pipeline (apply before ROI crop to avoid edge artifacts)
- Faster raw extraction with zstd compression and ProcessPoolExecutor
- ROI minimum component size filtering

### Planned Features (v2.1.0)
- PyPI publishing
- Docker containers
- Cloud processing integration

### Future Enhancements (v2.2.0+)
- Multi-object segmentation (nuclei + cytoplasm)
- Advanced visualization (3D rendering)
- Machine learning model training UI
- Integration with OMERO

---

<!-- Screenshots section: uncomment when images are added to docs/images/
##  Screenshots

### Streamlit GUI
![Streamlit Interface](docs/images/streamlit_gui.png)
*Interactive parameter configuration and pipeline execution*

### Napari Visualization
![Napari Viewer](docs/images/napari_viewer.png)
*3D segmentation and tracking visualization*

### Results Dashboard
![Results Dashboard](docs/images/results_dashboard.png)
*Feature extraction and analysis results*
-->

---

**Ready to get started?** → [Installation Guide](docs/installation.md)

**Questions?** → [GitHub Discussions](https://github.com/AllenCell/biofile-segmentation/discussions)

**Found a bug?** → [Report an Issue](https://github.com/AllenCell/biofile-segmentation/issues/new/choose)
