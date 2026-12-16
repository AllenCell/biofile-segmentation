# BFS2 Deployment Guide

Quick deployment instructions for installing BFS2 on a new workstation.

## Prerequisites

- NVIDIA GPU with CUDA 13.x drivers (for GPU acceleration)
- Git (to clone/copy the repository)
- Internet connection (uv will download Python automatically)

**Note:** You do NOT need Python pre-installed. The installer uses `uv` which will automatically download and install the selected Python version.

## Quick Install (Interactive)

Simply run the installer and follow the interactive prompts to select your Python version and GPU configuration.

### Windows (PowerShell)

```powershell
# Navigate to BFS2 directory
cd C:\path\to\BFS

# Run interactive installer
.\install\install.ps1
```

### Windows (CMD)

```cmd
cd C:\path\to\BFS
install/install.bat
```

### Linux / WSL

```bash
# Navigate to BFS2 directory
cd /path/to/BFS

# Make script executable (first time only)
chmod +x install/install.sh

# Run interactive installer
./install/install.sh
```

## Interactive Dialogs

When you run the installer without arguments, you'll see interactive dialogs:

### Python Version Selection
```
╔══════════════════════════════════════════════════════════════╗
║           Select Python Version for BFS2                     ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  1) Python 3.13    - Current stable (recommended, CI tested)║
║  2) Python 3.14    - Latest features                        ║
║  3) Python 3.14t   - Free-threading (experimental)          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝

Enter your choice [1-3] (default: 1):
```

### GPU Configuration
```
╔══════════════════════════════════════════════════════════════╗
║              GPU Support Configuration                       ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  1) Install with GPU support (requires NVIDIA CUDA)         ║
║  2) Install CPU-only (no GPU acceleration)                  ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝

Enter your choice [1-2] (default: 1):
```

## Python Version Options

| Version | Description | Use Case |
|---------|-------------|----------|
| **3.13** | Current stable (recommended, only version CI tests) | Best balance of features and stability |
| **3.14** | Latest features | Access to newest Python features |
| **3.14t** | Free-threading (experimental) | Multi-threaded performance, experimental |

> Python 3.12 is no longer supported (`pyproject.toml` requires `>=3.13`).

### Free-Threading Python (3.14t)

Python 3.14t is a special build with the Global Interpreter Lock (GIL) disabled, allowing true multi-threaded parallelism. This can significantly improve performance for CPU-bound parallel operations.

**Caveats:**
- Experimental feature - some packages may not be compatible
- Requires packages compiled for free-threading
- Best for advanced users willing to troubleshoot compatibility issues

## Non-Interactive Installation

For automated deployments or CI/CD pipelines, use command-line arguments:

### Windows (PowerShell)

```powershell
# Specific Python version
.\install\install.ps1 -PythonVersion 3.13

# Free-threading Python
.\install\install.ps1 -PythonVersion 3.14t

# CPU-only installation
.\install\install.ps1 -NoGpu

# Full non-interactive (uses defaults: Python 3.13, GPU enabled)
.\install\install.ps1 -NoPrompt

# Development installation
.\install\install.ps1 -Dev -PythonVersion 3.13
```

### Windows (CMD)

```cmd
:: Specific Python version
install/install.bat --python 3.13

:: Free-threading Python
install/install.bat --python 3.14t

:: CPU-only
install/install.bat --no-gpu

:: Non-interactive with defaults
install/install.bat --no-prompt

:: Development installation
install/install.bat --dev --python 3.13
```

### Linux / WSL

```bash
# Specific Python version
./install/install.sh --python 3.13

# Free-threading Python
./install/install.sh --python 3.14t

# CPU-only
./install/install.sh --no-gpu

# Non-interactive with defaults
./install/install.sh --no-prompt

# Development installation
./install/install.sh --dev --python 3.13
```

## Installation Options Reference

| Option | Windows (PS) | Windows (CMD) | Linux | Description |
|--------|--------------|---------------|-------|-------------|
| Python version | `-PythonVersion 3.13` | `--python 3.13` | `--python 3.13` | Select Python version |
| Free-threading | `-PythonVersion 3.14t` | `--python 3.14t` | `--python 3.14t` | Use free-threading Python |
| No GPU | `-NoGpu` | `--no-gpu` | `--no-gpu` | Skip GPU dependencies |
| Dev tools | `-Dev` | `--dev` | `--dev` | Include pytest, ruff, mypy |
| Non-interactive | `-NoPrompt` | `--no-prompt` | `--no-prompt` | Skip all prompts |
| No CP3 env | `-NoCp3` | `--no-cp3` | `--no-cp3` | Skip the Cellpose 3 denoising environment |
| Models bundle | `-ModelsPath <dir\|zip\|url>` (`-NoModels` skips) | `--models <dir\|zip\|url>` | `--models-path <dir\|zip\|url>` | Copy a bundled models folder in; an `https://` or `s3://` URL is downloaded first (an `s3://` bucket must be public). With none given, the installers fetch the default public models folder (`DEFAULT_MODELS_URL`; skipped with a warning if unreachable; `--no-models` / `-NoModels` skips it; type `none` at the prompt). Give the URL of a `.zip` (with `models/` at its top level), or of a folder ending in `/` that holds a `SHA256SUMS` file: each listed file is downloaded and checked against it |
| System Python | `-SystemPython` | `--system-python` | — | Use the system Python instead of downloading one |
| Python path | `-PythonPath <exe>` | `--python-path <exe>` | — | Use a specific Python executable |

## Post-Installation

### Activate Environment

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows (CMD):**
```cmd
.venv\Scripts\activate.bat
```

**Linux/WSL:**
```bash
source .venv/bin/activate
```

### Verify Installation

```bash
# Check BFS2 CLI
bfs --help

# Run tests
pytest tests/ -v

# Quick GPU check
python -c "import cupy; print(cupy.cuda.Device(0).name)"

# Check for free-threading (Python 3.14t only)
python -c "import sys; print('GIL disabled' if hasattr(sys, '_is_gil_enabled') and not sys._is_gil_enabled() else 'Standard Python')"
```

### Run BFS2

```bash
# Command-line interface
bfs --help

# Streamlit UI
bfs2-ui
```

## Troubleshooting

### uv not found after installation

**Windows:** Restart your terminal or run:
```powershell
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","User")
```

**Linux:** Run:
```bash
source ~/.bashrc
# or
export PATH="$HOME/.local/bin:$PATH"
```

### Python version not available

If uv cannot find your requested Python version:
```bash
# List available Python versions
uv python list

# Install a specific version
uv python install 3.14
```

### CUDA/GPU not detected

1. Verify NVIDIA drivers are installed: `nvidia-smi`
2. Check CUDA version matches CuPy: `nvcc --version`
3. Reinstall CuPy (CUDA 13.x; driver R580+ required — CUDA 12.x is not supported):
   ```bash
   uv pip uninstall cupy-cuda13x
   uv pip install cupy-cuda13x
   ```

### Import errors

If you see import errors, try reinstalling:
```bash
uv pip install -e ".[gpu]" --reinstall
```

### Permission errors on Windows

Run PowerShell as Administrator, or use:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Free-threading compatibility issues

Some packages may not yet support free-threading Python. If you encounter issues:
1. Check package compatibility at https://py-free-threading.github.io/
2. Consider using standard Python 3.14 instead of 3.14t
3. Report issues to the package maintainers

## Manual Installation (without scripts)

If the install scripts don't work, you can install manually:

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh  # Linux
# or
irm https://astral.sh/uv/install.ps1 | iex  # Windows

# Create venv with desired Python version
uv venv --python 3.13 .venv

# For free-threading Python
uv python install 3.14t
uv venv --python 3.14t .venv

# Activate
source .venv/bin/activate  # Linux
.\.venv\Scripts\Activate.ps1  # Windows

# Install BFS2
uv pip install -e ".[gpu,dev]"
```

## Network/Offline Installation

For air-gapped systems, you can pre-download packages:

```bash
# On connected machine
uv pip download -d ./packages -e ".[gpu,dev]"

# Copy packages folder to target machine, then:
uv pip install --no-index --find-links=./packages -e ".[gpu,dev]"
```

## CI/CD Integration

For automated pipelines, use non-interactive mode:

```yaml
# GitHub Actions example
- name: Install BFS2
  run: |
    chmod +x install/install.sh
    ./install/install.sh --python 3.13 --no-prompt --dev
```

```powershell
# Azure DevOps / Windows example
.\install\install.ps1 -PythonVersion 3.13 -NoPrompt -Dev
```
