#!/bin/bash
# =============================================================================
# BFS2 Installation Script for Linux/WSL
# =============================================================================
# Usage: ./install.sh [options]
#
# Options:
#   --no-gpu      Skip GPU/CUDA dependencies
#   --dev         Include development dependencies
#   --python VER  Specify Python version (skips interactive selection)
#   --no-prompt   Skip all interactive prompts (use defaults)
#   --no-cp3      Skip creating the Cellpose 3 denoising environment
#   --help        Show this help message
# =============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# Default options
INSTALL_GPU=true
INSTALL_DEV=false
INSTALL_CP3=true
PYTHON_VERSION=""
NO_PROMPT=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --no-gpu)
            INSTALL_GPU=false
            shift
            ;;
        --dev)
            INSTALL_DEV=true
            shift
            ;;
        --python)
            PYTHON_VERSION="$2"
            shift 2
            ;;
        --no-prompt)
            NO_PROMPT=true
            shift
            ;;
        --no-cp3)
            INSTALL_CP3=false
            shift
            ;;
        --help)
            head -20 "$0" | tail -15
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# -----------------------------------------------------------------------------
# Function: Show Python version selection dialog
# -----------------------------------------------------------------------------
show_python_dialog() {
    echo ""
    echo -e "${CYAN}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║${NC}           ${BOLD}Select Python Version for BFS2${NC}                     ${CYAN}║${NC}"
    echo -e "${CYAN}╠══════════════════════════════════════════════════════════════╣${NC}"
    echo -e "${CYAN}║${NC}                                                              ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${GREEN}1)${NC} Python 3.12.8  - Stable, widely tested                  ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${GREEN}2)${NC} Python 3.13.1  - Current stable (recommended)           ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${GREEN}3)${NC} Python 3.14.2  - Latest stable                          ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${GREEN}4)${NC} Python 3.14.2t - Free-threading (no GIL), experimental  ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}                                                              ${CYAN}║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""

    while true; do
        read -p "Enter your choice [1-4] (default: 2): " choice
        choice=${choice:-2}  # Default to option 2

        case $choice in
            1)
                PYTHON_VERSION="3.12"
                echo -e "${GREEN}Selected: Python 3.12.8${NC}"
                break
                ;;
            2)
                PYTHON_VERSION="3.13"
                echo -e "${GREEN}Selected: Python 3.13.1 (recommended)${NC}"
                break
                ;;
            3)
                PYTHON_VERSION="3.14"
                echo -e "${GREEN}Selected: Python 3.14.2${NC}"
                break
                ;;
            4)
                PYTHON_VERSION="3.14t"
                echo -e "${GREEN}Selected: Python 3.14.2t (free-threading, no GIL)${NC}"
                echo -e "${YELLOW}Note: Free-threading is experimental and some packages may not be compatible.${NC}"
                break
                ;;
            *)
                echo -e "${RED}Invalid choice. Please enter 1, 2, 3, or 4.${NC}"
                ;;
        esac
    done
    echo ""
}

# -----------------------------------------------------------------------------
# Function: Show GPU selection dialog
# -----------------------------------------------------------------------------
show_gpu_dialog() {
    echo ""
    echo -e "${CYAN}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║${NC}              ${BOLD}GPU Support Configuration${NC}                       ${CYAN}║${NC}"
    echo -e "${CYAN}╠══════════════════════════════════════════════════════════════╣${NC}"
    echo -e "${CYAN}║${NC}                                                              ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${GREEN}1)${NC} Install with GPU support (requires NVIDIA CUDA)        ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${GREEN}2)${NC} Install CPU-only (no GPU acceleration)                 ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}                                                              ${CYAN}║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""

    while true; do
        read -p "Enter your choice [1-2] (default: 1): " choice
        choice=${choice:-1}

        case $choice in
            1)
                INSTALL_GPU=true
                echo -e "${GREEN}Selected: GPU support enabled${NC}"
                break
                ;;
            2)
                INSTALL_GPU=false
                echo -e "${GREEN}Selected: CPU-only installation${NC}"
                break
                ;;
            *)
                echo -e "${RED}Invalid choice. Please enter 1 or 2.${NC}"
                ;;
        esac
    done
    echo ""
}

# -----------------------------------------------------------------------------
# Function: Show CP3 environment selection dialog
# -----------------------------------------------------------------------------
show_cp3_dialog() {
    echo ""
    echo -e "${CYAN}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║${NC}         ${BOLD}Cellpose 3 Denoising Environment${NC}                     ${CYAN}║${NC}"
    echo -e "${CYAN}╠══════════════════════════════════════════════════════════════╣${NC}"
    echo -e "${CYAN}║${NC}                                                              ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  BFS2 uses Cellpose 3 for image denoising, which requires   ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  a separate environment from the main Cellpose 4 install.   ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}                                                              ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${GREEN}1)${NC} Install CP3 environment - for denoising support         ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${GREEN}2)${NC} Skip CP3 - denoising will not be available              ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}                                                              ${CYAN}║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""

    while true; do
        read -p "Enter your choice [1-2] (default: 1): " choice
        choice=${choice:-1}

        case $choice in
            1)
                INSTALL_CP3=true
                echo -e "${GREEN}Selected: Install CP3 environment${NC}"
                break
                ;;
            2)
                INSTALL_CP3=false
                echo -e "${GREEN}Selected: Skip CP3 environment${NC}"
                break
                ;;
            *)
                echo -e "${RED}Invalid choice. Please enter 1 or 2.${NC}"
                ;;
        esac
    done
    echo ""
}

echo -e "${BLUE}=============================================${NC}"
echo -e "${BLUE}  BFS2 Installation Script (Linux/WSL)${NC}"
echo -e "${BLUE}=============================================${NC}"
echo ""

# -----------------------------------------------------------------------------
# Step 1: Check/Install uv
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[1/8] Checking for uv package manager...${NC}"

if ! command -v uv &> /dev/null; then
    echo -e "${YELLOW}  uv not found. Installing...${NC}"
    curl -LsSf https://astral.sh/uv/install.sh | sh

    # Add to PATH for this session
    export PATH="$HOME/.local/bin:$PATH"

    # Source the shell config if it exists
    if [ -f "$HOME/.bashrc" ]; then
        source "$HOME/.bashrc" 2>/dev/null || true
    fi

    echo -e "${GREEN}  uv installed successfully${NC}"
else
    echo -e "${GREEN}  uv is already installed: $(uv --version)${NC}"
fi

# -----------------------------------------------------------------------------
# Step 2: Interactive Python version selection
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[2/8] Python version selection...${NC}"

if [ -z "$PYTHON_VERSION" ]; then
    if [ "$NO_PROMPT" = true ]; then
        PYTHON_VERSION="3.13"
        echo -e "${BLUE}  Using default: Python ${PYTHON_VERSION}${NC}"
    else
        show_python_dialog
    fi
else
    echo -e "${BLUE}  Using specified version: Python ${PYTHON_VERSION}${NC}"
fi

# -----------------------------------------------------------------------------
# Step 3: Interactive GPU selection (if not specified via args)
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[3/8] GPU configuration...${NC}"

# Only show dialog if --no-gpu wasn't specified and not in no-prompt mode
if [ "$NO_PROMPT" = false ]; then
    # Check if user explicitly set GPU option via command line
    if [[ ! " $@ " =~ " --no-gpu " ]]; then
        show_gpu_dialog
    else
        echo -e "${BLUE}  GPU support disabled via command line${NC}"
    fi
else
    if [ "$INSTALL_GPU" = true ]; then
        echo -e "${BLUE}  GPU support enabled (default)${NC}"
    else
        echo -e "${BLUE}  GPU support disabled${NC}"
    fi
fi

# -----------------------------------------------------------------------------
# Step 4: CP3 environment configuration
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[4/8] CP3 denoising environment...${NC}"

if [ "$NO_PROMPT" = false ] && [ "$INSTALL_CP3" = true ]; then
    show_cp3_dialog
else
    if [ "$INSTALL_CP3" = true ]; then
        echo -e "${BLUE}  CP3 environment will be created${NC}"
    else
        echo -e "${BLUE}  CP3 environment skipped${NC}"
    fi
fi

# -----------------------------------------------------------------------------
# Step 5: Get repo root directory (where BFS2 source is)
# -----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# Redirect uv's Python installs and cache into the install directory
# to avoid home directory restrictions (e.g. group policy on Windows/WSL)
export UV_PYTHON_INSTALL_DIR="${REPO_ROOT}/.uv-python"
export UV_CACHE_DIR="${REPO_ROOT}/.uv-cache"

echo -e "${YELLOW}[5/8] Working directory: ${REPO_ROOT}${NC}"

# -----------------------------------------------------------------------------
# Helper: Install free-threaded Python from source
# -----------------------------------------------------------------------------
install_freethreaded_python() {
    local base_version="${PYTHON_VERSION%t}"  # Remove 't' suffix
    # Map to full version numbers
    case "$base_version" in
        "3.12") local full_version="3.12.8" ;;
        "3.13") local full_version="3.13.1" ;;
        "3.14") local full_version="3.14.2" ;;
        *) local full_version="${base_version}.0" ;;
    esac
    local install_prefix="$HOME/.local/python${base_version}t"

    echo -e "${BLUE}  Building free-threaded Python ${base_version} from source...${NC}"
    echo -e "${YELLOW}  This may take 5-10 minutes...${NC}"

    # Check for build dependencies
    if ! command -v gcc &> /dev/null; then
        echo -e "${RED}  Error: gcc not found. Install build-essential first.${NC}"
        echo -e "${YELLOW}  On Ubuntu/Debian: sudo apt install build-essential libssl-dev zlib1g-dev libbz2-dev libreadline-dev libsqlite3-dev libffi-dev${NC}"
        return 1
    fi

    local build_dir="/tmp/python-build-$$"
    mkdir -p "$build_dir"
    cd "$build_dir"

    # Download source
    echo -e "${BLUE}  Downloading Python ${full_version} source...${NC}"
    wget -q "https://www.python.org/ftp/python/${full_version}/Python-${full_version}.tgz" || {
        echo -e "${RED}  Download failed${NC}"
        cd "$REPO_ROOT"
        rm -rf "$build_dir"
        return 1
    }

    tar -xzf "Python-${full_version}.tgz"
    cd "Python-${full_version}"

    # Configure with free-threading
    echo -e "${BLUE}  Configuring with --disable-gil...${NC}"
    ./configure --disable-gil --prefix="$install_prefix" --enable-optimizations 2>&1 | tail -5

    # Build
    echo -e "${BLUE}  Building (using $(nproc) cores)...${NC}"
    make -j$(nproc) 2>&1 | tail -10

    # Install
    echo -e "${BLUE}  Installing to ${install_prefix}...${NC}"
    make install 2>&1 | tail -5

    # Cleanup
    cd "$REPO_ROOT"
    rm -rf "$build_dir"

    # Verify
    if [ -x "${install_prefix}/bin/python3" ]; then
        USED_PYTHON="${install_prefix}/bin/python3"
        echo -e "${GREEN}  Free-threaded Python installed at: ${USED_PYTHON}${NC}"
        return 0
    else
        echo -e "${RED}  Build failed${NC}"
        return 1
    fi
}

# -----------------------------------------------------------------------------
# Step 6: Create virtual environment with uv
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[6/8] Creating virtual environment with Python ${PYTHON_VERSION}...${NC}"

if [ -d ".venv" ]; then
    echo -e "${YELLOW}  Existing .venv found. Removing...${NC}"
    rm -rf .venv
fi

# Track which Python we actually used
USED_PYTHON=""

# Handle free-threading Python
if [[ "$PYTHON_VERSION" == *"t" ]]; then
    echo -e "${BLUE}  Free-threading Python requested...${NC}"

    # Try 1: Check if pyenv has it
    if command -v pyenv &> /dev/null; then
        BASE_VER="${PYTHON_VERSION%t}"
        PYENV_VER="${BASE_VER}.0t"
        echo -e "${BLUE}  Checking pyenv for ${PYENV_VER}...${NC}"

        if pyenv versions 2>/dev/null | grep -q "$PYENV_VER"; then
            echo -e "${GREEN}  Found in pyenv${NC}"
            USED_PYTHON="$(pyenv prefix $PYENV_VER)/bin/python"
        elif pyenv install --list 2>/dev/null | grep -q "$PYENV_VER"; then
            echo -e "${BLUE}  Installing via pyenv...${NC}"
            pyenv install "$PYENV_VER"
            USED_PYTHON="$(pyenv prefix $PYENV_VER)/bin/python"
        fi
    fi

    # Try 2: Check if uv can provide it
    if [ -z "$USED_PYTHON" ]; then
        echo -e "${BLUE}  Trying uv python install ${PYTHON_VERSION}...${NC}"
        if uv python install "${PYTHON_VERSION}" 2>/dev/null; then
            # uv will handle it when creating venv
            USED_PYTHON="$PYTHON_VERSION"
        fi
    fi

    # Try 3: Build from source
    if [ -z "$USED_PYTHON" ]; then
        echo -e "${YELLOW}  Free-threaded Python not available via pyenv or uv${NC}"
        if [ "$NO_PROMPT" = true ]; then
            echo -e "${YELLOW}  Falling back to standard Python${NC}"
            PYTHON_VERSION="${PYTHON_VERSION%t}"
        else
            echo ""
            read -p "  Build Python from source with free-threading? [y/N]: " build_choice
            if [[ "$build_choice" =~ ^[Yy]$ ]]; then
                install_freethreaded_python || {
                    echo -e "${YELLOW}  Build failed. Falling back to standard Python${NC}"
                    PYTHON_VERSION="${PYTHON_VERSION%t}"
                }
            else
                echo -e "${YELLOW}  Using standard Python instead${NC}"
                PYTHON_VERSION="${PYTHON_VERSION%t}"
            fi
        fi
    fi
fi

# Create the venv
if [ -n "$USED_PYTHON" ] && [ -x "$USED_PYTHON" ]; then
    # Use explicit Python path
    uv venv --python "$USED_PYTHON" .venv
elif [ -n "$USED_PYTHON" ]; then
    # USED_PYTHON is a version string (from uv)
    uv venv --python "$USED_PYTHON" .venv
else
    # Standard version
    uv venv --python "$PYTHON_VERSION" .venv
    USED_PYTHON="$PYTHON_VERSION"
fi

echo -e "${GREEN}  Virtual environment created${NC}"

# Activate the virtual environment
source .venv/bin/activate

# -----------------------------------------------------------------------------
# Step 7: Install BFS2 package
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[7/8] Installing BFS2 package...${NC}"

# Build extras string
EXTRAS=""
if [ "$INSTALL_GPU" = true ]; then
    EXTRAS="gpu"
fi
if [ "$INSTALL_DEV" = true ]; then
    if [ -n "$EXTRAS" ]; then
        EXTRAS="${EXTRAS},dev"
    else
        EXTRAS="dev"
    fi
fi

if [ -n "$EXTRAS" ]; then
    echo -e "${BLUE}  Installing with extras: [${EXTRAS}]${NC}"
    uv pip install -e ".[$EXTRAS]"
else
    echo -e "${BLUE}  Installing base package${NC}"
    uv pip install -e "."
fi

echo -e "${GREEN}  BFS2 installed successfully${NC}"

# -----------------------------------------------------------------------------
# Step 7b: Create CP3 environment for denoising (if requested)
# -----------------------------------------------------------------------------
if [ "$INSTALL_CP3" = true ]; then
    echo ""
    echo -e "${BLUE}  Creating CP3 denoising environment...${NC}"

    # Remove existing CP3 venv if present
    if [ -d ".venv-cp3" ]; then
        echo -e "${YELLOW}  Removing existing .venv-cp3...${NC}"
        rm -rf .venv-cp3
    fi

    # Create CP3 venv with same Python as main environment
    # For free-threaded, use the base version (CP3 doesn't need free-threading)
    CP3_PYTHON="${USED_PYTHON%t}"  # Remove 't' suffix if present
    echo -e "${BLUE}  Creating .venv-cp3 with Python ${CP3_PYTHON}...${NC}"

    if [ -x "$CP3_PYTHON" ]; then
        # CP3_PYTHON is a path
        uv venv --python "$CP3_PYTHON" .venv-cp3
    else
        # CP3_PYTHON is a version string
        uv venv --python "$CP3_PYTHON" .venv-cp3
    fi

    # Install Cellpose 3.x and dependencies in CP3 environment
    echo -e "${BLUE}  Installing Cellpose 3 in .venv-cp3...${NC}"

    # Install packages - cellpose<4.0 gets Cellpose 3.x
    uv pip install --python .venv-cp3 "cellpose>=3.0,<4.0" bioio tifffile numpy psutil

    # Install PyTorch for GPU support if requested
    if [ "$INSTALL_GPU" = true ]; then
        echo -e "${BLUE}  Installing PyTorch with CUDA for CP3...${NC}"
        uv pip install --python .venv-cp3 torch torchvision --index-url https://download.pytorch.org/whl/cu130
    else
        echo -e "${BLUE}  Installing PyTorch CPU-only for CP3...${NC}"
        uv pip install --python .venv-cp3 torch torchvision
    fi

    # Get absolute path to CP3 environment
    CP3_ABS_PATH="$(cd .venv-cp3 && pwd)"
    CP3_PYTHON_PATH="${CP3_ABS_PATH}/bin/python"

    echo -e "${GREEN}  CP3 environment created at: ${CP3_ABS_PATH}${NC}"

    # Update config file with absolute CP3 path
    CONFIG_FILE="bfs2/config/processing_parameters.csv"
    if [ -f "$CONFIG_FILE" ]; then
        echo -e "${BLUE}  Updating config with CP3 path...${NC}"

        # Update cp3_env_path with absolute path
        sed -i "s|cp3_env_path,[^,]*,|cp3_env_path,${CP3_ABS_PATH},|" "$CONFIG_FILE"

        # Update cp3_python with absolute python path (for direct mode fallback)
        sed -i "s|cp3_python,[^,]*,|cp3_python,${CP3_PYTHON_PATH},|" "$CONFIG_FILE"

        echo -e "${GREEN}  Config updated with CP3 paths${NC}"
    fi
fi

# -----------------------------------------------------------------------------
# Step 8: Verify installation
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[8/8] Verifying installation...${NC}"

# Verify GPU support (if requested)
if [ "$INSTALL_GPU" = true ]; then
    echo -e "${BLUE}  Checking GPU support...${NC}"

    python -c "
try:
    import cupy as cp
    print(f'  CuPy version: {cp.__version__}')
    print(f'  CUDA available: {cp.cuda.is_available()}')
    if cp.cuda.is_available():
        print(f'  GPU device: {cp.cuda.Device(0).name}')
        print('\033[0;32m  GPU support verified!\033[0m')
    else:
        print('\033[1;33m  Warning: CUDA not available. GPU features disabled.\033[0m')
except ImportError as e:
    print(f'\033[1;33m  Warning: CuPy not installed: {e}\033[0m')
    print('  GPU features will be disabled.')
except Exception as e:
    print(f'\033[1;33m  Warning: GPU check failed: {e}\033[0m')
" || true
fi

# Run verification tests
python -c "
import sys
print(f'  Python: {sys.version}')

# Check for free-threading
if hasattr(sys, '_is_gil_enabled'):
    gil_status = 'disabled' if not sys._is_gil_enabled() else 'enabled'
    print(f'  GIL: {gil_status} (free-threading build)')

# Test core imports
try:
    import bfs2
    print(f'  BFS2 version: {bfs2.__version__ if hasattr(bfs2, \"__version__\") else \"2.0.0\"}')
except ImportError as e:
    print(f'  ERROR: Could not import bfs2: {e}')
    sys.exit(1)

# Test key dependencies
deps = ['numpy', 'pandas', 'scipy', 'cellpose', 'tifffile']
for dep in deps:
    try:
        __import__(dep)
        print(f'  {dep}: OK')
    except ImportError:
        print(f'  {dep}: MISSING')

print()
print('\033[0;32mInstallation complete!\033[0m')
"

# Clean up temporary uv Python/cache directories
for tmp_dir in .uv-python .uv-cache; do
    if [ -d "${REPO_ROOT}/${tmp_dir}" ]; then
        echo -e "  Cleaning up ${tmp_dir}..."
        rm -rf "${REPO_ROOT}/${tmp_dir}"
    fi
done

echo ""
echo -e "${GREEN}=============================================${NC}"
echo -e "${GREEN}  Installation Complete!${NC}"
echo -e "${GREEN}=============================================${NC}"
echo ""
echo -e "  Python version: ${BOLD}${PYTHON_VERSION}${NC}"
echo -e "  GPU support:    ${BOLD}$([ "$INSTALL_GPU" = true ] && echo "Enabled" || echo "Disabled")${NC}"
echo -e "  Dev tools:      ${BOLD}$([ "$INSTALL_DEV" = true ] && echo "Installed" || echo "Not installed")${NC}"
echo -e "  CP3 denoising:  ${BOLD}$([ "$INSTALL_CP3" = true ] && echo "Installed (.venv-cp3)" || echo "Not installed")${NC}"
echo ""
echo -e "To activate the environment:"
echo -e "  ${BLUE}source .venv/bin/activate${NC}"
echo ""
echo -e "To run BFS2 CLI:"
echo -e "  ${BLUE}bfs --help${NC}"
echo ""
echo -e "To run BFS2 UI:"
echo -e "  ${BLUE}bfs-ui${NC}"

if [ "$INSTALL_CP3" = true ]; then
    echo ""
    echo -e "CP3 denoising environment:"
    echo -e "  Location: ${BLUE}.venv-cp3${NC}"
    echo -e "  Configure in BFS2: Set ${BLUE}cp3_env_type=uv${NC} and ${BLUE}cp3_env_path=.venv-cp3${NC}"
fi

echo ""
echo -e "To run tests:"
echo -e "  ${BLUE}pytest tests/ -v${NC}"
echo ""
