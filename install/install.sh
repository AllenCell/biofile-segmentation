#!/bin/bash
# =============================================================================
# BFS2 Installation Script for Linux/WSL
# =============================================================================
# Usage: ./install.sh [options]
#
# Options:
#   --no-gpu      Skip GPU/CUDA dependencies
#   --dev         Include development dependencies
#   --python VER  Specify Python version: 3.13, 3.14, 3.14t (skips the prompt)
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
MODELS_PATH=""
NO_MODELS=false
# Public models folder fetched when none is given (blank at the prompt, or --no-prompt).
# Soft default: if it cannot be read, the install carries on without models.
DEFAULT_MODELS_URL="s3://allencell/aics/bfs2_segmentation_tracking_datasets/installer_models/models/"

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
            # Validated like --models-path below: without a presence/flag check,
            # `install.sh --python --no-gpu` sets the version to "--no-gpu" AND swallows
            # the real flag. The allowlist is the three versions the header documents.
            if [ $# -lt 2 ] || [ -z "$2" ] || [[ "$2" == --* ]]; then
                echo -e "${RED}ERROR: --python requires a version argument (3.13, 3.14, 3.14t)${NC}"
                exit 1
            fi
            case "$2" in
                # 3.12 is deliberately absent: pyproject sets requires-python = ">=3.13",
                # so a 3.12 venv builds and then fails at `uv pip install -e .`.
                3.13|3.14|3.14t) ;;
                *)
                    echo -e "${RED}ERROR: --python must be one of 3.13, 3.14, 3.14t (got '$2')${NC}"
                    exit 1
                    ;;
            esac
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
        --models-path)
            if [ $# -lt 2 ] || [ -z "$2" ] || [[ "$2" == --* ]]; then
                echo -e "${RED}ERROR: --models-path requires a non-empty folder or .zip argument${NC}"
                exit 1
            fi
            MODELS_PATH="$2"
            shift 2
            ;;
        --no-models)
            NO_MODELS=true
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
    echo -e "${CYAN}║${NC}  ${GREEN}1)${NC} Python 3.13    - Current stable (recommended)           ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${GREEN}2)${NC} Python 3.14    - Latest stable                          ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  ${GREEN}3)${NC} Python 3.14t   - Free-threading (no GIL), experimental  ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}                                                              ${CYAN}║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""

    while true; do
        read -r -p "Enter your choice [1-3] (default: 1): " choice
        choice=${choice:-1}  # Default to option 1 (3.13, the recommended build)

        case $choice in
            1)
                PYTHON_VERSION="3.13"
                echo -e "${GREEN}Selected: Python 3.13 (recommended)${NC}"
                break
                ;;
            2)
                PYTHON_VERSION="3.14"
                echo -e "${GREEN}Selected: Python 3.14${NC}"
                break
                ;;
            3)
                PYTHON_VERSION="3.14t"
                echo -e "${GREEN}Selected: Python 3.14t (free-threading, no GIL)${NC}"
                echo -e "${YELLOW}Note: Free-threading is experimental and some packages may not be compatible.${NC}"
                break
                ;;
            *)
                echo -e "${RED}Invalid choice. Please enter 1, 2, or 3.${NC}"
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

# -----------------------------------------------------------------------------
# Function: Prompt for optional models folder/zip path
# -----------------------------------------------------------------------------
show_models_dialog() {
    echo ""
    echo -e "${CYAN}╔══════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║${NC}              ${BOLD}Cellpose / Label-Free Models${NC}                     ${CYAN}║${NC}"
    echo -e "${CYAN}╠══════════════════════════════════════════════════════════════╣${NC}"
    echo -e "${CYAN}║${NC}                                                              ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  You can point this installer at a bundled 'models' folder   ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  (or a .zip of one, or its https:// or s3:// URL) and it     ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  will be copied into:                                        ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}    <repo>/models/segmentation_models/{nuclei,cell}/...       ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}    <repo>/models/labelfree/...                               ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}  Blank = the default public models; "none" = skip.         ${CYAN}║${NC}"
    echo -e "${CYAN}║${NC}                                                              ${CYAN}║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}"
    echo ""
    read -rp "Path or URL to models folder or .zip (blank = default, none = skip): " MODELS_PATH
    if [ "${MODELS_PATH,,}" = "none" ]; then MODELS_PATH=""; NO_MODELS=true; fi
    if [ -n "$MODELS_PATH" ]; then
        echo -e "${GREEN}Selected: ${MODELS_PATH}${NC}"
    else
        echo -e "${BLUE}  No models folder provided; skipping models copy${NC}"
    fi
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
    # Mirrors ALL_PYTHON_VERSIONS in bfs2_installer.py. 3.12 is not accepted:
    # pyproject's requires-python is >=3.13, so the bfs2 wheel refuses to install.
    case "$PYTHON_VERSION" in
        3.13|3.14|3.14t) ;;
        *)
            echo -e "${RED}  Unsupported Python version: ${PYTHON_VERSION}${NC}"
            echo -e "${RED}  Valid values: 3.13, 3.14, 3.14t${NC}"
            exit 1
            ;;
    esac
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
# Step 4b: Models folder/zip (optional)
# -----------------------------------------------------------------------------
echo -e "${YELLOW}[4b] Models folder (optional)...${NC}"

if [ -z "$MODELS_PATH" ] && [ "$NO_PROMPT" = false ] && [ "$NO_MODELS" = false ]; then
    show_models_dialog
fi
if [ -z "$MODELS_PATH" ] && [ "$NO_MODELS" = false ] && [ -n "$DEFAULT_MODELS_URL" ]; then
    # Soft default: probe the manifest first so an unreachable bucket skips models instead of failing.
    default_https="https://$(echo "${DEFAULT_MODELS_URL:5}" | sed 's#^\([^/]*\)/#\1.s3.amazonaws.com/#')"
    if curl -fsI --max-time 20 "${default_https}SHA256SUMS" >/dev/null 2>&1; then
        MODELS_PATH="$DEFAULT_MODELS_URL"
        echo -e "${BLUE}  Using the default public models: ${MODELS_PATH}${NC}"
    else
        echo -e "${YELLOW}  WARNING: Default models not reachable (${default_https}SHA256SUMS); continuing without them. Use --models-path to add them later.${NC}"
    fi
elif [ -n "$MODELS_PATH" ]; then
    echo -e "${BLUE}  Using specified models path: ${MODELS_PATH}${NC}"
else
    echo -e "${BLUE}  No models path provided; skipping${NC}"
fi

# Resolve MODELS_PATH to an absolute path now, before cd-ing away from cwd.
if [ -n "$MODELS_PATH" ] && [[ "$MODELS_PATH" != /* ]] && [[ "${MODELS_PATH,,}" != @(http://*|https://*|s3://*) ]]; then
    MODELS_PATH="$(pwd)/$MODELS_PATH"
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

# A machine-level python-preference of "only-system" makes uv refuse the managed
# interpreter it just downloaded ("No interpreter found for Python 3.14 ... the
# Python preference is set to 'only system'"), which breaks 3.14/3.14t outright.
# "managed" is uv's own default: prefer managed, still allow system interpreters.
# UV_MANAGED_PYTHON / UV_NO_MANAGED_PYTHON are the newer spelling of the same
# setting and uv rejects EITHER of them alongside a preference, on presence
# rather than value — so they must be unset, not overridden.
unset UV_MANAGED_PYTHON UV_NO_MANAGED_PYTHON
export UV_PYTHON_PREFERENCE="managed"

# Fork/prebuilt wheel pins, generated from install/bfs2_installer.py by
# scripts/sync_deps.py so the two installers can never disagree on a hash.
if [ ! -f "${SCRIPT_DIR}/fork_wheel_pins.sh" ]; then
    echo -e "${RED}  Missing ${SCRIPT_DIR}/fork_wheel_pins.sh${NC}"
    echo -e "${RED}  Regenerate it with: python scripts/sync_deps.py${NC}"
    exit 1
fi
# shellcheck source=fork_wheel_pins.sh
. "${SCRIPT_DIR}/fork_wheel_pins.sh"

echo -e "${YELLOW}[5/8] Working directory: ${REPO_ROOT}${NC}"

# -----------------------------------------------------------------------------
# Helper: Install free-threaded Python from source
# -----------------------------------------------------------------------------
install_freethreaded_python() {
    local base_version="${PYTHON_VERSION%t}"  # Remove 't' suffix
    # Only 3.14t offers a free-threaded build, and --python is validated against
    # {3.13, 3.14, 3.14t}, so base_version is always 3.14 by the time we get here.
    local full_version="3.14.2"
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
EXTRAS="label-free"
if [ "$INSTALL_GPU" = true ]; then
    EXTRAS="${EXTRAS},gpu"
fi
if [ "$INSTALL_DEV" = true ]; then
    EXTRAS="${EXTRAS},dev"
fi

# Python 3.14 / 3.14t: pre-install pylibCZIrw (BFS_PYLIBCZIRW_CP314_VERSION,
# generated into install/fork_wheel_pins.sh) from the derekthirstrup fork
# release because Zeiss/pylibCZIrw has no cp314 or cp314t wheels on PyPI yet.
# bioio-czi will then resolve its transitive dep as already satisfied. Remove
# once upstream ships cp314/cp314t.
#
# Gate on the venv's *actual* interpreter, not $PYTHON_VERSIONS. uv may
# have fallen back to a system Python when 3.14 isn't available, so the
# requested string can diverge from the truth.
# Append "t" for free-threaded builds so we pick the cp314t wheel —
# sys.version_info reports (3, 14) for both ABIs, but they're not
# binary-compatible.
ACTUAL_PY_MINOR=""
if [ -x ".venv/bin/python" ]; then
    ACTUAL_PY_MINOR=$(.venv/bin/python -c 'import sys, sysconfig; t = "t" if sysconfig.get_config_var("Py_GIL_DISABLED") else ""; print(f"{sys.version_info.major}.{sys.version_info.minor}{t}")' 2>/dev/null || echo "")
fi
if [ "$ACTUAL_PY_MINOR" = "3.14" ] || [ "$ACTUAL_PY_MINOR" = "3.14t" ]; then
    if [ "$ACTUAL_PY_MINOR" = "3.14t" ]; then
        pylibczirw_abi="cp314t"
    else
        pylibczirw_abi="cp314"
    fi
    case "$(uname -s)-$(uname -m)" in
        Linux-x86_64)
            pylibczirw_plat="manylinux_2_39_x86_64"
            ;;
        Darwin-arm64)
            pylibczirw_plat="macosx_11_0_arm64"
            ;;
        *)
            echo -e "${YELLOW}  Skipping pylibCZIrw ${pylibczirw_abi} pre-install: no wheel for $(uname -s)-$(uname -m). Pip may attempt a source build.${NC}"
            pylibczirw_plat=""
            ;;
    esac
    if [ "$pylibczirw_abi" = "cp314t" ]; then
        expected_sha="$(bfs_fork_sha PYLIBCZIRW_CP314T_SHA256 "$pylibczirw_plat")"
    else
        expected_sha="$(bfs_fork_sha PYLIBCZIRW_CP314_SHA256 "$pylibczirw_plat")"
    fi
    if [ -n "$pylibczirw_plat" ] && [ -z "$expected_sha" ]; then
        # Reachable since the hashes moved into the generated lookup: an unknown
        # key yields "" rather than a visibly missing literal. Without this the
        # wheel downloads and aborts with a bare "Expected: " mismatch.
        echo -e "${RED}  ERROR: No SHA256 pinned for pylibCZIrw ${pylibczirw_abi} / ${pylibczirw_plat}.${NC}"
        echo -e "${RED}    Add it to PYLIBCZIRW_CP314*_SHA256 in install/bfs2_installer.py,${NC}"
        echo -e "${RED}    then re-run: python scripts/sync_deps.py${NC}"
        echo -e "${RED}    Refusing to fall back to a source build (needs C++ toolchain + cmake).${NC}"
        exit 1
    elif [ -n "$pylibczirw_plat" ]; then
        pylibczirw_url="${BFS_PYLIBCZIRW_CP314_RELEASE}/pylibczirw-${BFS_PYLIBCZIRW_CP314_VERSION}-cp314-${pylibczirw_abi}-${pylibczirw_plat}.whl"
        # A temp DIRECTORY holding the wheel under its real filename: uv parses the
        # name for version and tags, so a mktemp-suffixed file ("pylibczirw_cp314.
        # XXXXXX.whl") is rejected ("Must have a version") and the install exits.
        # Same pattern as install_verified_wheel. Positional template, not -t
        # (BSD reads -t as a prefix).
        pylibczirw_tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/pylibczirw_${pylibczirw_abi}.XXXXXX")
        tmp_wheel="${pylibczirw_tmp_dir}/$(basename "$pylibczirw_url")"
        echo -e "${BLUE}  Pre-installing pylibCZIrw ${BFS_PYLIBCZIRW_CP314_VERSION} (${pylibczirw_abi} wheel from fork)...${NC}"
        if ! curl -sSfL "$pylibczirw_url" -o "$tmp_wheel"; then
            rm -rf "$pylibczirw_tmp_dir"
            echo -e "${RED}  ERROR: pylibCZIrw ${pylibczirw_abi} wheel download failed (url: $pylibczirw_url)${NC}"
            exit 1
        fi
        # SHA256 verification — shasum on macOS, sha256sum on Linux.
        if command -v sha256sum >/dev/null 2>&1; then
            actual_sha=$(sha256sum "$tmp_wheel" | awk '{print $1}')
        else
            actual_sha=$(shasum -a 256 "$tmp_wheel" | awk '{print $1}')
        fi
        if [ "$actual_sha" != "$expected_sha" ]; then
            rm -rf "$pylibczirw_tmp_dir"
            echo -e "${RED}  ERROR: pylibCZIrw ${pylibczirw_abi} SHA256 mismatch — refusing to install.${NC}"
            echo -e "${RED}    Expected: $expected_sha${NC}"
            echo -e "${RED}    Actual:   $actual_sha${NC}"
            exit 1
        fi
        echo -e "${GREEN}  SHA256 verified${NC}"
        if ! uv pip install "$tmp_wheel"; then
            rm -rf "$pylibczirw_tmp_dir"
            echo -e "${RED}  ERROR: pylibCZIrw ${pylibczirw_abi} pre-install failed${NC}"
            exit 1
        fi
        rm -rf "$pylibczirw_tmp_dir"
    fi
fi

# -----------------------------------------------------------------------------
# Free-threaded (cp314t) Linux pre-installs — mirror bfs2_installer.py
# (_preinstall_opencv_py314, _preinstall_freethreaded). These run BEFORE the
# main resolve so uv sees them as already satisfied and doesn't source-build.
# Linux x86_64 cp314t only; every block is non-fatal (warn + continue) and an
# empty/unpinned SHA means skip-with-warning. Windows-only deps (pywin32,
# mahotas, triton-windows) are intentionally NOT ported — Linux gets those from
# PyPI or ships a compiler. PySide6 is ported (below): no Linux compiler helps
# there, because Qt for Python publishes only abi3 wheels.
# -----------------------------------------------------------------------------

# Shared helper: download a wheel, SHA256-verify it, and uv pip install it.
# Returns non-zero on download/SHA/install failure; callers decide fatality.
install_verified_wheel() {
    local label="$1" url="$2" expected_sha="$3"
    shift 3  # remaining args are extra `uv pip install` flags (e.g. --no-deps)
    local fname tmp_dir tmp_wheel actual_sha
    fname=$(basename "${url%%\?*}")
    # Keep the real filename: uv refuses a wheel whose name does not parse
    # ("The wheel filename ... is invalid: Must have a version"), which a
    # mktemp-suffixed name never does.
    tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/${label}.XXXXXX")
    tmp_wheel="${tmp_dir}/${fname}"
    echo -e "${BLUE}  Downloading ${url}${NC}"
    if ! curl -sSfL "$url" -o "$tmp_wheel"; then
        # curl sends no credentials, so a release asset on a private or internal
        # repo 404s here even for someone who can clone that repo. The frozen
        # installers survive that by bundling the wheel; this script has no
        # bundled copy, so it retried nothing and fell through to a source build.
        #
        # gh, if the user has it authenticated, is exactly the credential they
        # already used to clone. Only worth trying for a GitHub release URL, and
        # only as a fallback — the permissively-licensed wheels moved to a public
        # host and never reach this path.
        if command -v gh >/dev/null 2>&1 && [ "${url#https://github.com/}" != "$url" ]; then
            local gh_rest gh_repo gh_tag
            gh_rest=${url#https://github.com/}
            gh_repo=$(printf '%s' "$gh_rest" | cut -d/ -f1-2)
            # The tag sits in the URL percent-encoded (the opencv fork's is
            # v5.0.0.93%2Bpy314); gh wants the literal tag.
            gh_tag=$(printf '%s' "$gh_rest" | cut -d/ -f5 | sed 's/%2B/+/g')
            echo -e "${YELLOW}  Anonymous download failed; retrying with gh (repo: ${gh_repo}, tag: ${gh_tag})...${NC}"
            rm -f "$tmp_wheel"
            if ! gh release download "$gh_tag" --repo "$gh_repo" --pattern "$fname" \
                    --output "$tmp_wheel" --clobber >/dev/null 2>&1; then
                rm -rf "$tmp_dir"
                echo -e "${RED}  ${label} wheel download failed via curl and gh (url: $url)${NC}"
                echo -e "${RED}    If this asset is on a private repo, run 'gh auth login' and retry.${NC}"
                return 1
            fi
        else
            rm -rf "$tmp_dir"
            echo -e "${RED}  ${label} wheel download failed (url: $url)${NC}"
            if [ "${url#https://github.com/}" != "$url" ]; then
                echo -e "${RED}    This asset may be on a private repo; install gh and run 'gh auth login' to retry authenticated.${NC}"
            fi
            return 1
        fi
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        actual_sha=$(sha256sum "$tmp_wheel" | awk '{print $1}')
    else
        actual_sha=$(shasum -a 256 "$tmp_wheel" | awk '{print $1}')
    fi
    if [ "$actual_sha" != "$expected_sha" ]; then
        rm -rf "$tmp_dir"
        echo -e "${RED}  ${label} SHA256 mismatch — refusing to install.${NC}"
        echo -e "${RED}    Expected: $expected_sha${NC}"
        echo -e "${RED}    Actual:   $actual_sha${NC}"
        return 1
    fi
    echo -e "${GREEN}  SHA256 verified${NC}"
    if ! uv pip install "$tmp_wheel" "$@"; then
        rm -rf "$tmp_dir"
        echo -e "${RED}  ${label} pip install failed${NC}"
        return 1
    fi
    rm -rf "$tmp_dir"
    return 0
}

# opencv-python-headless cp314t (Linux x86_64). The platform tag is the COMPOUND
# auditwheel tag as it appears in the asset filename, sourced from the generated
# pin so it cannot drift from the .exe installer. An empty SHA still means "not
# published" and skips with a warning rather than downloading. Non-fatal either way.
if [ "$ACTUAL_PY_MINOR" = "3.14t" ] && [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then
    opencv_plat="$BFS_OPENCV_CP314T_LINUX_PLATFORM_TAG"
    opencv_sha="$(bfs_fork_sha OPENCV_CP314T_SHA256 "$opencv_plat")"
    if [ -z "$opencv_sha" ]; then
        echo -e "${YELLOW}  Skipping opencv-python-headless cp314t pre-install: no Linux wheel pinned for ${opencv_plat}. uv may attempt a source build.${NC}"
    else
        opencv_url="${BFS_OPENCV_CP314_RELEASE}/opencv_python_headless-${BFS_OPENCV_CP314T_VERSION}-cp314-cp314t-${opencv_plat}.whl"
        echo -e "${BLUE}  Pre-installing opencv-python-headless ${BFS_OPENCV_CP314T_VERSION} (cp314t wheel from fork)...${NC}"
        if ! install_verified_wheel "opencv_cp314t" "$opencv_url" "$opencv_sha"; then
            echo -e "${YELLOW}  WARNING: opencv-python-headless cp314t pre-install failed (non-fatal).${NC}"
        fi
    fi
fi

# centrosome (cp_measure requirement, Linux x86_64 cp314 GIL). Unlike the other
# Windows-only pre-installs above, this one IS ported to Linux: centrosome's
# PyPI wheels stop at cp313 on EVERY platform, so 3.14 source-builds it here too
# (which needs gcc — usually present, but not guaranteed on a minimal image).
# cp314-only: 3.13 resolves the upstream wheel and cp314t is covered by the
# free-threaded set below. Empty SHA => skip-with-warning; non-fatal. Mirrors
# CENTROSOME_SHA256 / _preinstall_centrosome.
if { [ "$ACTUAL_PY_MINOR" = "3.13" ] || [ "$ACTUAL_PY_MINOR" = "3.14" ]; } \
    && [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then
    # Public wheel host, from the generated pins so it cannot drift from the
    # .exe. It is deliberately NOT the derekthirstrup/BFS releases URL: that one
    # is private (and internal once rewritten for the mirror), so this download
    # 404'd on every machine without GitHub credentials and left uv to
    # source-build centrosome.
    centrosome_version="$BFS_CENTROSOME_VERSION"
    # The -pillow12 tag: upstream centrosome declares pillow<12, which pins the
    # environment to a Pillow carrying ~25 open advisories. These wheels have that
    # bound rewritten out of their METADATA only.
    centrosome_release="https://github.com/${BFS_PUBLIC_WHEEL_REPO}/releases/download/centrosome-wheels-v${centrosome_version}-pillow12"
    # 3.13 IS pinned here even though PyPI ships a cp313 wheel: that wheel carries
    # the same pillow cap, so resolving it from PyPI reintroduces the advisories.
    if [ "$ACTUAL_PY_MINOR" = "3.13" ]; then
        centrosome_abi="cp313"
        centrosome_tag="$BFS_CENTROSOME_CP313_LINUX_PLATFORM_TAG"
    else
        centrosome_abi="cp314"
        centrosome_tag="$BFS_CENTROSOME_LINUX_PLATFORM_TAG"
    fi
    centrosome_sha="$(bfs_fork_sha "CENTROSOME_SHA256_${centrosome_abi}" "$centrosome_tag")"
    if [ -z "$centrosome_sha" ]; then
        echo -e "${YELLOW}  No prebuilt centrosome ${centrosome_abi} wheel pinned for '${centrosome_tag}'; uv will source-build it (needs a C/C++ compiler).${NC}"
    else
        centrosome_url="${centrosome_release}/centrosome-${centrosome_version}-${centrosome_abi}-${centrosome_abi}-${centrosome_tag}.whl"
        echo -e "${BLUE}  Pre-installing centrosome ${centrosome_version} prebuilt ${centrosome_abi} wheel (${centrosome_tag})...${NC}"
        if ! install_verified_wheel "centrosome_${centrosome_abi}" "$centrosome_url" "$centrosome_sha"; then
            echo -e "${YELLOW}  WARNING: centrosome ${centrosome_abi} wheel pre-install failed (non-fatal).${NC}"
        fi
    fi
fi

# Free-threaded set: zstandard, duckdb, numcodecs, centrosome (Linux x86_64
# cp314t). Each carries its own auditwheel platform tag. Empty SHA => skip;
# each package is non-fatal independently. Mirrors FREETHREADED_WHEELS.
if [ "$ACTUAL_PY_MINOR" = "3.14t" ] && [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then
    # Public wheel host, from the generated pins — see the centrosome block above
    # for why this is not the derekthirstrup/BFS releases URL.
    freethreaded_release="https://github.com/${BFS_PUBLIC_WHEEL_REPO}/releases/download/freethreaded-wheels-v1"
    # Collect the records first, then iterate: reading inside the install loop
    # would let curl/uv consume the remaining entries from stdin. No mapfile —
    # macOS still ships bash 3.2.
    freethreaded_set=()
    while IFS= read -r ft_entry; do
        # Explicit `if`, not `[ -n ... ] && ...`: the script runs under `set -e`
        # and a trailing false test as the loop body's last command is a trap.
        if [ -n "$ft_entry" ]; then
            freethreaded_set+=("$ft_entry")
        fi
    done <<< "$(bfs_freethreaded_wheels)"
    for ft_entry in "${freethreaded_set[@]}"; do
        IFS='|' read -r ft_name ft_version ft_tag ft_release <<< "$ft_entry"
        ft_sha="$(bfs_fork_sha "FREETHREADED_${ft_name}" "$ft_tag")"
        if [ -z "$ft_sha" ]; then
            echo -e "${YELLOW}  No prebuilt ${ft_name} cp314t wheel pinned for '${ft_tag}'; uv will source-build it (needs a C/C++ compiler).${NC}"
            continue
        fi
        # PEP 427: dist name normalizes '-' to '_'; python tag is always cp314.
        ft_dist="${ft_name//-/_}"
        # Per-package host override (centrosome lives under its own tag because its
        # wheels carry a rewritten pillow bound); empty means the shared release.
        ft_url="${ft_release:-$freethreaded_release}/${ft_dist}-${ft_version}-cp314-cp314t-${ft_tag}.whl"
        echo -e "${BLUE}  Pre-installing ${ft_name} ${ft_version} prebuilt cp314t wheel (${ft_tag})...${NC}"
        if ! install_verified_wheel "${ft_name}_cp314t" "$ft_url" "$ft_sha"; then
            echo -e "${YELLOW}  WARNING: ${ft_name} cp314t wheel pre-install failed (non-fatal).${NC}"
        fi
    done
fi

# PySide6 (napari's Qt binding) on cp314t Linux x86_64. Qt for Python publishes
# only abi3 wheels, which a free-threaded interpreter cannot load (a retagged one
# still fails on import), so this pre-installs the shiboken6 + PySide6_Essentials
# wheels source-built for cp314t by build-freethreaded-wheels.yml
# (build-pyside6-linux). Both are LGPL-3.0; never put PyQt6 (GPL-3.0) here. SHAs
# from PYSIDE6_CP314T_SHA256["manylinux_2_34_x86_64"] in bfs2_installer.py.
# Non-fatal like the blocks above: on failure the Qt stack leaves the resolve.
qt_preinstalled=0
if [ "$ACTUAL_PY_MINOR" = "3.14t" ] && [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then
    pyside_version="6.12.0"
    pyside_base="https://github.com/derekthirstrup/bfs2-wheels/releases/download/freethreaded-wheels-v1"
    pyside_tag="manylinux_2_34_x86_64"
    echo -e "${BLUE}  Pre-installing PySide6 ${pyside_version} source-built cp314t wheels (shiboken6 + PySide6_Essentials)...${NC}"
    # --no-deps: Essentials' shiboken6==X must not send uv to PyPI's abi3 shiboken6.
    if install_verified_wheel "shiboken6_cp314t" \
            "${pyside_base}/shiboken6-${pyside_version}-cp314-cp314t-${pyside_tag}.whl" \
            "092cf428cfa587ad5280ad43fc27ca167dbbe44803e70d31e45abbe1d7cb4c69" --no-deps \
        && install_verified_wheel "pyside6_essentials_cp314t" \
            "${pyside_base}/pyside6_essentials-${pyside_version}-cp314-cp314t-${pyside_tag}.whl" \
            "9964d5f2e60523cc627f8ff44d22a3abd5360ea63a888deb21032a6d7215f32b" --no-deps; then
        qt_preinstalled=1
    else
        echo -e "${YELLOW}  WARNING: PySide6 cp314t pre-install failed (non-fatal); continuing headless.${NC}"
    fi
fi

# Qt stack on cp314t. The PySide6 dist publishes abi3 wheels only, and its meta
# wheel would also demand the abi3-only PySide6_Addons, so it always leaves the
# resolve here. With PySide6_Essentials pre-installed, suppressing pyside6 alone
# is enough: napari[pyside6]'s extra then adds nothing and napari resolves
# against the pre-installed binding. Without it (another architecture, or the
# pre-install failed), napari[pyside6] is a *core* dependency with no usable Qt
# binding, so napari leaves the resolve too; otherwise uv falls through to the
# PySide6 sdist (which needs a full Qt/clang toolchain) and fails the whole
# install, turning "GUI unavailable, continuing headless" into "install failed".
#
# Mirrors install.ps1's $qtOverrideArgs and bfs2_installer.py's
# _uv_overrides_text. This script has no explicit requirement list to filter —
# it delegates the whole resolve to `uv pip install -e .[extras]` — so it drops
# them with an override whose marker can never be true, which makes uv omit the
# requirement entirely.
#
# The CLI --overrides file MERGES with pyproject's [tool.uv] override-dependencies
# rather than replacing it, so the `napari[pyside6]` rewrite that keeps GPL PyQt6
# out of the tree still applies. Verified against uv, not assumed.
qt_override_args=()
if [ "$ACTUAL_PY_MINOR" = "3.14t" ] && [ "$qt_preinstalled" = 1 ]; then
    qt_overrides_file="$(mktemp "${TMPDIR:-/tmp}/bfs2-cp314t-qt-overrides.XXXXXX")"
    cat > "$qt_overrides_file" <<'QT_OVERRIDES'
# Generated by install.sh for cp314t: PySide6_Essentials is pre-installed.
# An always-false marker removes the requirement from uv's resolve.
pyside6 ; python_version < "0"
QT_OVERRIDES
    qt_override_args=(--overrides "$qt_overrides_file")
elif [ "$ACTUAL_PY_MINOR" = "3.14t" ]; then
    echo -e "${YELLOW}  Skipping Qt bindings: no cp314t PySide6 build is installed for this platform.${NC}"
    echo -e "${YELLOW}    The napari GUI will be unavailable on this free-threaded${NC}"
    echo -e "${YELLOW}    interpreter; headless processing is unaffected.${NC}"
    # Positional template, not `mktemp -t`: BSD mktemp (macOS) reads -t as a
    # prefix and GNU reads it as a full template. A positional XXXXXX template
    # is the one form both accept.
    qt_overrides_file="$(mktemp "${TMPDIR:-/tmp}/bfs2-no-qt-cp314t-overrides.XXXXXX")"
    cat > "$qt_overrides_file" <<'QT_OVERRIDES'
# Generated by install.sh for cp314t, where no Qt wheel is installed.
# An always-false marker removes the requirement from uv's resolve.
pyside6 ; python_version < "0"
napari ; python_version < "0"
QT_OVERRIDES
    qt_override_args=(--overrides "$qt_overrides_file")
    echo -e "${YELLOW}    Excluding pyside6 and napari from the install (headless).${NC}"
fi

# PyPI's Linux torch wheel is a CUDA 13.2 build, so the [gpu] extra needs the PyTorch
# cu134 index (the locked requirements are compiled with the same two flags). cu134 runs
# on any NVIDIA driver >= R580 via CUDA 13.x minor version compatibility; older drivers
# cannot run CUDA 13 at all, so stop before installing a torch that would not run.
torch_index_args=()
if [ "$INSTALL_GPU" = true ]; then
    TORCH_CUDA_INDEX="https://download.pytorch.org/whl/cu134"
    if command -v nvidia-smi >/dev/null 2>&1; then
        DRIVER_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1)
        DRIVER_MAJOR=${DRIVER_VER%%.*}
        if [ -n "$DRIVER_MAJOR" ] && [ "$DRIVER_MAJOR" -lt 580 ] 2>/dev/null; then
            echo -e "${RED}    Driver ${DRIVER_VER} < R580 — CUDA 13 is unsupported. Please upgrade your NVIDIA driver to R580 or newer.${NC}"
            exit 1
        fi
    fi
    torch_index_args=(--extra-index-url "$TORCH_CUDA_INDEX" --index-strategy unsafe-best-match)
fi

if [ -n "$EXTRAS" ]; then
    echo -e "${BLUE}  Installing with extras: [${EXTRAS}]${NC}"
    uv pip install -e ".[$EXTRAS]" "${qt_override_args[@]}" "${torch_index_args[@]}"
else
    echo -e "${BLUE}  Installing base package${NC}"
    uv pip install -e "." "${qt_override_args[@]}" "${torch_index_args[@]}"
fi

echo -e "${GREEN}  BFS2 installed successfully${NC}"

# -----------------------------------------------------------------------------
# TensorRT optimization stack (onnx + tensorrt) — GPU-only, post-resolve.
# Mirrors _install_tensorrt_stack. NON-FATAL: TensorRT degrades to plain PyTorch
# at runtime, so any failure here warns and continues. Only the Linux x86_64
# branches of the .exe are ported.
#   - py3.13 / 3.14: resolve from PyPI + pypi.nvidia.com — upstream ships cp313
#     and cp314 wheels for both.
#   - py3.14t: onnx from PyPI, then the BFS-built cp314t tensorrt bindings wheel
#     (skip-with-warning on empty SHA).
# torch-tensorrt is not installed until a release supports torch 2.15 + TensorRT
# 11.4; a copy left by an earlier install is removed, because a torch-tensorrt
# 2.14 binary fails to load against torch 2.15.
# -----------------------------------------------------------------------------
uv pip uninstall torch-tensorrt || echo -e "${YELLOW}  WARNING: stale torch-tensorrt uninstall failed (non-fatal).${NC}"
if [ "$INSTALL_GPU" = true ] && [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ]; then
    NVIDIA_PYPI_INDEX="https://pypi.nvidia.com"
    if [ "$ACTUAL_PY_MINOR" = "3.14t" ]; then
        # onnx HAS cp314t wheels on PyPI; the tensorrt bindings do not.
        echo -e "${BLUE}  Installing onnx (TensorRT stack) from PyPI...${NC}"
        if ! uv pip install "onnx>=1.17"; then
            echo -e "${YELLOW}  WARNING: onnx install failed (non-fatal).${NC}"
        fi

        trt_abi="cp314t"

        # tensorrt bindings: BFS-built cp314t wheel. Bare linux_x86_64 platform
        # tag. Declares Requires-Dist: tensorrt-cu13-libs, so add the NVIDIA index.
        # Host stays here (not generated): rewritten on mirror sync.
        tensorrt_release="https://github.com/${BFS_PUBLIC_WHEEL_REPO}/releases/download/tensorrt-wheels-v${BFS_TENSORRT_CP314_VERSION}"
        tensorrt_sha="$(bfs_fork_sha TENSORRT_CP314T_SHA256 linux_x86_64)"
        if [ -z "$tensorrt_sha" ]; then
            echo -e "${YELLOW}  NOTE: no prebuilt tensorrt wheel for ${trt_abi}/linux_x86_64. TensorRT acceleration unavailable; segmentation falls back to plain PyTorch.${NC}"
        else
            tensorrt_url="${tensorrt_release}/tensorrt-${BFS_TENSORRT_CP314_VERSION}-cp314-${trt_abi}-linux_x86_64.whl"
            echo -e "${BLUE}  Pre-installing tensorrt ${BFS_TENSORRT_CP314_VERSION} (${trt_abi}/linux_x86_64)...${NC}"
            if ! install_verified_wheel "tensorrt_${trt_abi}" "$tensorrt_url" "$tensorrt_sha" --extra-index-url "$NVIDIA_PYPI_INDEX"; then
                echo -e "${YELLOW}  WARNING: tensorrt ${trt_abi} wheel install failed (non-fatal).${NC}"
            fi
        fi
    else
        # py3.13 / 3.14 path: upstream wheels exist for both packages.
        echo -e "${BLUE}  Installing TensorRT stack (onnx, tensorrt)...${NC}"
        if ! uv pip install "onnx>=1.17" "tensorrt==11.4.0.106" \
            --extra-index-url "$NVIDIA_PYPI_INDEX" \
            --index-strategy unsafe-best-match; then
            echo -e "${YELLOW}  WARNING: TensorRT stack install failed — continuing without it. Segmentation and label-free fall back to plain PyTorch (slower, still correct).${NC}"
        fi
    fi
fi

# Meta's dinov3: the backbone code for Cellpose cpdino / cpdino-vitb models (the [cpdino]
# extra). Not on PyPI, so it installs from the pinned archive (no git needed), exactly as
# bfs2_installer.py's _install_cpdino_backbone does; keep the SHA equal to DINOV3_ARCHIVE_URL.
# Non-fatal: without it only cpdino models fail to load.
echo -e "${BLUE}  Installing dinov3 (Cellpose cpdino backbone)...${NC}"
if ! uv pip install "https://github.com/facebookresearch/dinov3/archive/346f38fee679c56a6888f91c51670fae61d364e0.zip"; then
    echo -e "${YELLOW}  WARNING: dinov3 install failed - Cellpose cpdino models will not load; cpsam and other models are unaffected.${NC}"
fi

# -----------------------------------------------------------------------------
# Step 7a: Copy models bundle (if provided)
# -----------------------------------------------------------------------------
if [ -n "$MODELS_PATH" ]; then
    echo ""
    echo -e "${BLUE}  Copying models bundle from ${MODELS_PATH}...${NC}"

    MODELS_STAGE="$(mktemp -d -t bfs2-models-XXXXXX)"
    cleanup_models_stage() { rm -rf "$MODELS_STAGE"; }
    trap cleanup_models_stage EXIT

    # An https:// or s3:// value is the URL of a models .zip: download it, then use it like a local zip.
    if [[ "${MODELS_PATH,,}" == @(http://*|https://*|s3://*) ]]; then
        MODELS_URL="$MODELS_PATH"
        if [[ "${MODELS_URL,,}" == s3://* ]]; then
            s3_rest="${MODELS_URL:5}"
            s3_bucket="${s3_rest%%/*}"
            s3_key="${s3_rest#*/}"
            if [ -z "$s3_bucket" ] || [ "$s3_bucket" = "$s3_rest" ]; then
                echo -e "${RED}  ERROR: Invalid S3 URL for models: ${MODELS_PATH} (expected s3://bucket/path/models.zip or s3://bucket/path/models/)${NC}"
                exit 1
            fi
            MODELS_URL="https://${s3_bucket}.s3.amazonaws.com/${s3_key// /%20}"
            [ -n "$s3_key" ] || MODELS_URL="https://${s3_bucket}.s3.amazonaws.com/"
        fi
        url_path="${MODELS_URL%%[?#]*}"
        MODELS_ZIP_EXTRACT="$MODELS_STAGE/extract"
        mkdir -p "$MODELS_ZIP_EXTRACT"
        if [[ "$url_path" == */ ]]; then
            # A folder URL: fetch SHA256SUMS, then every file it lists, checking each hash.
            echo -e "${BLUE}  Downloading models manifest from ${MODELS_URL}SHA256SUMS...${NC}"
            if ! curl -fsSL --retry 3 -o "$MODELS_STAGE/SHA256SUMS" "${MODELS_URL}SHA256SUMS"; then
                echo -e "${RED}  ERROR: Could not read ${MODELS_URL}SHA256SUMS. The models folder URL must end in / and hold a SHA256SUMS file (an s3:// bucket must be public).${NC}"
                exit 1
            fi
            if command -v sha256sum &> /dev/null; then
                hash_cmd=(sha256sum)
            elif command -v shasum &> /dev/null; then
                hash_cmd=(shasum -a 256)
            else
                echo -e "${RED}  ERROR: sha256sum or shasum is required to verify a downloaded models folder.${NC}"
                exit 1
            fi
            models_total=$(grep -c '[^[:space:]]' "$MODELS_STAGE/SHA256SUMS" || true)
            if [ "${models_total:-0}" -eq 0 ]; then
                echo -e "${RED}  ERROR: SHA256SUMS lists no files: ${MODELS_URL}SHA256SUMS${NC}"
                exit 1
            fi
            models_i=0
            while IFS= read -r line || [ -n "$line" ]; do
                line="${line%$'\r'}"
                [ -z "${line//[[:space:]]/}" ] && continue
                if [[ ! "$line" =~ ^([0-9a-fA-F]{64})\ [\ \*](.+)$ ]]; then
                    echo -e "${RED}  ERROR: Unreadable line in SHA256SUMS: ${line:0:80}${NC}"
                    exit 1
                fi
                want="${BASH_REMATCH[1],,}"
                rel="${BASH_REMATCH[2]}"
                case "/$rel/" in
                    //*|*/../*|*\\*|*//*|[A-Za-z]:*)
                        echo -e "${RED}  ERROR: Unsafe path in SHA256SUMS: ${rel}${NC}"
                        exit 1
                        ;;
                esac
                models_i=$((models_i + 1))
                echo -e "${BLUE}  [${models_i}/${models_total}] ${rel}${NC}"
                mkdir -p "$MODELS_ZIP_EXTRACT/models/$(dirname "$rel")"
                rel_enc="${rel//%/%25}"; rel_enc="${rel_enc// /%20}"; rel_enc="${rel_enc//#/%23}"; rel_enc="${rel_enc//\?/%3F}"
                if ! curl -fsSL --retry 3 -o "$MODELS_ZIP_EXTRACT/models/$rel" "${MODELS_URL}${rel_enc}"; then
                    echo -e "${RED}  ERROR: Could not download ${MODELS_URL}${rel_enc}${NC}"
                    exit 1
                fi
                got="$("${hash_cmd[@]}" "$MODELS_ZIP_EXTRACT/models/$rel" | cut -d' ' -f1)"
                if [ "$got" != "$want" ]; then
                    echo -e "${RED}  ERROR: Checksum mismatch for ${rel}. The upload may be incomplete or SHA256SUMS out of date.${NC}"
                    exit 1
                fi
            done < "$MODELS_STAGE/SHA256SUMS"
            MODELS_PATH="$MODELS_ZIP_EXTRACT"
        elif [[ "${url_path,,}" != *.zip ]]; then
            echo -e "${RED}  ERROR: Models URL must point to a .zip archive, or end in / for a folder: ${MODELS_PATH}${NC}"
            exit 1
        else
            echo -e "${BLUE}  Downloading models from ${MODELS_URL}...${NC}"
            if ! curl -fSL --retry 3 -o "$MODELS_STAGE/models-download.zip" "$MODELS_URL"; then
                echo -e "${RED}  ERROR: Could not download the models archive. Check the URL (an s3:// bucket must be public), or download it yourself and pass the .zip.${NC}"
                exit 1
            fi
            MODELS_PATH="$MODELS_STAGE/models-download.zip"
        fi
    fi

    if [ ! -e "$MODELS_PATH" ]; then
        echo -e "${RED}  ERROR: Models path does not exist: ${MODELS_PATH}${NC}"
        exit 1
    fi

    if [ -f "$MODELS_PATH" ]; then
        case "${MODELS_PATH,,}" in
            *.zip)
                if ! command -v unzip &> /dev/null; then
                    echo -e "${RED}  ERROR: unzip is required to extract zip archives. Install it or pass a folder.${NC}"
                    exit 1
                fi
                # Validate zip members to prevent path traversal (zip-slip).
                while IFS= read -r member; do
                    case "$member" in
                        /*|*..*)
                            echo -e "${RED}  ERROR: Zip archive contains unsafe path: ${member}${NC}"
                            exit 1
                            ;;
                    esac
                done < <(unzip -Z1 "$MODELS_PATH" 2>/dev/null)
                # A downloaded zip sits in MODELS_STAGE, so extract beside it, not over it.
                MODELS_ZIP_EXTRACT="${MODELS_ZIP_EXTRACT:-$MODELS_STAGE}"
                unzip -q "$MODELS_PATH" -d "$MODELS_ZIP_EXTRACT"
                SCAN_ROOT="$MODELS_ZIP_EXTRACT"
                ;;
            *)
                echo -e "${RED}  ERROR: Unsupported archive format (only .zip is supported). Unpack manually and pass the folder.${NC}"
                exit 1
                ;;
        esac
    else
        SCAN_ROOT="$MODELS_PATH"
    fi

    # Locate the models/ subfolder — top-level first, then recursive fallback
    # for wrapped archives like BFS/models/... or bundle/models/...
    if [ -d "$SCAN_ROOT/models" ]; then
        MODELS_SRC="$SCAN_ROOT/models"
    elif [ -d "$SCAN_ROOT/Models" ]; then
        MODELS_SRC="$SCAN_ROOT/Models"
    else
        MODELS_SRC=$(find "$SCAN_ROOT" -maxdepth 3 -type d -iname "models" 2>/dev/null | head -1)
        MODELS_SRC="${MODELS_SRC:-$SCAN_ROOT}"
    fi

    MODELS_DST="${REPO_ROOT}/models"
    mkdir -p "$MODELS_DST"
    # Skip the cp when the user points MODELS_PATH at the repo's own models/
    # tree — `cp -R src/. src/` errors out with "cannot copy a directory into
    # itself", masking the fact that the bundle is already in place.
    src_real="$(cd "$MODELS_SRC" && pwd -P)"
    dst_real="$(cd "$MODELS_DST" && pwd -P)"
    if [ "$src_real" = "$dst_real" ]; then
        echo -e "${BLUE}  Models already at ${MODELS_DST}; skipping copy${NC}"
    else
        cp -R "$MODELS_SRC"/. "$MODELS_DST"/
        echo -e "${GREEN}  Models copied to ${MODELS_DST}${NC}"
    fi

    for role in nuclei cell; do
        role_dir="$MODELS_DST/segmentation_models/$role"
        if [ -d "$role_dir" ]; then
            count=$(find "$role_dir" -mindepth 1 -maxdepth 1 ! -name '.*' | wc -l)
            echo -e "${BLUE}    Found ${count} ${role} cellpose model(s)${NC}"
        fi
    done

    cleanup_models_stage
    trap - EXIT
fi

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

    # CP3 always runs on Python 3.12 (CP3_PYTHON in bfs2_installer.py), whatever the main
    # env uses. Cellpose 3 caps numpy<2.1 and numpy 2.0.x ships wheels only through cp312,
    # so on 3.13, 3.14 or 3.14t the cap forces a from-source numpy build.
    CP3_PYTHON="3.12"
    echo -e "${BLUE}  Creating .venv-cp3 with Python ${CP3_PYTHON}...${NC}"
    uv venv --python "$CP3_PYTHON" .venv-cp3

    # Install Cellpose 3.x and dependencies in CP3 environment
    echo -e "${BLUE}  Installing Cellpose 3 in .venv-cp3...${NC}"

    # Install packages - cellpose<4.0 gets Cellpose 3.x
    uv pip install --python .venv-cp3 --only-binary numpy,scipy,scikit-image,numba "cellpose>=3.0,<4.0" bioio tifffile numpy psutil requests

    # Install PyTorch for GPU support if requested, from the cu134 index the main install
    # used (the driver was checked there).
    if [ "$INSTALL_GPU" = true ]; then
        echo -e "${BLUE}  Installing PyTorch with CUDA for CP3...${NC}"
        # Same pins as PYTORCH_PINS in bfs2_installer.py.
        TORCH_SPEC="torch==2.15.0 torchvision==0.29.2"
        # shellcheck disable=SC2086  # TORCH_SPEC is intentionally word-split
        # --reinstall-package: the Cellpose 3 install above already pulled torch from PyPI,
        # which satisfies torch==2.15.0, so without it uv keeps that build instead of the
        # one from $TORCH_CUDA_INDEX. bfs2_installer.py does the same.
        uv pip install --python .venv-cp3 $TORCH_SPEC --index-url "$TORCH_CUDA_INDEX" --reinstall-package torch --reinstall-package torchvision
        # TensorRT for denoise_use_tensorrt: the denoise engine is built INSIDE this env, so
        # tensorrt and onnx must be importable here. Non-fatal, as in bfs2_installer.py.
        echo -e "${BLUE}  Installing TensorRT stack (onnx, tensorrt) in CP3 environment...${NC}"
        if ! uv pip install --python .venv-cp3 "onnx>=1.17" "tensorrt==11.4.0.106" --extra-index-url "https://pypi.nvidia.com" --index-strategy unsafe-best-match; then
            echo -e "${YELLOW}  Warning: TensorRT install in .venv-cp3 failed - denoising will run on plain PyTorch.${NC}"
        fi
    else
        echo -e "${BLUE}  Installing PyTorch CPU-only for CP3...${NC}"
        uv pip install --python .venv-cp3 torch==2.15.0 torchvision==0.29.2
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
        print('  GPU device: ' + cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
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
    import sysconfig
    build = 'free-threading build' if sysconfig.get_config_var('Py_GIL_DISABLED') else 'standard build'
    print(f'  GIL: {gil_status} ({build})')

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

# Clean up the temporary uv cache. NOT .uv-python: when uv downloaded the interpreter,
# that directory IS the base Python .venv and .venv-cp3 run on.
for tmp_dir in .uv-cache; do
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
