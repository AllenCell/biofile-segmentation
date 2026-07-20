#!/usr/bin/env python3
"""Sync dependency files from pyproject.toml (the single source of truth).

Regenerates:
  - install/environments/environment-bfs2.yml          (CPU conda env)
  - install/environments/environment-bfs2-gpu.yml      (GPU conda env, cu132 default)
  - install/environments/environment-bfs2-gpu-cu130.yml (GPU conda env, cu130 fallback)
  - install/environments/environment-cp3.yml           (CP3 denoising env)
  - requirements-dev.txt   (from [project.optional-dependencies.dev])
  - requirements-docs.txt  (from [project.optional-dependencies.docs])
  - requirements-gpu.txt   (from [project.optional-dependencies.gpu])
  - locked/py313-linux.txt    (uv pip compile, full-resolve hash-free)
  - locked/py313-windows.txt
  - locked/py314-linux.txt
  - locked/py314-windows.txt
  - requirements.txt       (auto-alias: copy of locked/py313-linux.txt for
                            backwards compat with installer + docs that
                            reference the historical default)

PyTorch is installed via pip inside each conda env (not via conda), pulling from
download.pytorch.org wheel indices. PyTorch upstream stopped publishing conda
packages after 2.5.1; pip-inside-conda is the supported path for torch>=2.6.

NOT regenerated (manually curated):
  - requirements-ci.txt   — curated subset with exact pins
  - requirements-cp3.txt  — separate cellpose 3 pins (different dep tree)

Usage:
  python scripts/sync_deps.py                    # regenerate all (incl. locks)
  python scripts/sync_deps.py --check            # exit 1 if files would change
  python scripts/sync_deps.py --skip-locks       # skip the uv-pip-compile step
  python scripts/sync_deps.py --check --skip-locks  # what CI runs

CI uses --check --skip-locks because lockfile content depends on the live
PyPI index + the installed uv version, which would cause spurious drift on
any unrelated transitive dep release. The deterministic templated files
(conda YAMLs + requirements-{dev,docs,gpu}.txt) are still verified to stay
in sync with pyproject pin ranges.
"""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PYPROJECT = REPO / "pyproject.toml"
ENV_DIR = REPO / "install" / "environments"
REQ_DIR = REPO / "install" / "requirements"
LOCKED_DIR = REQ_DIR / "locked"

# Extras included in the resolved production lockfiles. Excludes dev/docs/gui/
# beaker/installer (build-time only). Also excludes `tensorrt`: NVIDIA ships
# tensorrt-cu13/-libs as sdist download-stubs that fail to build under
# `uv pip compile`, so the TRT stack is installed by a dedicated installer step
# (bfs2_installer.py:_install_tensorrt_stack), not the locked resolve — adding
# it here would break lock regeneration on every target. Matches the functional
# surface the historical pip-freeze requirements.txt covered.
LOCK_EXTRAS = [
    "gpu",
    "label-free",
    "features",
    "analytics",
    "logging",
    "fastapi",
    "pydantic",
]

# (output filename, python version, uv --python-platform tag).
# manylinux_2_34 is the floor for current cupy/pyqt6 wheels; win_amd64 is the
# only Windows tag we ship for.
LOCK_TARGETS = [
    ("py313-linux.txt", "3.13", "x86_64-manylinux_2_34"),
    ("py313-windows.txt", "3.13", "x86_64-pc-windows-msvc"),
    ("py314-linux.txt", "3.14", "x86_64-manylinux_2_34"),
    ("py314-windows.txt", "3.14", "x86_64-pc-windows-msvc"),
]

# Copied verbatim over requirements.txt so the historical default (used by
# install/build_installer.py:123 and docs that say `pip install -r
# requirements.txt`) keeps resolving the same set of pins.
DEFAULT_LOCK_FILENAME = "py313-linux.txt"

# Extra index for torch+cu132 wheels (default GPU build). Emitted into each
# lockfile via --emit-index-url so downstream `pip install -r ...` finds the
# right wheels without the caller needing to remember the flag.
PYTORCH_CU132_INDEX = "https://download.pytorch.org/whl/cu132"


def parse_pyproject() -> dict:
    with open(PYPROJECT, "rb") as f:
        return tomllib.load(f)


def parse_dep(dep: str) -> tuple[str, str]:
    """Parse 'package>=1.2' into ('package', '>=1.2')."""
    m = re.match(r"^([a-zA-Z0-9_-]+(?:\[[a-zA-Z0-9_,-]+\])?)\s*(.*)", dep)
    if not m:
        return dep, ""
    return m.group(1), m.group(2).strip()


def deps_dict(deps: list[str]) -> dict[str, str]:
    """Convert dependency list to {name: version_spec} dict."""
    result = {}
    for dep in deps:
        pkg, ver = parse_dep(dep)
        # Strip environment markers like '; python_version >= "3.9"'
        ver = re.sub(r"\s*;.*$", "", ver)
        result[pkg] = ver
    return result


# ---------------------------------------------------------------------------
# Conda YAML generators
# ---------------------------------------------------------------------------


def _analytics_pip_lines(opt: dict) -> str:
    """Render the analytics extra as indented conda pip-section lines.

    Derives from pyproject's [analytics] extra so the Data Viewer deps
    (plotly, dash, pywebview, dash-mantine-components, dash-iconify,
    dash-ag-grid) stay in sync instead of being hardcoded. Lines are
    indented to match the surrounding f-string block so textwrap.dedent
    still finds the common 4-space prefix.
    """
    analytics_deps = deps_dict(opt.get("analytics", []))
    return "\n".join(f"          - {pkg}{ver}" for pkg, ver in analytics_deps.items())


def generate_env_bfs2_cpu(core: dict[str, str], opt: dict) -> str:
    """Generate CPU-only conda environment YAML."""
    gpu_deps = deps_dict(opt.get("gpu", []))

    # Torch version from gpu optional deps (used for CPU too)
    torch_ver = gpu_deps.get("torch", ">=2.11")
    torchvision_ver = gpu_deps.get("torchvision", ">=0.26")

    analytics_block = _analytics_pip_lines(opt)

    lines = textwrap.dedent(f"""\
    # BFS2 Main Environment (CPU-only)
    # AUTO-GENERATED from pyproject.toml by scripts/sync_deps.py
    # Do not edit manually — run: python scripts/sync_deps.py
    #
    # Install with: conda env create -f install/environments/environment-bfs2.yml
    # Activate with: conda activate bfs2

    name: bfs2
    channels:
      - conda-forge
      - defaults

    dependencies:
      # Python
      - python=3.13

      # Core scientific computing
      - numpy{core.get("numpy", "")}
      - pandas{core.get("pandas", "")}
      - scipy{core.get("scipy", "")}
      - scikit-image{core.get("scikit-image", "")}
      - scikit-learn{core.get("scikit-learn", "")}
      - matplotlib>=3.10

      # Image I/O
      - tifffile{core.get("tifffile", "")}
      - imagecodecs{core.get("imagecodecs", "")}
      - h5py>=3.15

      # Data processing
      - dask{core.get("dask", "")}
      - xarray{core.get("xarray", "")}
      - zarr{core.get("zarr", "")}
      - numcodecs>=0.16

      # Utilities
      - tqdm{core.get("tqdm", "")}
      - psutil{core.get("psutil", "")}
      - pyyaml{core.get("pyyaml", "")}
      - joblib{core.get("joblib", "")}
      - networkx{core.get("networkx", "")}
      - natsort{core.get("natsort", "")}

      # Pip dependencies
      - pip
      - pip:
          # PyTorch (CPU build — installed via pip because torch>=2.6 is no
          # longer published to conda channels)
          - --extra-index-url https://download.pytorch.org/whl/cpu
          - torch{torch_ver}
          - torchvision{torchvision_ver}

          # Napari + PyQt6 — installed via pip because conda-forge's napari
          # feedstock pins pyqt<6.0 (napari-base 0.7.0 pyhc364b38_1 metadata),
          # making conda-side pyqt>=6.10 unsatisfiable.
          - napari{core.get("napari", "")}
          - PyQt6{core.get("pyqt6", "")}

          # Cellpose 4 (for segmentation)
          - cellpose{core.get("cellpose", "")}

          # Organelle segmentation
          - nellie{core.get("nellie", "")}

          # Image processing
          - opencv-python-headless{core.get("opencv-python-headless", "")}

          # Image I/O (bioio ecosystem)
          - bioio{core.get("bioio", "")}
          - bioio-nd2{core.get("bioio-nd2", "")}
          - bioio-czi{core.get("bioio-czi", "")}
          - bioio-tifffile{core.get("bioio-tifffile", "")}
          - bioio-ome-zarr{core.get("bioio-ome-zarr", "")}
          - bioio-ome-tiff{core.get("bioio-ome-tiff", "")}
          - ome-zarr{core.get("ome-zarr", "")}
          - ome-types{core.get("ome-types", "")}

          # Feature extraction
          - cp_measure{core.get("cp_measure", "")}

          # GUI and visualization
          - streamlit{core.get("streamlit", "")}
          - magicgui{core.get("magicgui", "")}
          - vispy{core.get("vispy", "")}
          - napari-ome-zarr{core.get("napari-ome-zarr", "")}

          # Tracking
          - btrack>=0.7

          # CLI and utilities
          - fire{core.get("fire", "")}
          - typer>=0.24
          - pydantic>=2.12

          # Structured logging
          - structlog>=25.5

          # FastAPI (optional service layer)
          - fastapi>=0.133
          - uvicorn>=0.41

          # Analytics
{analytics_block}

    # For GPU acceleration, use install/environments/environment-bfs2-gpu.yml instead
    """)
    return lines


_GPU_CUDA_VARIANTS = {
    "cu132": {
        "cuda_tag": "cu132",
        "env_name": "bfs2-gpu",
        "dep_group": "gpu",
        "driver_blurb": "CUDA 13.2 — needs NVIDIA driver R580+",
        "extra_note": "",
    },
    "cu130": {
        "cuda_tag": "cu130",
        "env_name": "bfs2-gpu-cu130",
        "dep_group": "gpu-cu130",
        "driver_blurb": "CUDA 13.0 fallback for NVIDIA driver R570–R579",
        "extra_note": (
            "Torch is one minor behind the cu132 default because PyTorch "
            "upstream does not ship cp313 wheels for torch 2.12+cu130."
        ),
    },
}


def generate_env_bfs2_gpu(core: dict[str, str], opt: dict, variant: str = "cu132") -> str:
    """Generate GPU-accelerated conda environment YAML for the given CUDA variant."""
    cfg = _GPU_CUDA_VARIANTS[variant]
    cuda_tag = cfg["cuda_tag"]
    env_name = cfg["env_name"]
    dep_group = cfg["dep_group"]
    driver_blurb = cfg["driver_blurb"]
    extra_note = cfg["extra_note"]

    gpu_deps = deps_dict(opt.get(dep_group, []))
    feat_deps = deps_dict(opt.get("features", []))
    compile_deps = deps_dict(opt.get("compile", []))

    torch_ver = gpu_deps.get("torch", ">=2.11")
    torchvision_ver = gpu_deps.get("torchvision", ">=0.26")
    cupy_ver = gpu_deps.get("cupy-cuda13x", "==14.0.1")
    nvcomp_ver = gpu_deps.get("nvidia-nvcomp-cu13", ">=5.1")
    triton_win_ver = compile_deps.get("triton-windows", "==3.7.0.post26")

    analytics_block = _analytics_pip_lines(opt)

    yaml_filename = f"environment-{env_name}.yml"

    # Indent each note line to match the surrounding f-string block so
    # textwrap.dedent below still finds a common 4-space prefix.
    extra_note_block = f"    # Note: {extra_note}\n    #\n" if extra_note else ""

    lines = textwrap.dedent(f"""\
    # BFS2 Main Environment (GPU-accelerated, {driver_blurb})
    # AUTO-GENERATED from pyproject.toml by scripts/sync_deps.py
    # Do not edit manually — run: python scripts/sync_deps.py
    #
{extra_note_block}    # Install with: conda env create -f install/environments/{yaml_filename}
    # Activate with: conda activate {env_name}

    name: {env_name}
    channels:
      - conda-forge
      - defaults

    dependencies:
      # Python
      - python=3.13

      # Core scientific computing
      - numpy{core.get("numpy", "")}
      - pandas{core.get("pandas", "")}
      - scipy{core.get("scipy", "")}
      - scikit-image{core.get("scikit-image", "")}
      - scikit-learn{core.get("scikit-learn", "")}
      - matplotlib>=3.10

      # Image I/O
      - tifffile{core.get("tifffile", "")}
      - imagecodecs{core.get("imagecodecs", "")}
      - h5py>=3.15

      # Data processing
      - dask{core.get("dask", "")}
      - xarray{core.get("xarray", "")}
      - zarr{core.get("zarr", "")}
      - numcodecs>=0.16

      # Utilities
      - tqdm{core.get("tqdm", "")}
      - psutil{core.get("psutil", "")}
      - pyyaml{core.get("pyyaml", "")}
      - joblib{core.get("joblib", "")}
      - networkx{core.get("networkx", "")}
      - natsort{core.get("natsort", "")}

      # Pip dependencies
      - pip
      - pip:
          # PyTorch GPU build ({driver_blurb}) — installed via pip because
          # torch>=2.6 is no longer published to conda channels
          - --extra-index-url https://download.pytorch.org/whl/{cuda_tag}
          - torch{torch_ver}
          - torchvision{torchvision_ver}

          # Napari + PyQt6 — installed via pip because conda-forge's napari
          # feedstock pins pyqt<6.0 (napari-base 0.7.0 pyhc364b38_1 metadata),
          # making conda-side pyqt>=6.10 unsatisfiable.
          - napari{core.get("napari", "")}
          - PyQt6{core.get("pyqt6", "")}

          # GPU acceleration
          - cupy-cuda13x{cupy_ver}
          - nvidia-nvcomp-cu13{nvcomp_ver}

          # Triton kernel backend for torch.compile / TensorRT inductor on
          # Windows (torch pins triton Linux-only; PyPI ships no Windows triton).
          - triton-windows{triton_win_ver} ; platform_system == 'Windows'

          # Cellpose 4 (for segmentation, will use GPU automatically)
          - cellpose{core.get("cellpose", "")}

          # Organelle segmentation
          - nellie{core.get("nellie", "")}

          # Image processing
          - opencv-python-headless{core.get("opencv-python-headless", "")}

          # Image I/O (bioio ecosystem)
          - bioio{core.get("bioio", "")}
          - bioio-nd2{core.get("bioio-nd2", "")}
          - bioio-czi{core.get("bioio-czi", "")}
          - bioio-tifffile{core.get("bioio-tifffile", "")}
          - bioio-ome-zarr{core.get("bioio-ome-zarr", "")}
          - bioio-ome-tiff{core.get("bioio-ome-tiff", "")}
          - ome-zarr{core.get("ome-zarr", "")}
          - ome-types{core.get("ome-types", "")}

          # Feature extraction
          - cp_measure{core.get("cp_measure", "")}
          - centrosome{feat_deps.get("centrosome", ">=1.3")}
          - mahotas{feat_deps.get("mahotas", ">=1.4")}

          # GUI and visualization
          - streamlit{core.get("streamlit", "")}
          - magicgui{core.get("magicgui", "")}
          - vispy{core.get("vispy", "")}
          - napari-ome-zarr{core.get("napari-ome-zarr", "")}

          # Tracking
          - btrack>=0.7

          # CLI and utilities
          - fire{core.get("fire", "")}
          - typer>=0.24
          - pydantic>=2.12

          # Structured logging
          - structlog>=25.5

          # FastAPI (optional service layer)
          - fastapi>=0.133
          - uvicorn>=0.41

          # Analytics
{analytics_block}

    # GPU Requirements:
    # - NVIDIA GPU with compute capability >= 6.0 (Pascal or newer)
    # - {driver_blurb}
    # - At least 6GB VRAM recommended for typical datasets
    # - For large 3D volumes, 8GB+ VRAM recommended
    """)
    return lines


def generate_env_cp3(core: dict[str, str], opt: dict) -> str:
    """Generate Cellpose 3 denoising conda environment YAML (cu132 default)."""
    gpu_deps = deps_dict(opt.get("gpu", []))
    torch_ver = gpu_deps.get("torch", ">=2.11")
    torchvision_ver = gpu_deps.get("torchvision", ">=0.26")

    lines = textwrap.dedent(f"""\
    # Cellpose 3 Environment for BFS2 Denoising
    # AUTO-GENERATED from pyproject.toml by scripts/sync_deps.py
    # Do not edit manually — run: python scripts/sync_deps.py
    #
    # Install with: conda env create -f install/environments/environment-cp3.yml
    # Activate with: conda activate bfs2-cp3

    name: bfs2-cp3
    channels:
      - conda-forge
      - defaults

    dependencies:
      # Python 3.12 (NOT 3.13): Cellpose 3 caps numpy<2.1, which has no cp313
      # wheel (numpy 2.0.2 stops at cp312), so 3.13 forces a from-source numpy
      # build that fails on Windows. Matches requirements-cp3.txt / the installer.
      - python=3.12

      # Core scientific computing
      - numpy>=2.0,<2.1
      - scipy{core.get("scipy", "")}
      - scikit-image{core.get("scikit-image", "")}

      # Image I/O (minimal set for denoising)
      - tifffile{core.get("tifffile", "")}

      # Utilities
      - tqdm{core.get("tqdm", "")}
      - psutil{core.get("psutil", "")}

      # Pip dependencies
      - pip
      - pip:
          # PyTorch GPU build (CUDA 13.2, matches main env) — installed via pip
          # because torch>=2.6 is no longer published to conda channels
          - --extra-index-url https://download.pytorch.org/whl/cu132
          - torch{torch_ver}
          - torchvision{torchvision_ver}

          # Cellpose 3 (pinned to 3.x to avoid conflicts with CP4)
          - cellpose>=3.1,<4.0

          # BioIO readers (for ND2/CZI input)
          - bioio{core.get("bioio", "")}
          - bioio-nd2{core.get("bioio-nd2", "")}
          - bioio-czi{core.get("bioio-czi", "")}
          - bioio-ome-tiff{core.get("bioio-ome-tiff", "")}

    # This environment is ONLY for denoising operations.
    # BFS2 calls it as a subprocess via denoise_cp3_runner.py
    # Do NOT use this environment for the main BFS2 pipeline or GUI
    """)
    return lines


# ---------------------------------------------------------------------------
# Requirements file generators
# ---------------------------------------------------------------------------


def generate_requirements_dev(opt: dict) -> str:
    """Generate requirements-dev.txt from optional deps."""
    dev_deps = opt.get("dev", [])
    lines = [
        "# Development and Testing Dependencies",
        "# AUTO-GENERATED from pyproject.toml by scripts/sync_deps.py",
        "# Do not edit manually — run: python scripts/sync_deps.py",
        "",
        "# Testing Framework",
    ]
    for dep in dev_deps:
        pkg, ver = parse_dep(dep)
        if pkg in ("ruff", "mypy", "pre-commit"):
            continue  # add these in the Code Quality section
        lines.append(f"{pkg}{ver}")

    lines.extend(
        [
            "",
            "# Runtime deps needed for critical integration tests",
            "fastapi>=0.133",
            "duckdb>=1.4",
            "",
            "# Code Quality",
        ]
    )
    for dep in dev_deps:
        pkg, ver = parse_dep(dep)
        if pkg in ("ruff", "mypy"):
            lines.append(f"{pkg}{ver}")
    lines.extend(
        [
            "",
            "# Coverage Tools",
            "coverage>=7.3.0",
            "codecov>=2.1.13",
            "",
            "# Documentation (dev mode)",
            "-r requirements-docs.txt",
            "",
            "# Optional: Pre-commit hooks",
        ]
    )
    for dep in dev_deps:
        pkg, ver = parse_dep(dep)
        if pkg == "pre-commit":
            lines.append(f"{pkg}{ver}")
    lines.extend(
        [
            "",
            "# Optional: Jupyter for interactive testing",
            "ipython>=8.14.0",
            "jupyter>=1.0.0",
        ]
    )
    return "\n".join(lines) + "\n"


def generate_requirements_docs(opt: dict) -> str:
    """Generate requirements-docs.txt from optional deps."""
    docs_deps = opt.get("docs", [])
    lines = [
        "# Documentation build dependencies",
        "# AUTO-GENERATED from pyproject.toml by scripts/sync_deps.py",
        "# Do not edit manually — run: python scripts/sync_deps.py",
        "",
        "# MkDocs with Material theme",
    ]
    for dep in docs_deps:
        pkg, ver = parse_dep(dep)
        lines.append(f"{pkg}{ver}")

    lines.extend(
        [
            "mkdocs-exclude>=1.0.2",
            "",
            "# PDF generation",
            "markdown>=3.4.0",
            "weasyprint>=59.0",
            "",
            "# Optional: Better code highlighting",
            "Pygments>=2.15.0",
        ]
    )
    return "\n".join(lines) + "\n"


def generate_requirements_gpu(opt: dict) -> str:
    """Generate requirements-gpu.txt from optional deps."""
    gpu_deps = opt.get("gpu", [])
    d = deps_dict(gpu_deps)

    lines = [
        "# BFS2 GPU Requirements",
        "# AUTO-GENERATED from pyproject.toml by scripts/sync_deps.py",
        "# Do not edit manually — run: python scripts/sync_deps.py",
        "#",
        "# Installation Options:",
        "#   pip install -r install/requirements/requirements.txt -r install/requirements/requirements-gpu.txt",
        "#   uv pip install -r install/requirements/requirements.txt -r install/requirements/requirements-gpu.txt",
        "#",
        "# Check your CUDA version: nvidia-smi",
        "",
        "# GPU array operations (CUDA 13.x)",
        f"cupy-cuda13x{d.get('cupy-cuda13x', '==14.0.1')}",
        "",
        "# GPU compression codec",
        f"nvidia-nvcomp-cu13{d.get('nvidia-nvcomp-cu13', '>=5.1')}",
        "",
        "# GPU-accelerated machine learning (RAPIDS cuML)",
        "--extra-index-url https://pypi.nvidia.com",
        "cuml-cu13>=25.10.0",
        "",
        "# Note: PyTorch with CUDA 13.x should be installed via pip:",
        "#   pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu132",
        "",
        "# GPU Requirements:",
        "# - NVIDIA GPU with compute capability >= 6.0 (Pascal or newer)",
        "# - NVIDIA driver R570 or newer (R580+ for CUDA 13.2 default; R570-R579 uses CUDA 13.0 fallback)",
        "# - At least 6GB VRAM recommended",
        "# - For large 3D volumes, 8GB+ VRAM recommended",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Lockfile resolution (uv pip compile)
# ---------------------------------------------------------------------------


def compile_lock(py_version: str, platform_tag: str, extras: list[str] | None = None) -> str:
    """Run `uv pip compile` against pyproject.toml and return the lockfile body.

    Cross-resolves dependencies for the requested Python version + platform
    without needing that interpreter installed locally. Includes the PyTorch
    cu132 index so resolved torch wheels stay GPU-flavored.
    """
    # Use the repo-relative pyproject path and cwd=REPO so the auto-generated
    # header in the lockfile doesn't embed a machine-specific absolute path
    # (otherwise every developer's regen would produce a different file).
    #
    # --index-strategy unsafe-best-match: pytorch's wheel index lists older
    # versions of common transitive deps (tqdm, etc.). uv's default ("first-
    # index") only considers each package's first-seen index, so resolution
    # fails when our pin (e.g. tqdm>=4.67) is newer than what pytorch carries.
    # Trust both indexes to consider best match across them.
    cmd = [
        "uv",
        "pip",
        "compile",
        "pyproject.toml",
        "--python-version",
        py_version,
        "--python-platform",
        platform_tag,
        "--extra-index-url",
        PYTORCH_CU132_INDEX,
        "--index-strategy",
        "unsafe-best-match",
        "--emit-index-url",
        "--quiet",
    ]
    for extra in extras or LOCK_EXTRAS:
        cmd.extend(["--extra", extra])
    # timeout=300: uv pip compile against a fresh cache can take ~30-60s per
    # target; 5min cap stops a stalled resolve from hanging CI indefinitely.
    result = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, check=False, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(
            f"uv pip compile failed for py{py_version} / {platform_tag}:\n"
            f"  cmd: {' '.join(cmd)}\n"
            f"  stderr:\n{result.stderr}"
        )
    return result.stdout


def generate_locked_files() -> dict[Path, str]:
    """Resolve all LOCK_TARGETS and return {path: content} for each."""
    files: dict[Path, str] = {}
    for filename, py_version, platform_tag in LOCK_TARGETS:
        files[LOCKED_DIR / filename] = compile_lock(py_version, platform_tag)
    return files


def generate_requirements_txt(default_lock_content: str) -> str:
    """Build install/requirements/requirements.txt from the default lock.

    Prepends a back-compat preamble so users + readers know it is an alias
    for locked/py313-linux.txt and not hand-edited.
    """
    preamble = textwrap.dedent(f"""\
        # BFS2 Pinned Requirements (Lockfile)
        # AUTO-GENERATED from pyproject.toml by scripts/sync_deps.py.
        # Do not edit manually — run: python scripts/sync_deps.py
        #
        # This file is a copy of install/requirements/locked/{DEFAULT_LOCK_FILENAME},
        # preserved at the historical path because install/build_installer.py
        # bundles it into the standalone installer and docs reference it as
        # `pip install -r install/requirements/requirements.txt`. For other
        # (python_version, platform) targets, install the matching locked/*.txt
        # directly.
        #
        """)
    return preamble + default_lock_content


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _normalize_lf(content: str) -> bytes:
    """Normalize content to LF-only newlines and encode as UTF-8 bytes."""
    return content.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def would_change(path: Path, content: str) -> bool:
    """Check if file content differs without writing. Returns True if changed.

    Compares raw bytes with LF-normalized content so CRLF drift is detected
    (``Path.read_text`` would silently normalize newlines and hide it).
    """
    if not path.exists():
        return True
    return path.read_bytes() != _normalize_lf(content)


def write_if_changed(path: Path, content: str) -> bool:
    """Write file only if content changed. Returns True if changed.

    Writes bytes with LF-normalized content so generated files keep LF endings
    even on Windows (``Path.write_text`` would translate to CRLF).
    """
    if not would_change(path, content):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_normalize_lf(content))
    return True


def main():
    check_mode = "--check" in sys.argv
    skip_locks = "--skip-locks" in sys.argv

    data = parse_pyproject()
    core_deps = data["project"]["dependencies"]
    opt_deps = data["project"].get("optional-dependencies", {})

    core = deps_dict(core_deps)

    changed_files = []

    # Generate conda environment YAMLs + template-based requirements files
    files = {
        ENV_DIR / "environment-bfs2.yml": generate_env_bfs2_cpu(core, opt_deps),
        ENV_DIR / "environment-bfs2-gpu.yml": generate_env_bfs2_gpu(core, opt_deps, "cu132"),
        ENV_DIR / "environment-bfs2-gpu-cu130.yml": generate_env_bfs2_gpu(core, opt_deps, "cu130"),
        ENV_DIR / "environment-cp3.yml": generate_env_cp3(core, opt_deps),
        REQ_DIR / "requirements-dev.txt": generate_requirements_dev(opt_deps),
        REQ_DIR / "requirements-docs.txt": generate_requirements_docs(opt_deps),
        REQ_DIR / "requirements-gpu.txt": generate_requirements_gpu(opt_deps),
    }

    # Resolved lockfiles (uv pip compile) — skippable in environments without uv
    # or for fast smoke-checks of only the templated files.
    if not skip_locks:
        locked = generate_locked_files()
        files.update(locked)
        default_lock_path = LOCKED_DIR / DEFAULT_LOCK_FILENAME
        files[REQ_DIR / "requirements.txt"] = generate_requirements_txt(locked[default_lock_path])

    for path, content in files.items():
        changed = would_change(path, content)
        if changed and not check_mode:
            write_if_changed(path, content)
        rel = path.relative_to(REPO)
        if changed:
            changed_files.append(str(rel))
            print(f"  {'would update' if check_mode else 'updated'}: {rel}")
        else:
            print(f"  ok:      {rel}")

    if changed_files:
        print(f"\n{len(changed_files)} file(s) {'out of sync' if check_mode else 'updated'}.")
        if check_mode:
            print("ERROR: Dependency files are out of sync with pyproject.toml.")
            print("Run: python scripts/sync_deps.py")
            sys.exit(1)
    else:
        print("\nAll dependency files are in sync.")

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
