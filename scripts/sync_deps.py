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
  - requirements-ci.txt    (curated package list, versions rewritten from
                            locked/py313-linux.txt so the set CI installs
                            cannot drift from the set users get)

PyTorch is installed via pip inside each conda env (not via conda), pulling from
download.pytorch.org wheel indices. PyTorch upstream stopped publishing conda
packages after 2.5.1; pip-inside-conda is the supported path for torch>=2.6.

Verified but not generated:
  - install/bfs2_installer.py CP3_PACKAGES — the installer ships as a PyInstaller
    bundle and cannot read a generated file, so its CP3 pins are diffed against
    pyproject.toml instead (see check_cp3_packages).

Usage:
  python scripts/sync_deps.py                    # regenerate all (incl. locks)
  python scripts/sync_deps.py --check            # exit 1 if files would change
  python scripts/sync_deps.py --skip-locks       # skip the uv-pip-compile step
  python scripts/sync_deps.py --check --skip-locks  # what CI runs
  python scripts/sync_deps.py --print-lock-pythons # interpreters a full sync needs

CI uses --check --skip-locks because lockfile content depends on the live
PyPI index + the installed uv version, which would cause spurious drift on
any unrelated transitive dep release. The deterministic templated files
(conda YAMLs + requirements-{dev,docs,gpu}.txt) are still verified to stay
in sync with pyproject pin ranges.
"""

from __future__ import annotations

import ast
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
INSTALLER_PY = REPO / "install" / "bfs2_installer.py"
FORK_PINS_SH = REPO / "install" / "fork_wheel_pins.sh"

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
# manylinux_2_34 is the floor for current cupy/pyside6 wheels; win_amd64 is the
# only Windows tag we ship for.
#
# No py314t target, and there cannot be one: `uv pip compile --python-version`
# only accepts a numeric version and rejects "3.14t" outright ("found `t`, which
# is not part of a valid version"). That is not just a CLI limitation — a lock
# resolves against environment markers, and `python_version` is "3.14" for both
# the GIL and free-threaded builds, so a py314t lock would be byte-identical to
# py314. What actually differs for 3.14t is wheel ABI tags (cp314 vs cp314t),
# which a requirements lockfile does not encode; the packages missing a cp314t
# wheel are handled by the fork-wheel pre-installs in bfs2_installer.py instead.
LOCK_TARGETS = [
    ("py313-linux.txt", "3.13", "x86_64-manylinux_2_34"),
    ("py313-windows.txt", "3.13", "x86_64-pc-windows-msvc"),
    ("py314-linux.txt", "3.14", "x86_64-manylinux_2_34"),
    ("py314-windows.txt", "3.14", "x86_64-pc-windows-msvc"),
]


def lock_pythons() -> list[str]:
    """The interpreter versions the locks are compiled for, one per LOCK_TARGETS version.

    compile_lock passes ``--python <ver>+gil``, and uv's pip interface never
    downloads an interpreter, so each one must already be installed. The workflows
    that run a full sync install exactly this list (``--print-lock-pythons``), so a
    new lock target cannot be added without its interpreter.
    """
    return sorted({py for _name, py, _plat in LOCK_TARGETS}, key=lambda v: tuple(int(x) for x in v.split(".")))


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


# The main conda envs' interpreter. It selects which uncapped centrosome wheel
# the pip section points at, so the two must move together.
CONDA_MAIN_PYTHON = "3.13"

# (sys_platform, platform_machine values) of the platforms an uncapped centrosome
# wheel is pinned for. CPython on x86-64 Windows reports platform_machine "AMD64";
# uv's `--python-platform x86_64-pc-windows-msvc` emulation reports "x86_64", so
# both are accepted or a uv resolve could not verify these markers.
_WIN_AMD64 = ("win32", ("AMD64", "x86_64"))
_LINUX_X86_64 = ("linux", ("x86_64",))


def _platform_marker(platform: tuple[str, tuple[str, ...]], negate: bool = False) -> str:
    """PEP 508 marker for one pinned platform, or its complement (PEP 508 has no `not`)."""
    sys_platform, machines = platform
    if negate:
        machine = " and ".join(f"platform_machine != '{m}'" for m in machines)
        return f"(sys_platform != '{sys_platform}' or ({machine}))"
    machine = " or ".join(f"platform_machine == '{m}'" for m in machines)
    return f"(sys_platform == '{sys_platform}' and ({machine}))"


def _centrosome_pip_lines(feat_deps: dict[str, str], python_minor: str = CONDA_MAIN_PYTHON) -> str:
    """Render the conda pip-section lines that install centrosome WITHOUT its pillow cap.

    Upstream centrosome declares ``pillow<12`` (#659), and pip -- which is what a
    conda env's pip section runs -- has no override mechanism, so resolving it
    from PyPI pins the env to a Pillow with ~25 open advisories. The installers
    avoid that by installing the wheels published under the -pillow12 release
    (bound rewritten out of METADATA by scripts/relax_centrosome_pillow_cap.py);
    this points conda at the SAME wheels, read from the installer's own pins so
    the URL and SHA256 cannot drift from what the installers verify.

    This couples ``conda env create`` to that release asset being reachable, by
    decision (#659). Platforms with no pinned wheel (macOS, aarch64) fall back to
    PyPI centrosome and stay on Pillow 11.x; the Pillow floor is scoped to the
    pinned platforms because it is unsatisfiable against the capped wheel.
    """
    constants = parse_installer_constants()
    abi = "cp" + python_minor.replace(".", "")
    tables = constants.get("CENTROSOME_SHA256")
    pins = tables.get(abi) if isinstance(tables, dict) else None
    if not isinstance(pins, dict) or not pins:
        raise SystemExit(
            f"ERROR: install/bfs2_installer.py pins no uncapped centrosome wheel for {abi} "
            f"(CENTROSOME_SHA256['{abi}']), but the conda envs use Python {python_minor}.\n"
            "Publish one (build-centrosome-wheels.yml) and pin it, or keep CONDA_MAIN_PYTHON in step."
        )
    release = constants["CENTROSOME_WHEEL_RELEASE"]
    version = constants["CENTROSOME_VERSION"]

    # The floor the uv paths already enforce, so conda cannot drift from it.
    overrides = parse_pyproject()["tool"]["uv"]["override-dependencies"]
    pillow_floor = next(
        (dep for dep in overrides if parse_dep(dep)[0].lower() == "pillow"),
        None,
    )
    if pillow_floor is None:
        raise SystemExit("ERROR: pyproject.toml [tool.uv] override-dependencies has no pillow floor.")

    platforms = []
    lines = [
        "          # centrosome from BFS's -pillow12 release, NOT PyPI: upstream caps",
        "          # pillow<12 and pip cannot override it (#659). Same wheels and SHA256",
        "          # pins as the installers (install/bfs2_installer.py).",
    ]
    for platform_tag, sha in pins.items():
        if platform_tag == "win_amd64":
            platform = _WIN_AMD64
        elif platform_tag.startswith("manylinux") and platform_tag.endswith("x86_64"):
            platform = _LINUX_X86_64
        else:
            raise SystemExit(f"ERROR: no conda marker for centrosome platform tag {platform_tag!r}.")
        platforms.append(platform)
        marker = _platform_marker(platform)
        wheel = f"centrosome-{version}-{abi}-{abi}-{platform_tag}.whl"
        lines.append(f"          - centrosome @ {release}/{wheel}#sha256={sha} ; {marker}")
    pinned = " or ".join(_platform_marker(p) for p in platforms)
    unpinned = " and ".join(_platform_marker(p, negate=True) for p in platforms)
    lines.append(f"          - centrosome{feat_deps.get('centrosome', '>=1.3')} ; {unpinned}")
    lines.append(f"          - {pillow_floor} ; {pinned}")
    return "\n".join(lines)


def generate_env_bfs2_cpu(core: dict[str, str], opt: dict) -> str:
    """Generate CPU-only conda environment YAML."""
    gpu_deps = deps_dict(opt.get("gpu", []))

    # Torch version from gpu optional deps (used for CPU too)
    torch_ver = gpu_deps.get("torch", ">=2.11")
    torchvision_ver = gpu_deps.get("torchvision", ">=0.26")

    feat_deps = deps_dict(opt.get("features", []))
    analytics_block = _analytics_pip_lines(opt)
    centrosome_block = _centrosome_pip_lines(feat_deps)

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
      - python={CONDA_MAIN_PYTHON}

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

          # Napari + PySide6 — installed via pip because conda-forge's napari
          # feedstock pins pyqt<6.0 (napari-base 0.7.0 pyhc364b38_1 metadata),
          # making the conda-side Qt binding unsatisfiable. PySide6 (LGPL)
          # replaces PyQt6 (GPL-3.0) for BSD-3-Clause licence compatibility.
          - napari[pyside6]{core.get("napari[pyside6]", "")}
          - PySide6{core.get("pyside6", "")}

          # Cellpose 4 (for segmentation)
          - cellpose{core.get("cellpose", "")}

          # Organelle segmentation — NOT installed here ON PURPOSE (licensing).
          # nellie declares `napari[all]`, which expands to `napari[pyqt]` and
          # pulls GPL-3.0 PyQt6 into the environment. BFS2 only uses nellie's
          # headless modules (im_info.verifier, segmentation.filtering/
          # labelling/networking) — none of which touch napari — so the plugin
          # extra is pure over-declaration upstream.
          #
          # Every nellie runtime dependency (numpy, scipy, scikit-image, nd2,
          # ome-types, pandas, matplotlib, imagecodecs, packaging, napari) is
          # already installed by this environment, so add it without deps:
          #     pip install --no-deps "nellie{core.get("nellie", "")}"
          # Remove this note and restore the plain entry once nellie moves
          # napari behind an extra upstream.

          # Image processing
          - opencv-python-headless{core.get("opencv-python-headless", "")}

          # Image I/O (bioio ecosystem)
          - bioio{core.get("bioio", "")}
          - bioio-nd2{core.get("bioio-nd2", "")}
          # CZI via pylibczirw (LGPL). The bioio-czi plugin is GPL-3.0 and is
          # opt-in only: `pip install bfs2[czi]`.
          - pylibczirw{core.get("pylibczirw", "")}
          - bioio-tifffile{core.get("bioio-tifffile", "")}
          - bioio-dv{core.get("bioio-dv", "")}
          - bioio-ome-zarr{core.get("bioio-ome-zarr", "")}
          - bioio-ome-tiff{core.get("bioio-ome-tiff", "")}
          - ome-zarr{core.get("ome-zarr", "")}
          - ome-types{core.get("ome-types", "")}

          # Feature extraction
          - cp_measure{core.get("cp_measure", "")}
{centrosome_block}

          # GUI and visualization
          - streamlit{core.get("streamlit", "")}
          - mcp{core.get("mcp", "")}
          - magicgui{core.get("magicgui", "")}
          - vispy{core.get("vispy", "")}
          - napari-ome-zarr{core.get("napari-ome-zarr", "")}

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
    centrosome_block = _centrosome_pip_lines(feat_deps)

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
      - python={CONDA_MAIN_PYTHON}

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

          # Napari + PySide6 — installed via pip because conda-forge's napari
          # feedstock pins pyqt<6.0 (napari-base 0.7.0 pyhc364b38_1 metadata),
          # making the conda-side Qt binding unsatisfiable. PySide6 (LGPL)
          # replaces PyQt6 (GPL-3.0) for BSD-3-Clause licence compatibility.
          - napari[pyside6]{core.get("napari[pyside6]", "")}
          - PySide6{core.get("pyside6", "")}

          # GPU acceleration
          - cupy-cuda13x{cupy_ver}
          - nvidia-nvcomp-cu13{nvcomp_ver}

          # Triton kernel backend for torch.compile / TensorRT inductor on
          # Windows (torch pins triton Linux-only; PyPI ships no Windows triton).
          - triton-windows{triton_win_ver} ; platform_system == 'Windows'

          # Cellpose 4 (for segmentation, will use GPU automatically)
          - cellpose{core.get("cellpose", "")}

          # Organelle segmentation — NOT installed here ON PURPOSE (licensing).
          # nellie declares `napari[all]`, which expands to `napari[pyqt]` and
          # pulls GPL-3.0 PyQt6 into the environment. BFS2 only uses nellie's
          # headless modules (im_info.verifier, segmentation.filtering/
          # labelling/networking) — none of which touch napari — so the plugin
          # extra is pure over-declaration upstream.
          #
          # Every nellie runtime dependency (numpy, scipy, scikit-image, nd2,
          # ome-types, pandas, matplotlib, imagecodecs, packaging, napari) is
          # already installed by this environment, so add it without deps:
          #     pip install --no-deps "nellie{core.get("nellie", "")}"
          # Remove this note and restore the plain entry once nellie moves
          # napari behind an extra upstream.

          # Image processing
          - opencv-python-headless{core.get("opencv-python-headless", "")}

          # Image I/O (bioio ecosystem)
          - bioio{core.get("bioio", "")}
          - bioio-nd2{core.get("bioio-nd2", "")}
          # CZI via pylibczirw (LGPL). The bioio-czi plugin is GPL-3.0 and is
          # opt-in only: `pip install bfs2[czi]`.
          - pylibczirw{core.get("pylibczirw", "")}
          - bioio-tifffile{core.get("bioio-tifffile", "")}
          - bioio-dv{core.get("bioio-dv", "")}
          - bioio-ome-zarr{core.get("bioio-ome-zarr", "")}
          - bioio-ome-tiff{core.get("bioio-ome-tiff", "")}
          - ome-zarr{core.get("ome-zarr", "")}
          - ome-types{core.get("ome-types", "")}

          # Feature extraction
          - cp_measure{core.get("cp_measure", "")}
{centrosome_block}
          - mahotas{feat_deps.get("mahotas", ">=1.4")}

          # GUI and visualization
          - streamlit{core.get("streamlit", "")}
          - mcp{core.get("mcp", "")}
          - magicgui{core.get("magicgui", "")}
          - vispy{core.get("vispy", "")}
          - napari-ome-zarr{core.get("napari-ome-zarr", "")}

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

    # Denoise TRT pins come from the SAME pyproject [tensorrt] extra the installer
    # reads (_install_cp3_tensorrt_stack -> _resolve_extra_requirements), so the
    # conda env and the installer cannot drift to different TensorRT versions.
    # torch-tensorrt is excluded on purpose: the denoise path uses the explicit
    # ONNX->engine route and it would pull a second torch resolve into this env.
    trt_deps = deps_dict(opt.get("tensorrt", []))
    onnx_ver = trt_deps.get("onnx", ">=1.17")
    trt_ver = trt_deps.get("tensorrt", ">=10.16.1,<11.2")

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
      # build that fails on Windows. Matches CP3_PYTHON in the installer.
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
          # CZI via pylibczirw (LGPL). The bioio-czi plugin is GPL-3.0 and is
          # opt-in only: `pip install bfs2[czi]`.
          - pylibczirw{core.get("pylibczirw", "")}
          - bioio-ome-tiff{core.get("bioio-ome-tiff", "")}

          # TensorRT denoise backend (denoise_use_tensorrt=True). The TRT path
          # runs INSIDE this env — denoise_cp3_runner.py is spawned by the CP3
          # interpreter — so tensorrt must be importable here and onnx is needed
          # for the export. Without them the runner falls back to plain PyTorch
          # (~2.1x slower; docs/performance-benchmark.md). torch-tensorrt is
          # deliberately omitted: denoise uses the explicit ONNX->engine route.
          # tensorrt-cu13[-libs] resolve from NVIDIA's index, not PyPI.
          - --extra-index-url https://pypi.nvidia.com
          - onnx{onnx_ver}
          - tensorrt{trt_ver}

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
    #
    # --python <ver>+gil: --python-version alone still resolves against whichever
    # interpreter uv FINDS for that version, and on a machine with a free-threaded
    # build installed that is 3.14t -- so the py314 locks demanded cp314t wheels
    # that pyside6 does not publish and the whole sync failed, on main as well as
    # on any branch. The locks target the GIL build; ask for it explicitly (uv
    # downloads it when absent).
    cmd = [
        "uv",
        "pip",
        "compile",
        "pyproject.toml",
        "--python",
        f"{py_version}+gil",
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
        # A FORCE_COLOR in the caller's environment otherwise writes ANSI codes into the lockfile.
        "--color",
        "never",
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


# CP3 pins that intentionally differ from pyproject.toml, with the reason. Everything
# else in the installer's CP3_PACKAGES must match the core pin exactly.
CP3_PIN_EXEMPTIONS = {
    "cellpose": "the CP3 env exists to run Cellpose 3; the main tree is on 4.x",
    "numpy": "cellpose 3 caps numpy<2.1 (see CP3_PYTHON)",
}


def check_cp3_packages(core: dict[str, str]) -> list[str]:
    """Report CP3 installer pins that have drifted from pyproject.toml.

    The CP3 dependency list exists in two places that must agree: the generated
    ``environment-cp3.yml`` (conda users) and ``CP3_PACKAGES`` in the installer
    (installer users). Only the first is generated, so only the first cannot drift —
    and the GPL dependency sweep had to edit the other two CP3 copies by hand, one of
    which was missed. Diffing the installer's pins against the same ``core`` table the
    YAML is rendered from closes that gap without restructuring the installer, which
    cannot read a generated file (it ships as a PyInstaller bundle).
    """
    packages = parse_installer_constants().get("CP3_PACKAGES")
    if not isinstance(packages, list):
        return ["CP3_PACKAGES missing or unreadable in install/bfs2_installer.py"]

    problems = []
    for spec in packages:
        name = re.split(r"[<>=!~\[]", str(spec), maxsplit=1)[0].strip()
        pin = str(spec)[len(name) :]
        if name in CP3_PIN_EXEMPTIONS:
            continue
        expected = core.get(name)
        if expected is None:
            problems.append(f"{name}: in CP3_PACKAGES but not a pyproject core dependency")
        elif pin != expected:
            problems.append(f"{name}: installer pins {pin!r}, pyproject.toml has {expected!r}")
    return problems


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


# ---------------------------------------------------------------------------
# Fork-wheel pins shared with install.sh
#
# install/bfs2_installer.py is the source of truth for every fork/prebuilt wheel
# version + SHA256. install.sh used to hand-copy them, with nothing enforcing
# agreement — a rebuilt wheel updated in one file and not the other would only
# surface as a hash-mismatch abort on a user's machine.
#
# Only versions, platform tags and hashes are emitted. GitHub *hosts* stay in
# install.sh on purpose: URLs pointing at the BFS repo are rewritten between
# derekthirstrup/BFS and AllenCell/biofile-segmentation by
# .github/scripts/rewrite_urls_for_*.py on every mirror sync, so a generated
# copy would be flipped back on each reverse sync and permanently fail --check.
# Fork-repo hosts (pylibczirw, aicspylibczi, opencv-python, tensorrt) are not in
# the rewriter's table, so those release URLs are safe to emit.
# ---------------------------------------------------------------------------

# Emitted as plain shell scalars.
FORK_SCALAR_CONSTANTS = [
    "PYLIBCZIRW_CP314_RELEASE",
    "PYLIBCZIRW_CP314_VERSION",
    # No AICSPYLIBCZI_* entries: BFS2 reads CZI through pylibczirw (LGPLv3) and
    # no longer imports aicspylibczi (GPL-3.0), so the installer stopped
    # pre-installing it and its fork-wheel pins were removed with it.
    "OPENCV_CP314_RELEASE",
    "OPENCV_CP314T_VERSION",
    "OPENCV_CP314T_LINUX_PLATFORM_TAG",
    "TENSORRT_CP314_RELEASE",
    "TENSORRT_CP314_VERSION",
    "TORCH_TENSORRT_VERSION",
    "TORCH_TENSORRT_LINUX_PLATFORM_TAG",
    # centrosome is the one cp_measure pre-install that IS ported to install.sh:
    # its PyPI wheels stop at cp313 on Linux too, unlike mahotas (Windows-only
    # gap), so the Linux pins have to be shared.
    "CENTROSOME_VERSION",
    "CENTROSOME_LINUX_PLATFORM_TAG",
    "CENTROSOME_CP313_LINUX_PLATFORM_TAG",
    # Unlike WHEEL_RELEASE_REPO, this host is NOT rewritten between the personal
    # repo and the AllenCell mirror (the rewriters match github.com/
    # derekthirstrup/BFS, which this is not), so it is safe to generate — and
    # generating it is what stops install.sh drifting from the .exe.
    "PUBLIC_WHEEL_REPO",
]

# Emitted into the bfs_fork_sha lookup as "<key> <platform_tag>" pairs.
FORK_SHA_CONSTANTS = [
    "PYLIBCZIRW_CP314_SHA256",
    "PYLIBCZIRW_CP314T_SHA256",
    "OPENCV_CP314T_SHA256",
    "TENSORRT_CP314_SHA256",
    "TENSORRT_CP314T_SHA256",
    # Flat {platform_tag: sha} — only the cp314 GIL ABI needs a pin here.
]


def _eval_installer_node(node: ast.AST, namespace: dict[str, object]) -> object:
    """Evaluate the small expression subset the installer's pin constants use.

    Strings, name references, ``a + b`` concatenation, f-strings interpolating
    already-defined constants, and list/dict literals of those. Anything else
    raises, so a constant that grows a real expression fails loudly here instead
    of silently emitting a wrong hash.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in namespace:
            raise ValueError(f"unresolved name in installer constant: {node.id}")
        return namespace[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_installer_node(node.left, namespace)
        right = _eval_installer_node(node.right, namespace)
        return f"{left}{right}"
    if isinstance(node, ast.JoinedStr):
        return "".join(str(_eval_installer_node(part, namespace)) for part in node.values)
    if isinstance(node, ast.FormattedValue):
        # `f"{X!r}"` / `f"{V:>8}"` would render differently at import time than
        # here, and the mismatch would surface only as a wrong pin or URL — the
        # opposite of this evaluator's fail-loud intent.
        if node.conversion not in (-1, None) or node.format_spec is not None:
            raise ValueError("unsupported f-string conversion/format_spec in installer constant")
        return _eval_installer_node(node.value, namespace)
    if isinstance(node, ast.List):
        return [_eval_installer_node(elt, namespace) for elt in node.elts]
    if isinstance(node, ast.Dict):
        # ast.Dict stores key=None for a `**other` merge. Silently skipping those would emit an
        # incomplete pin table that still passes `--check`, so the mismatch would surface only as
        # a hash failure on a user's machine — precisely what this evaluator's fail-loud design
        # exists to prevent.
        pairs = []
        for k, v in zip(node.keys, node.values, strict=True):
            if k is None:
                raise ValueError("unsupported `**` merge in installer constant dict")
            pairs.append((_eval_installer_node(k, namespace), _eval_installer_node(v, namespace)))
        return dict(pairs)
    raise ValueError(f"unsupported node in installer constant: {ast.dump(node)[:80]}")


def parse_installer_constants() -> dict[str, object]:
    """Read the installer's module-level constants without importing it.

    bfs2_installer imports tkinter at module scope, which is absent on the
    headless CI runner that executes `sync_deps.py --check`, so ast is the only
    option here.
    """
    tree = ast.parse(INSTALLER_PY.read_text(encoding="utf-8"))
    namespace: dict[str, object] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            name = stmt.target.id
        else:
            continue
        value_node = stmt.value
        if value_node is None:
            continue
        try:
            namespace[name] = _eval_installer_node(value_node, namespace)
        except ValueError:
            continue  # not a pin constant (functions, ints, tuples, ...)
    return namespace


def generate_fork_wheel_pins() -> str:
    """Render install/fork_wheel_pins.sh from the installer's constants."""
    constants = parse_installer_constants()

    # Includes the two nested tables indexed directly below, so renaming any pin
    # constant fails with this actionable message rather than a bare KeyError.
    required = (
        FORK_SCALAR_CONSTANTS
        + FORK_SHA_CONSTANTS
        + [
            "TORCH_TENSORRT_SHA256",
            "CENTROSOME_SHA256",
            "FREETHREADED_WHEELS",
        ]
    )
    missing = [n for n in required if n not in constants]
    if missing:
        raise SystemExit(
            f"ERROR: install/bfs2_installer.py is missing expected pin constants: {', '.join(missing)}\n"
            "Update FORK_SCALAR_CONSTANTS / FORK_SHA_CONSTANTS in scripts/sync_deps.py."
        )

    lines = [
        "# AUTO-GENERATED from install/bfs2_installer.py by scripts/sync_deps.py",
        "# Do not edit manually — run: python scripts/sync_deps.py",
        "#",
        "# Fork/prebuilt wheel pins shared with install.sh, so a rebuilt wheel can",
        "# never be updated in the .exe installer but missed in the shell installer.",
        "#",
        "# GitHub hosts for BFS-repo releases (freethreaded, tensorrt cp314t,",
        "# torch-tensorrt, mahotas) are deliberately NOT generated: they are rewritten",
        "# between derekthirstrup/BFS and AllenCell/biofile-segmentation on every mirror",
        "# sync, so a generated copy would be flipped back and break --check.",
        "# shellcheck shell=sh",
        "# Sourced by install.sh; the scalars below are consumed there, not here.",
        "# shellcheck disable=SC2034",
        "",
    ]

    for name in FORK_SCALAR_CONSTANTS:
        lines.append(f'BFS_{name}="{constants[name]}"')

    lines += [
        "",
        "# bfs_fork_sha <constant-name> <platform-tag> -> sha256, or empty when the",
        "# wheel is not published for that platform (callers skip with a warning).",
        "bfs_fork_sha() {",
        '    case "$1|$2" in',
    ]

    # Structural checks use SystemExit, not assert: `python -O` strips asserts,
    # and a reshaped constant would then surface as a bare KeyError/TypeError
    # instead of the actionable message the `missing` guard above establishes.
    def _require_mapping(value: object, what: str) -> dict:
        if not isinstance(value, dict):
            raise SystemExit(
                f"ERROR: {what} in install/bfs2_installer.py is {type(value).__name__}, expected a dict.\n"
                "Update scripts/sync_deps.py to match its new shape."
            )
        return value

    for name in FORK_SHA_CONSTANTS:
        for platform_tag, sha in _require_mapping(constants[name], name).items():
            lines.append(f'        "{name}|{platform_tag}") echo "{sha}" ;;')

    # Both of these are nested abi_tag -> platform_tag -> sha, so they are emitted
    # with an abi-qualified key ("NAME_cp314|<plat>") rather than the flat
    # "NAME|<plat>" the single-level constants above use.
    for nested_name in ("TORCH_TENSORRT_SHA256", "CENTROSOME_SHA256"):
        nested = _require_mapping(constants[nested_name], nested_name)
        for abi_tag, table in nested.items():
            for platform_tag, sha in _require_mapping(table, f"{nested_name}[{abi_tag}]").items():
                lines.append(f'        "{nested_name}_{abi_tag}|{platform_tag}") echo "{sha}" ;;')

    freethreaded = _require_mapping(constants["FREETHREADED_WHEELS"], "FREETHREADED_WHEELS")
    for pkg, raw_spec in freethreaded.items():
        spec = _require_mapping(raw_spec, f"FREETHREADED_WHEELS['{pkg}']")
        if not {"sha256", "version", "linux_tag"} <= spec.keys():
            raise SystemExit(
                f"ERROR: FREETHREADED_WHEELS['{pkg}'] must define sha256, version and linux_tag.\n"
                "Update install/bfs2_installer.py or scripts/sync_deps.py."
            )
        # version/linux_tag are emitted into a "|"-separated record that install.sh
        # splits with `IFS='|' read -r ft_name ft_version ft_tag`. An empty value
        # would silently yield an empty field there (wrong wheel URL, no error) and
        # an embedded "|" would shift every field, so check the values, not just
        # that the keys exist. sha256 is deliberately exempt: empty means "not
        # published yet" and is handled as skip-with-warning by design.
        for field in ("version", "linux_tag"):
            value = spec[field]
            if not isinstance(value, str) or not value or "|" in value:
                raise SystemExit(
                    f"ERROR: FREETHREADED_WHEELS['{pkg}']['{field}'] must be a non-empty "
                    f"string containing no '|', got {value!r}.\n"
                    "Update install/bfs2_installer.py."
                )
        for platform_tag, sha in _require_mapping(spec["sha256"], f"FREETHREADED_WHEELS['{pkg}']['sha256']").items():
            lines.append(f'        "FREETHREADED_{pkg}|{platform_tag}") echo "{sha}" ;;')

    lines += [
        '        *) echo "" ;;',
        "    esac",
        "}",
        "",
        '# bfs_freethreaded_wheels: one "name|version|linux_tag|release" record per',
        "# package, matching FREETHREADED_WHEELS in bfs2_installer.py. The linux_tag is",
        "# the COMPOUND auditwheel tag that appears verbatim in the asset filename.",
        "# `release` is empty for the usual case (the shared freethreaded-wheels tag) and",
        "# set only where a package is hosted elsewhere -- centrosome, whose wheels carry",
        "# a rewritten pillow bound and live under their own tag.",
        "bfs_freethreaded_wheels() {",
        "    cat <<'EOF'",
    ]
    for pkg, spec in freethreaded.items():
        # Shape already validated above when the sha256 table was emitted.
        release = spec.get("release") or ""
        if "|" in str(release):
            raise SystemExit(f"ERROR: FREETHREADED_WHEELS['{pkg}']['release'] must not contain '|'.")
        lines.append(f"{pkg}|{spec['version']}|{spec['linux_tag']}|{release}")
    lines += ["EOF", "}", ""]

    return "\n".join(lines)


# `name==version` at the start of a requirements line. Deliberately stdlib-only
# `re` rather than `packaging`, matching _dist_name in bfs2_installer.py: this
# script runs on a bare CI runner before any project dependency is installed.
CI_PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)\s*$")


def _normalize_dist(name: str) -> str:
    """PEP 503 normalization, so `cp_measure` and `cp-measure` compare equal."""
    return re.sub(r"[-_.]+", "-", name).lower()


def generate_requirements_ci(lock_text: str | None = None) -> str:
    """Rewrite requirements-ci.txt's pins from the py313-linux lockfile.

    This file is what the Test (Linux) and Test (Windows) jobs actually install,
    so every pin in it is a claim about the version CI exercises. Nothing kept
    those claims true: it was hand-maintained, and by 2026-08 forty of its
    sixty-four pins had drifted from the resolved lockfile — numpy 2.4.3 against
    2.5.2, dask 2026.1.1 against 2026.7.1, streamlit 1.55.0 against 1.62.0. The
    suite was green against a dependency set no user ever runs.

    The curation stays hand-maintained and this generator preserves it verbatim
    — which packages appear, their grouping, the comments explaining why torch
    and cupy are excluded. Only the versions are derived. A name with no lockfile
    entry (h5py, numba, llvmlite: CPU-only tooling outside LOCK_EXTRAS)
    keeps its existing pin, because there is nothing authoritative to copy.

    `lock_text` is the newly resolved default lockfile when this run is
    regenerating locks, and None when it is not (`--skip-locks`), in which case
    the committed copy is read instead. Passing it matters: a full sync writes
    new lockfiles in the same pass, so deriving these pins from the committed
    file would emit CI versions one generation behind the lockfiles this very
    run is about to write — and the next `--check --skip-locks`, which reads the
    freshly committed lock, would then fail on drift the script itself created.
    """
    lock_path = LOCKED_DIR / DEFAULT_LOCK_FILENAME
    if lock_text is None:
        lock_text = lock_path.read_text(encoding="utf-8")
    locked_versions: dict[str, str] = {}
    for line in lock_text.splitlines():
        match = CI_PIN_RE.match(line.strip())
        if match:
            locked_versions[_normalize_dist(match.group(1))] = match.group(2)
    if not locked_versions:
        try:
            shown = lock_path.relative_to(REPO)
        except ValueError:  # REPO monkeypatched, or an out-of-tree lockfile
            shown = lock_path
        raise SystemExit(
            f"No pins parsed from {shown}. Refusing to rewrite "
            "requirements-ci.txt from an empty lockfile — that would silently strip "
            "every version. Regenerate the lockfiles first (drop --skip-locks)."
        )

    out: list[str] = []
    for line in (REQ_DIR / "requirements-ci.txt").read_text(encoding="utf-8").splitlines():
        match = CI_PIN_RE.match(line.strip())
        if match:
            locked = locked_versions.get(_normalize_dist(match.group(1)))
            if locked is not None:
                out.append(f"{match.group(1)}=={locked}")
                continue
        out.append(line)
    return "\n".join(out) + "\n"


def main():
    if "--print-lock-pythons" in sys.argv:
        # One per line: bash word-splits it and PowerShell turns it into an argument
        # array, so `uv python install $(... --print-lock-pythons)` works in both.
        print("\n".join(lock_pythons()))
        return
    check_mode = "--check" in sys.argv
    skip_locks = "--skip-locks" in sys.argv

    data = parse_pyproject()
    core_deps = data["project"]["dependencies"]
    opt_deps = data["project"].get("optional-dependencies", {})

    core = deps_dict(core_deps)

    changed_files = []

    # Locks are resolved BEFORE the group below is built, because
    # generate_requirements_ci() derives its pins from the default lock and must
    # see this run's output rather than the previous commit's.
    locked = {} if skip_locks else generate_locked_files()
    default_lock_path = LOCKED_DIR / DEFAULT_LOCK_FILENAME

    # Generate conda environment YAMLs + template-based requirements files
    files = {
        ENV_DIR / "environment-bfs2.yml": generate_env_bfs2_cpu(core, opt_deps),
        ENV_DIR / "environment-bfs2-gpu.yml": generate_env_bfs2_gpu(core, opt_deps, "cu132"),
        ENV_DIR / "environment-bfs2-gpu-cu130.yml": generate_env_bfs2_gpu(core, opt_deps, "cu130"),
        ENV_DIR / "environment-cp3.yml": generate_env_cp3(core, opt_deps),
        REQ_DIR / "requirements-dev.txt": generate_requirements_dev(opt_deps),
        REQ_DIR / "requirements-docs.txt": generate_requirements_docs(opt_deps),
        REQ_DIR / "requirements-gpu.txt": generate_requirements_gpu(opt_deps),
        FORK_PINS_SH: generate_fork_wheel_pins(),
        # Belongs in this group so `--check --skip-locks` (what CI Lint runs)
        # catches requirements-ci.txt drifting from the locked versions. Fed
        # this run's lock content when there is one, the committed file when not.
        REQ_DIR / "requirements-ci.txt": generate_requirements_ci(locked.get(default_lock_path)),
    }

    # Resolved lockfiles (uv pip compile) — skippable in environments without uv
    # or for fast smoke-checks of only the templated files.
    if locked:
        files.update(locked)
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

    # The installer's CP3 list cannot be generated (it ships as a PyInstaller bundle and
    # has no generated file to read), so it is verified instead — same guarantee, and it
    # fails here rather than in a user's CP3 env weeks later.
    cp3_problems = check_cp3_packages(core)
    for problem in cp3_problems:
        print(f"  DRIFT:   install/bfs2_installer.py CP3_PACKAGES — {problem}")

    if changed_files or cp3_problems:
        if changed_files:
            print(f"\n{len(changed_files)} file(s) {'out of sync' if check_mode else 'updated'}.")
        if cp3_problems:
            print(f"\n{len(cp3_problems)} CP3 pin(s) drifted from pyproject.toml.")
            print("Edit CP3_PACKAGES in install/bfs2_installer.py to match, or add a")
            print("documented entry to CP3_PIN_EXEMPTIONS in scripts/sync_deps.py.")
        if check_mode or cp3_problems:
            # cp3 drift always fails: unlike the generated files, running the script
            # cannot fix it, so a silent pass in write mode would just hide it.
            print("ERROR: Dependency files are out of sync with pyproject.toml.")
            if changed_files and check_mode:
                print("Run: python scripts/sync_deps.py")
            sys.exit(1)
    else:
        print("\nAll dependency files are in sync.")

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
