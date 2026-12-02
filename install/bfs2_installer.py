"""BFS2 Standalone Installer.

Cross-platform installer that sets up both the main BFS2 environment
and the CP3 denoising environment using uv package manager.

Can run as:
  - GUI: double-click the compiled exe (or `python bfs2_installer.py`)
  - CLI: `python bfs2_installer.py --no-gui [options]`

Regenerate the exe whenever pyproject.toml changes:
  python installer/build_installer.py
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import os
import platform
import re
import shutil
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
APP_NAME = "BFS2"
APP_TAGLINE = "3D nuclei and cell segmentation, feature extraction, classification, and tracking workflow app"
# Shown as "Publisher" in Settings > Apps. Must equal build_installer.COMPANY_NAME,
# which must equal the signing certificate's subject (a test pins the first pair).
PUBLISHER = "Derek Thirstrup"
# Per-user (HKCU), so registering needs no administrator rights -- like the install.
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\BFS2"
UNINSTALLER_NAME = "uninstall-bfs2.ps1"
# Populated at build time by build_installer.py (fallback for dev runs)
BFS2_VERSION = "__VERSION__"
BFS2_REPO_URL = "https://github.com/AllenCell/biofile-segmentation.git"
BFS2_BRANCH = "main"
BFS2_BASE_DEPS = []  # __BASE_DEPS__
BFS2_OPTIONAL_DEPS = {}  # __OPTIONAL_DEPS__
# pyproject's [tool.uv] override-dependencies. Injected here because this
# installer resolves in a directory with no pyproject.toml, where uv never
# reads that table -- see _uv_overrides_text.
BFS2_OVERRIDE_DEPS = []  # __OVERRIDE_DEPS__

# Extras always installed (regardless of GPU/dev flags), matching the
# bfs2[headless] processing bundle. Folded in because each was an optional
# extra whose absence broke a core path the same way the optional tensorrt
# did: analytics→pyarrow (the DEFAULT parquet feature writer hard-raises
# without it), features→centrosome (cp_measure texture features), and
# logging→structlog (structured/context logging). Kept in sync with
# LOCK_EXTRAS in scripts/sync_deps.py so the locked resolve covers the same set.
BASE_INSTALL_EXTRAS = ["label-free", "logging", "features", "analytics"]

ALL_PYTHON_VERSIONS = ["3.13", "3.14", "3.14t"]
DEFAULT_PYTHON = "3.13"
# CP3 runs on Python 3.12, NOT the main env's 3.13. cellpose 3.x pins
# numpy<2.1 (its published metadata: "numpy>=1.20.0,<2.1"), and numpy never
# shipped a Windows cp313 wheel below 2.1 — 2.0.2's wheels stop at cp312, and
# 3.13 support first landed in numpy 2.1.0. So on Python 3.13 the cellpose
# numpy cap is satisfiable only by compiling numpy 2.0.2 from source (which
# fails on a stock MSVC toolchain). On 3.12 the same 2.0.2 cap resolves to a
# prebuilt cp312 wheel — no compiler needed.
CP3_PYTHON = "3.12"
# Belt-and-suspenders: force wheels for the compiled scientific libs so a
# missing wheel surfaces as a fast, clear resolution error instead of a slow
# from-source build. With CP3 on 3.12 every pinned version has a wheel, so
# this never blocks a valid install; it only guards against a future drift
# back into source compilation.
CP3_ONLY_BINARY_PACKAGES = "numpy,scipy,scikit-image,numba"
CP3_ONLY_BINARY_ARGS = ["--only-binary", CP3_ONLY_BINARY_PACKAGES]
# Base packages for the CP3 denoising venv. Module-level rather than inline in
# _step_create_cp3_env so scripts/sync_deps.py can read it via ast and fail
# `--check` when a pin drifts away from pyproject.toml. Two entries deliberately
# differ from pyproject and are exempted there by name:
#   cellpose — this env exists to run Cellpose 3; the main tree is on 4.x.
#   numpy    — cellpose 3 caps numpy<2.1 (see CP3_PYTHON above).
# CZI goes through pylibczirw (LGPL); the GPL-3.0 bioio-czi plugin is opt-in
# only (the `czi` extra), matching environment-cp3.yml.
CP3_PACKAGES = [
    "cellpose>=3.1,<4.0",
    "bioio>=3.2",
    "bioio-nd2>=1.6",
    "pylibczirw>=6.1,<7",
    "bioio-ome-tiff>=1.4",
    "tifffile>=2026.2,<2027",
    "numpy>=2.0",
    "scipy>=1.17,<2",
    "scikit-image>=0.26,<0.27",
    "psutil>=7.2",
]
# The import-critical subset _reinstall_cp3_core_packages repairs one command at a
# time. Names only: the specs come from CP3_PACKAGES via cp3_package_specs(), so a
# pin is written in exactly one place and sync_deps.py's drift check covers the
# repair path too. Torch is deliberately absent — it has a dedicated, index-aware
# install step (a bare PyPI `torch` would land a CPU build).
CP3_REPAIR_PACKAGES = ("tifffile", "numpy", "scipy", "scikit-image", "psutil", "cellpose")
# Default torch wheel index (CUDA 13.2 — needs NVIDIA driver R580+).
# Installer detects driver at install time and substitutes cu130 if R570.
PYTORCH_CU132_INDEX = "https://download.pytorch.org/whl/cu132"
PYTORCH_CU130_INDEX = "https://download.pytorch.org/whl/cu130"
PYTORCH_CUDA13_EXTRA_INDEX = PYTORCH_CU132_INDEX  # kept as fallback constant
CU132_MIN_DRIVER_MAJOR = 580
PYTORCH_PACKAGES = ("torch", "torchvision")

# Torch wheel pins per CUDA variant. Both indexes now ship matching cp313/cp314
# wheels for torch 2.12.1, so cu130 tracks cu132 rather than lagging a minor.
# torch-tensorrt>=2.12,<2.13 (installed post-resolve) requires torch>=2.12.0, so
# both variants must stay at 2.12.x for the TensorRT stack to resolve. The dict
# is kept per-index so the pins can diverge again if upstream availability does.
PYTORCH_PINS_BY_INDEX = {
    PYTORCH_CU132_INDEX: ("torch==2.12.1", "torchvision==0.27.1"),
    PYTORCH_CU130_INDEX: ("torch==2.12.1", "torchvision==0.27.1"),
}

# Upstream pylibCZIrw on PyPI does not yet ship cp314 / cp314t wheels. The
# derekthirstrup/pylibczirw v6.0.1+py314 fork release publishes both ABIs for
# all three supported platforms; the installer picks one based on the venv
# interpreter's free-threaded build. SHA256s pinned per asset — the installer
# refuses to use any wheel whose hash doesn't match. Remove this whole block
# once Zeiss/pylibCZIrw publishes cp314/cp314t wheels on PyPI.
# Tag contains '+' (PEP 440 local version); GitHub requires it percent-encoded
# in the download URL path but the asset filenames themselves keep the literal
# '+'.
PYLIBCZIRW_CP314_RELEASE = "https://github.com/derekthirstrup/pylibczirw/releases/download/v6.0.1%2Bpy314"
PYLIBCZIRW_CP314_VERSION = "6.0.1+py314.fork"
PYLIBCZIRW_CP314_SHA256: dict[str, str] = {
    "win_amd64": "d966a571b9a19bbb4a2ad1ff8a730d8264fddf315a9009ae4fbe482ef9022337",
    "manylinux_2_39_x86_64": "c605f3a40880cdafa7b2d3d2762e0be2065eff470918947f6fef4f536997dd5b",
    "macosx_11_0_arm64": "c96ce9b19d5c6ff74ff6260d8098bab49105f10cb3ffedd1e5a9cf6658372b14",
}
# Free-threaded (cp314t) wheels live in the same fork release as cp314, just
# with a different ABI tag in the filename. Keep dicts separate so a future
# rebuild of one ABI doesn't require touching the other's hashes.
PYLIBCZIRW_CP314T_SHA256: dict[str, str] = {
    "win_amd64": "c8ab9d1a4de4af507be41b9c9b64a51c02f68af62b25df551ae59cd86ab4baf7",
    "manylinux_2_39_x86_64": "1d6470cadebc747a3de371308cd27f26fcd1f7d2df0c4c84af2df44b9cae453a",
    "macosx_11_0_arm64": "8ea9b1b857cd5810dc40dc820a8239dc9fdf95fbfc8aae765f57c59fefde365a",
}

# aicspylibczi (GPL-3.0) used to be pre-installed here from a fork release to
# satisfy bioio-czi's ``aicspylibczi>=3.2.1`` on cp314. BFS2 no longer imports
# it — every CZI path goes through pylibCZIrw (LGPLv3) via
# ``bfs2.io.czi_reader`` — and bioio-czi itself is now the opt-in ``[czi]``
# extra, so the default install redistributes no GPL wheels. Anyone opting into
# ``[czi]`` on 3.14 resolves aicspylibczi from PyPI (or builds it) themselves.

# BFS2's [gpu] extra pins cupy-cuda13x>=14.0.1,<15. cp314t wheel availability
# on PyPI is platform-asymmetric as of 14.1.0:
#   - Linux x86_64: cp314t wheel SHIPS upstream
#     (cupy_cuda13x-14.1.0-cp314-cp314t-manylinux2014_x86_64.whl).
#     Linux 3.14t installs resolve from PyPI directly — no pre-install needed.
#   - Windows x86_64: NO cp314t wheel exists at any version (tracking:
#     cupy/cupy#8998 follow-up). Windows 3.14t still needs the fork wheel
#     at v14.0.1+py314 which IS cp314t-tagged and loads cleanly.
#
# So _preinstall_cupy_py314 is Windows-only now. The relaxed pin lets uv
# pick 14.1.0 on Linux while accepting the 14.0.1+py314.fork local-version
# on Windows (PEP 440 ignores local segments in spec matching).
#
# Tag contains '+' (PEP 440 local version); GitHub requires it
# percent-encoded in the download URL path but the asset filenames
# themselves keep the literal '+'.
CUPY_CP314_RELEASE = "https://github.com/derekthirstrup/cupy/releases/download/v14.0.1%2Bpy314"
CUPY_CP314T_VERSION = "14.0.1+py314.fork"
CUPY_CP314T_SHA256: dict[str, str] = {
    "win_amd64": "59e8e85f3edc0df544d73e268d1914a16164360c2144a7802fd4fd9e750f3e06",
    # No manylinux entry — Linux resolves cupy-cuda13x 14.1.0 cp314t
    # directly from PyPI.
}

# fastrlock was a cupy 14.0.x runtime dep (cupy.cuda.Stream used FastRLock),
# but cupy 14.1.0 DROPPED the fastrlock requirement entirely as part of its
# free-threading work. So:
#   - Linux 3.14t installs cupy 14.1.0 → no fastrlock needed at all
#   - Windows 3.14t installs cupy 14.0.1+py314.fork (our fork wheel, since
#     PyPI has no Windows cp314t) → metadata still says Requires-Dist:
#     fastrlock>=0.5, so we still pre-install the cp314t fastrlock wheel.
# PyPI has no cp314t fastrlock wheel for any version; the upstream
# fastrlock 0.8.3 setup.py imports Cython.Distutils.build_ext which was
# reorganized in Cython 3.x, so source builds silently fall back to a
# stale pre-generated rlock.c that fails to compile under cp314t.
#
# This whole block can be removed once Windows gets a cupy 14.1+ cp314t
# wheel on PyPI (at which point the Linux pattern applies to Windows too).
FASTRLOCK_CP314_RELEASE = CUPY_CP314_RELEASE  # shared release with cupy
FASTRLOCK_CP314T_VERSION = "0.8.3"
FASTRLOCK_CP314T_SHA256: dict[str, str] = {
    "win_amd64": "c89b8c5bf2fd371fd47a50390a0bed921bffdb063f8d84954065033c551e6e25",
    # No manylinux entry — Linux's cupy 14.1.0 doesn't require fastrlock.
}

# opencv-python-headless ships only abi3 wheels, 5.0.x included
# (cp37-abi3-win_amd64). On Windows free-threaded CPython 3.14t there is
# no python3.dll forwarder, so abi3 .pyd files fail to load with
# "DLL load failed: The specified module could not be found." Retagging
# the abi3 wheel to cp314t fools the uv resolver but doesn't fix the
# DLL loader failure at runtime.
#
# The real fix is the one-line patch from opencv/opencv-python#1051,
# which makes setup.py disable -DPYTHON3_LIMITED_API when Py_GIL_DISABLED
# is set — producing a genuine cp314t-tagged binary. Pending upstream
# merge, we build our own via a thin fork at derekthirstrup/opencv-python
# (staged under install/opencv_python_fork/). The resulting wheel
# actually loads on cp314t. CPython still re-enables the GIL on cv2
# import (opencv hasn't declared free-threading safety), which is fine
# for BFS2's image-processing use.
#
# Remove this block once opencv-python upstream merges PR #1051 and
# publishes cp314t wheels to PyPI.
#
# This wheel carries the same version the pyproject pin
# (``opencv-python-headless>=5,<6``) resolves to everywhere else. 3.13 and
# 3.14 take the PyPI abi3 wheel and resolve 5.0.0.93 normally; on 3.14t uv
# rejects abi3 per PEP 703 ("has no usable wheels"), so this fork wheel is
# the only artifact that installs and _drop_preinstalled_requirements()
# drops opencv from the resolve entirely. Keeping the two in step is what
# stops free-threaded 3.14 running a different opencv from every other
# target -- so when the pyproject pin moves, rebuild this wheel too.
#
# Rebuild via the fork workflow (install/opencv_python_fork/), whose inputs
# default to version=93, package_version=5.0.0.93 (upstream tag 93 is PyPI
# 5.0.0.93; build numbers are not chronological, so tag 94 is 4.14.0.94,
# NOT a newer 5.x). Wire both wheel SHA256s in below and bump
# OPENCV_CP314_RELEASE/OPENCV_CP314T_VERSION together -- bumping the version
# before the release exists makes the download 404 and hard-fails every
# 3.14t install.
OPENCV_CP314_RELEASE = "https://github.com/derekthirstrup/opencv-python/releases/download/v5.0.0.93%2Bpy314"
OPENCV_CP314T_VERSION = "5.0.0.93"
# Must match the PUBLISHED asset filename verbatim. auditwheel repair was asked
# for manylinux_2_39_x86_64 and emitted the COMPOUND tag below, so building the
# URL from the plain 2_39 tag 404s. Same shape as CENTROSOME_LINUX_PLATFORM_TAG.
OPENCV_CP314T_LINUX_PLATFORM_TAG = "manylinux_2_38_x86_64.manylinux_2_39_x86_64"
OPENCV_CP314T_SHA256: dict[str, str] = {
    # Built from opencv/opencv-python@tag-93 with PR #1051's patch
    # (-DPYTHON3_LIMITED_API=OFF on Py_GIL_DISABLED) plus, on Windows,
    # /DPy_GIL_DISABLED=1 -- without which the wheel links against
    # python314t.dll but compiles the GIL-enabled PyObject layout and dies on
    # `import cv2`. CI run:
    # https://github.com/derekthirstrup/opencv-python/actions/runs/32522123947
    "win_amd64": "995bd4dd1757dcbdc115a8846802e8069022dc9ec19767b92d066c2cf4dc7af7",
    OPENCV_CP314T_LINUX_PLATFORM_TAG: ("aa1fd5be64ce66c049e7d7dc77f6e61c87677ecb058a212c2ebb3d64bfba2171"),
}

# napari (a bfs2[label-free] runtime dep) pulls pywin32 on Windows.
# pywin32 311 ships per-Python-version wheels (cp38-cp314) but no
# cp314t — its C extension binds the Windows API and hasn't been
# audited for free-threading. Same retag pattern as opencv: rewrite
# the wheel Tag from cp314-cp314-win_amd64 to cp314-cp314t-win_amd64.
# CPython will re-enable the GIL when pywin32 imports — fine for
# BFS2 since pywin32 is used by napari for Windows-specific file/
# process ops, not concurrency primitives. Linux installs don't need
# pywin32 (it's Windows-only). Remove this block once pywin32
# publishes a proper cp314t wheel.
PYWIN32_CP314_RELEASE = CUPY_CP314_RELEASE  # piggybacks on the cupy release
PYWIN32_CP314T_VERSION = "311"
PYWIN32_CP314T_SHA256: dict[str, str] = {
    "win_amd64": "48e98eb349eaefc62baeb95bd346a77948464c61ae0b6a71b7be2bad5892625f",
}

# PySide6 ships only abi3 wheels (cp310-abi3); uv refuses abi3 on cp314t.
# Source-building it requires qmake + the full Qt SDK, which is not available
# on user machines. Same retag pattern as opencv: rewrite the Tag to
# cp314-cp314t. The wheel bundles pre-built Qt6 binaries that work
# cross-version because they're pure C++ — the Python layer is what the Tag
# controls. CPython will re-enable the GIL on import (same as
# opencv/cupy/pywin32), fine since napari uses Qt as a GUI layer, not a
# concurrency primitive.
#
# NOTE: no cp314t PySide6 wheel has been published to the release yet, so the
# SHA map is intentionally empty and the pre-install step logs and skips
# (non-fatal) on 3.14t. This replaced a PyQt6 wheel that we repackaged and
# redistributed from our own release — PyQt6 is GPL-3.0, so hosting it made
# this project a distributor of GPL binaries. Populate this map only with a
# PySide6 (LGPL) wheel. Remove this block once PySide6 publishes cp314t.
PYSIDE6_CP314_RELEASE = CUPY_CP314_RELEASE  # piggybacks on the cupy release
# Must satisfy the `pyside6` requirement in pyproject.toml, which excludes the
# napari-incompatible 6.11.0/6.11.1 (see tests/test_installer_build.py).
PYSIDE6_CP314T_VERSION = "6.10.3"
PYSIDE6_CP314T_SHA256: dict[str, str] = {}

# cp_measure (feature extraction) pulls in mahotas, a C++ extension. PyPI ships
# mahotas win_amd64 wheels only through cp312, so on Windows Python 3.13/3.14 uv
# source-builds it and fails on any workstation without the MSVC C++ Build Tools:
#     error: Microsoft Visual C++ 14.0 or greater is required.
# We host prebuilt wheels (built in CI from *unmodified* mahotas — no fork or
# source patches; see .github/workflows/build-mahotas-wheels.yml) so no
# workstation needs a compiler. Keyed abi_tag -> platform_tag -> sha256. An
# empty/unpinned SHA does NOT hard-fail (unlike the fork pre-installs): mahotas
# can still be source-built where Build Tools exist, so the installer logs and
# falls through to uv's normal resolve. Pin the SHA to make installs
# compiler-free. Remove this block once PyPI ships cp313/cp314 win_amd64 wheels.
# Public host for every prebuilt wheel BFS2 installs that PyPI does not ship at
# the ABI we need (mahotas, centrosome, the cp314t free-threaded set, and the
# TensorRT stack). It has to be public: the installer downloads these on
# end-user machines, which send no credentials, and install.sh has no
# bundled-wheel fallback at all.
#
# This used to be an internal repo, so every URL built from it 404'd for users.
# The frozen installers hid that by bundling; install.sh did not, and quietly
# source-built duckdb and friends or went without TensorRT entirely.
#
# A dedicated repo rather than publishing BFS or the AllenCell mirror: it
# exposes only the wheels, needs no org-admin action, and -- because the URL is
# not github.com/AllenCell/biofile-segmentation -- the sync's URL rewriters leave it alone,
# so personal and AllenCell installs resolve the SAME working URL instead of two
# differently-broken ones. Same pattern as the opencv-python/cupy/pylibczirw
# fork hosts, which are already public.
#
# On the TensorRT wheels specifically: what is hosted is the Apache-2.0 pybind11
# bindings compiled from NVIDIA's open-source TensorRT repo (the wheel's own
# METADATA reads "License: Apache-2.0 bindings; NVIDIA EULA for
# separately-provided libs"). The proprietary runtime is NOT in the wheel -- it
# is a Requires-Dist on tensorrt-cu13-libs, resolved from NVIDIA's own public
# index at install time. torch-tensorrt is BSD-3 (pytorch/TensorRT).
PUBLIC_WHEEL_REPO = "derekthirstrup/bfs2-wheels"

MAHOTAS_VERSION = "1.4.18"
MAHOTAS_WHEEL_RELEASE = f"https://github.com/{PUBLIC_WHEEL_REPO}/releases/download/mahotas-wheels-v{MAHOTAS_VERSION}"
MAHOTAS_SHA256: dict[str, dict[str, str]] = {
    "cp313": {"win_amd64": "dabc71f56b618f2c5e7e8cbfa4c3a170d321a87e54cc3eb464ec1d9029576066"},
    "cp314": {"win_amd64": "b20b0e634dd39b8f1125546e1044f64694dac5241c5a443fa30724a3f27355be"},
    # free-threaded (no-GIL) build
    "cp314t": {"win_amd64": "d0f5747eea68fbcf5029afe0d5eefff90950a6f85e1c114cecfbc9f7ba10906d"},
}

# centrosome — cp_measure's OTHER compiled dependency (cp_measure declares
# `centrosome>=1.3.3` alongside `mahotas>=1.4.13`), and `features` is in
# BASE_INSTALL_EXTRAS, so it is installed on EVERY install. centrosome 1.3.3's
# PyPI wheels stop at cp313 on EVERY platform — win_amd64, manylinux and macOS
# alike — so a Python 3.14 install source-builds it and dies on a machine with
# no compiler with exactly the mahotas error:
#     error: Microsoft Visual C++ 14.0 or greater is required.
# Built UNMODIFIED from PyPI source in CI by
# .github/workflows/build-centrosome-wheels.yml and published to a BFS release.
#
# cp314 (GIL) only: 3.13 resolves the upstream cp313 wheel, and 3.14t is owned by
# FREETHREADED_WHEELS / _preinstall_freethreaded (pre-installing here too would
# install the same wheel twice). Linux is covered as well as Windows because
# there is no cp314 manylinux wheel upstream either.
#
# CENTROSOME_LINUX_PLATFORM_TAG must match the PUBLISHED asset filename verbatim:
# auditwheel emits a COMPOUND manylinux tag regardless of the --plat it is given
# (the existing cp314t asset is tagged manylinux_2_34_x86_64.manylinux_2_39_x86_64
# even though the repair step passes manylinux_2_39_x86_64).
#
# Like mahotas, an unpinned/empty SHA does NOT hard-fail: uv can still
# source-build where a compiler exists, so we log and fall through. Remove this
# block once PyPI ships cp314 centrosome wheels.
CENTROSOME_VERSION = "1.3.3"
# The -pillow12 tag, NOT centrosome-wheels-v1.3.3. Upstream centrosome declares
# pillow>=7.1.0,<12, which pins every install to a Pillow carrying ~25 open
# advisories (#658/#659); these wheels have that bound rewritten out of their
# METADATA by scripts/relax_centrosome_pillow_cap.py. Compiled extensions are
# copied byte-for-byte -- exactly two members differ from upstream, METADATA and
# RECORD -- so nothing about the code changes, only the declared bound.
#
# Published under a NEW tag rather than replacing the old assets: those are
# SHA-pinned by already-released installers, which REFUSE to install on a
# mismatch. Overwriting them would break every installer already in the wild.
CENTROSOME_WHEEL_RELEASE = (
    f"https://github.com/{PUBLIC_WHEEL_REPO}/releases/download/centrosome-wheels-v{CENTROSOME_VERSION}-pillow12"
)
CENTROSOME_LINUX_PLATFORM_TAG = "manylinux_2_34_x86_64.manylinux_2_39_x86_64"
# cp313's upstream wheels carry the same cap, and 3.13 otherwise resolves
# centrosome straight from PyPI, so it needs a pinned wheel here too -- it is the
# only Python where a prebuilt upstream wheel exists yet is still unusable beside
# a patched Pillow. Its manylinux tag is upstream's, which differs from the
# auditwheel-produced tag on the cp314 wheels.
CENTROSOME_CP313_LINUX_PLATFORM_TAG = "manylinux2014_x86_64.manylinux_2_17_x86_64"
CENTROSOME_SHA256: dict[str, dict[str, str]] = {
    "cp313": {
        "win_amd64": "3f5eb5a260c828a5a5f71175048d2ddff608ce4ad0de3b5bc8b84b3942fb6417",
        CENTROSOME_CP313_LINUX_PLATFORM_TAG: ("7bd5502a7443b3c314bae0e440dcf41f999be324f217e670d42609fd353c86be"),
    },
    "cp314": {
        # The win_amd64 value is mirrored into install/install.ps1, which
        # hardcodes its own copy; a test pins them equal.
        "win_amd64": "ca1851309fa0b30cef2d05297b8e8c4bb489aeee75a0b9ce413b20f3e9945379",
        CENTROSOME_LINUX_PLATFORM_TAG: ("9845e6bce7f4c87d1c2e1c47f29ccda65eca300d419bfb85cc3a0e5a531a0658"),
    },
}

# Free-threaded (cp314t) prebuilt wheels for compiled deps that PyPI does NOT
# yet ship a cp314t wheel for (audited 2026-05-31: each tops out at cp314 GIL or
# cp313, with no cp314t and no abi3 fallback, so 3.14t would source-build them
# and need a C/C++ compiler). Built UNMODIFIED from PyPI source in CI by
# .github/workflows/build-freethreaded-wheels.yml and published to a BFS release.
#
# Each package carries its OWN Linux platform tag ("linux_tag") because auditwheel
# emits a per-package COMPOUND manylinux tag (e.g. zstandard/numcodecs get
# manylinux_2_34+2_39; duckdb gets a plain manylinux_2_39) — the published asset
# filename contains it verbatim, so we match it exactly. SHA256 is keyed by that
# same linux_tag and by "win_amd64". An empty SHA => skip-with-warning (uv
# source-builds where a compiler exists). Drop a package (and clear its pin) as
# soon as PyPI ships its cp314t wheel — then 3.14t resolves it directly.
#
# RE-PIN AFTER EVERY WORKFLOW RUN. build-freethreaded-wheels.yml re-uploads all
# four assets, so a run dispatched to rebuild ONE package (the 2026-06-25 triton
# 3.7.0.post26 rebuild) silently replaces the other three too. Only the triton
# pin was updated that day and these four went stale — invisible because the
# host below 404'd first, so the download never got far enough to check them.
# The wheels are staged into the installer by build-installer.yml and the
# bundled copy is SHA-verified, so a stale pin now fails loudly instead.
FREETHREADED_WHEELS_RELEASE = f"https://github.com/{PUBLIC_WHEEL_REPO}/releases/download/freethreaded-wheels-v1"
FREETHREADED_WHEELS: dict[str, dict[str, object]] = {
    "zstandard": {
        "version": "0.25.0",
        "linux_tag": "manylinux_2_34_x86_64.manylinux_2_39_x86_64",
        "sha256": {
            "manylinux_2_34_x86_64.manylinux_2_39_x86_64": "4885a605498ad5494d0b34680c7d60d8f6bc4cd9c7f5754298f070b31ea55caa",
            "win_amd64": "cb5073df627ad07b041c72829381fa4e24298da7217ac1e11beeae09c2efd16a",
        },
    },
    "duckdb": {
        "version": "1.5.3",
        "linux_tag": "manylinux_2_39_x86_64",
        "sha256": {
            "manylinux_2_39_x86_64": "fd343fb728089f47b66bcc10d5ac7f6b3e2b8c5665bb4e0c9ac9d88fc692c23c",
            "win_amd64": "2a3de392f5cc429f547a7d7ccfdbe20f0a08a986e065544d5147fa57d1b81972",
        },
    },
    "numcodecs": {
        "version": "0.16.5",
        "linux_tag": "manylinux_2_34_x86_64.manylinux_2_39_x86_64",
        "sha256": {
            "manylinux_2_34_x86_64.manylinux_2_39_x86_64": "72e03a5b81deb9c3cd2834cf04fc8dd7efcf1d6e85a1514685f317e142df4d3f",
            "win_amd64": "9a852761e410035bd01d6f65c5f570263a7436725439b8fdc57dd3dfbb546e22",
        },
    },
    "centrosome": {
        "version": "1.3.3",
        "linux_tag": "manylinux_2_34_x86_64.manylinux_2_39_x86_64",
        # Overrides FREETHREADED_WHEELS_RELEASE for this package only. centrosome's
        # cp314t wheels live under the -pillow12 tag because upstream declares
        # pillow<12, which would otherwise pin the environment to a Pillow carrying
        # ~25 open advisories (#659). The other packages here are unmodified and stay
        # on freethreaded-wheels-v1.
        "release": CENTROSOME_WHEEL_RELEASE,
        "sha256": {
            "manylinux_2_34_x86_64.manylinux_2_39_x86_64": (
                "f91e40e7655cab1b1623c5020a9adeb0b5fc44ac0e97fad0dc1e3f688d87a579"
            ),
            "win_amd64": "0415feb52c57b7f88f8acc7d3b0f2e7abf699f51578fa177282566f747c85569",
        },
    },
}

# triton-windows — torch.compile / TensorRT inductor kernel backend on Windows
# (see pyproject [compile] for the rationale). torch pins `triton` only on Linux
# and PyPI has no Windows triton, so a Windows GPU env without triton-windows
# can't generate kernels (lowering fails with "object() takes no arguments").
#   - 3.13 / 3.14: installed from PyPI by _install_triton_windows (cp313/cp314
#     wheels exist).
#   - 3.14t: triton-windows ships NO cp314t wheel on PyPI, and retagging the cp314
#     wheel does NOT work (a GIL-built libtriton.pyd links against python314.dll,
#     absent from a free-threaded interpreter → "DLL load failed", CI run
#     28183498244). So _preinstall_triton_py314 installs a genuine cp314t wheel
#     SOURCE-BUILT from the official triton-lang/triton-windows repo at tag
#     v3.7.0-windows.post26 (triton 3.7.0) via cibuildwheel
#     (build-freethreaded-wheels.yml: build-triton-windows) and published to the
#     freethreaded release. Empty SHA => skip-with-warning (torch.compile/TRT are
#     optional and degrade to eager, so a missing wheel never aborts the install).
#   - Linux 3.14t: triton cp314t ships on PyPI — no action.
TRITON_WINDOWS_VERSION = "3.7.0.post26"
TRITON_CP314T_SHA256: dict[str, str] = {
    # Source-built from triton-lang/triton-windows @ v3.7.0-windows.post26 by
    # build-freethreaded-wheels.yml (CI run 28193860814): "triton 3.7.0 - import
    # ok (free-threaded)" on windows-2022.
    "win_amd64": "c779eddf19081e80d1b3a1e15416506ec9afb50a1080e4ab9082fd519defaaac",
}

# TensorRT optimization stack — onnx + tensorrt + torch-tensorrt. Always
# installed on GPU installs by _install_tensorrt_stack (see pyproject [tensorrt]
# for the version pins and rationale). NVIDIA's pip packages live on this index;
# torch-tensorrt and onnx are on PyPI proper.
NVIDIA_PYPI_INDEX = "https://pypi.nvidia.com"

# Meta's dinov3 backbone for the Cellpose `cpdino` / `cpdino-vitb` models,
# installed by _install_cpdino_backbone. The GitHub ARCHIVE URL (not `git+`) is
# used deliberately so a target machine without git on PATH still installs it.
# Pinned to a reviewed commit (dinov3 publishes no tagged releases) so installs
# are reproducible and a force-push to upstream `main` can't silently ship a
# different backbone. Bump this SHA and the `cpdino` extra in pyproject.toml
# together when advancing the revision.
DINOV3_COMMIT = "346f38fee679c56a6888f91c51670fae61d364e0"
DINOV3_ARCHIVE_URL = f"https://github.com/facebookresearch/dinov3/archive/{DINOV3_COMMIT}.zip"

# CUDA Toolkit header wheels for CuPy's NVRTC JIT (Windows GPU installs only).
# CuPy compiles custom kernels at runtime (cupyx.scipy.ndimage.label, RawKernels)
# and needs the CUDA headers (cuda_runtime.h, nvrtc) to do so. On Linux those
# arrive transitively because torch's wheel depends on `cuda-toolkit`; torch's
# Windows wheel bundles its CUDA libs privately and pulls no headers, so a clean
# Windows box (driver only, no system CUDA Toolkit) fails the first CuPy kernel
# launch with "Failed to find CUDA headers ... pip install cupy-cuda12x[ctk]".
# This is verbatim cupy-cuda13x 14.1.1's own `[ctk]` extra, installed standalone
# so it never disturbs the pinned/fork cupy wheel. cupy 14.1.1 bundles no CUDA
# runtime itself — it pulls these solely through [ctk] and locates them via
# cuda-pathfinder (pinned >=1.5), so the `==13.*` major-only constraint (any 13.x
# minor) is cupy's own choice; don't tighten it to a specific minor.
CUPY_CTK_HEADER_SPEC = "cuda-toolkit[cublas,cudart,cufft,curand,cusolver,cusparse,nvrtc]==13.*"

# `onnx` ships cp313/cp314/cp314t wheels on PyPI — no fork needed. But the
# `tensorrt` binding wheel and `torch-tensorrt` top out at cp313 upstream, so
# py3.14 / 3.14t installs need prebuilt wheels from outside PyPI.
#
# tensorrt cp314 (GIL): a real cp314 `tensorrt` binding wheel (TensorRT
# 10.16.1.11, CUDA 13, bindings-only — declares Requires-Dist:
# tensorrt-cu13-libs==10.16.1.11, which resolves from pypi.nvidia.com). Version
# + CUDA match BFS's pins exactly. These wheels come from the community fork
# NevermindNilas/tensorrt-py3.14 — a PUBLIC host, which is the point: the .exe
# runs on machines with no GitHub credentials, so a private BFS/AllenCell
# release 404s there (the failure this constant used to have, pointing at a
# derekthirstrup/tensorrt mirror that was never created). Depending on an
# outside repo is safe because the wheels are SHA256-pinned below: the installer
# refuses any whose hash does not match the one reviewed here, so a later change
# upstream cannot silently alter what we install. CI bundles this exact wheel
# into the installer (build-installer.yml), so the download is only a fallback.
# Filenames use bare `linux_x86_64`/`win_amd64` platform tags (re-host them under
# the same names to keep these SHAs valid).
#
# NOTE: build-tensorrt-wheels.yml also builds a cp314-GIL wheel, but it is NOT
# byte-identical to the NevermindNilas one (different SHA256) — these pins
# describe the NevermindNilas artifact, so source the GIL wheel from there.
TENSORRT_CP314_RELEASE = "https://github.com/NevermindNilas/tensorrt-py3.14/releases/download/v10.16.1.11-cp314"
TENSORRT_CP314_VERSION = "10.16.1.11"
TENSORRT_CP314_SHA256: dict[str, str] = {
    "linux_x86_64": "949b7d70bc3bcf606668d14299640c0a7ae133249994575b03c55f1ceefe4615",
    "win_amd64": "c08ffcd380af1dbe4938f8f9fd7bd8ea912838bbb8b1542aa7ecac7c7ef9962d",
}
# tensorrt cp314t (free-threaded): no prebuilt wheel exists anywhere. Built in
# CI by .github/workflows/build-tensorrt-wheels.yml and published to a BFS
# release (same pattern as mahotas). SHA256s below are the published cp314t
# assets from the tensorrt-wheels-v10.16.1.11 release (bindings-only;
# linux_x86_64 / win_amd64 platform tags).
#
# win_amd64 was replaced 2026-08-25: the original asset was a retagged GIL-ABI
# binary (tensorrt.pyd linked python314.dll, absent in free-threaded installs),
# so `import tensorrt` always failed on 3.14t. The replacement is a genuine
# cp314t build (MSVC, /DPy_GIL_DISABLED=1 -> links python314t.dll) from
# TensorRT OSS release/10.16. linux_x86_64 was already a real ft build.
TENSORRT_CP314T_RELEASE = (
    f"https://github.com/{PUBLIC_WHEEL_REPO}/releases/download/tensorrt-wheels-v{TENSORRT_CP314_VERSION}"
)
TENSORRT_CP314T_SHA256: dict[str, str] = {
    "linux_x86_64": "92e8bc45c178cf158866d94fc48a9b19d0f0eb3387c28a3526de11019615f8c8",
    "win_amd64": "5ddda8519e7f62306c3caa8ddf24fe9e1cd38bc2c7835a2ea7c5996f1ac74306",
}

# torch-tensorrt cp314/cp314t: no upstream wheels (cp313 max; pytorch/TensorRT
# disables 3.14 in its release matrix). Built in CI by
# .github/workflows/build-torch-tensorrt-wheels.yml and published to a BFS
# release (same pattern as mahotas). Keyed abi_tag -> platform_tag -> sha256.
# Empty SHA => skip-with-warning (the label-free TRT backend falls back to plain
# torch). cp314t additionally needs a torch cp314t+cu132 wheel to exist upstream
# — see the workflow header.
TORCH_TENSORRT_VERSION = "2.12.0"
TORCH_TENSORRT_WHEEL_RELEASE = (
    f"https://github.com/{PUBLIC_WHEEL_REPO}/releases/download/torch-tensorrt-wheels-v{TORCH_TENSORRT_VERSION}"
)
# auditwheel on ubuntu24.04 tags the repaired wheel with a COMPOUND platform tag
# (manylinux_2_38 + manylinux_2_39); the published asset filename carries it
# verbatim, so we match it exactly here and in the filename built at install time.
TORCH_TENSORRT_LINUX_PLATFORM_TAG = "manylinux_2_38_x86_64.manylinux_2_39_x86_64"
TORCH_TENSORRT_SHA256: dict[str, dict[str, str]] = {
    "cp314": {
        TORCH_TENSORRT_LINUX_PLATFORM_TAG: "dfd24d0514e0d9cda4235bddc5c8f4656ecf8cd3e16343147c74910b9f345732",
        "win_amd64": "32692f14ed24ceb62968c52604f81db3065a713b0d9874841e44a1b282a00198",
    },
    "cp314t": {
        TORCH_TENSORRT_LINUX_PLATFORM_TAG: "77e4ee4004fb1e6c51363684aa253d9a77c3bf9473ce992acb244db7c4935f0f",
        "win_amd64": "91ded23518f9e0e0135995fe7b65671a120f007702d1d8ba9b373f3a2935cb4a",
    },
}

IS_WINDOWS = platform.system() == "Windows"
IS_LINUX = platform.system() == "Linux"
IS_MACOS = platform.system() == "Darwin"
# platform.machine() returns "x86_64"/"AMD64" on x86-64, "aarch64"/"arm64" on
# 64-bit ARM. Normalize to handle every common spelling.
_MACHINE = platform.machine().lower()
IS_X86_64 = _MACHINE in ("x86_64", "amd64")
IS_ARM64 = _MACHINE in ("aarch64", "arm64")
PYTHON_VERSIONS = ALL_PYTHON_VERSIONS


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def _dist_name(spec: str) -> str:
    """Return the normalized (PEP 503) distribution name from a requirement spec.

    Strips version specifiers, extras, and markers, then lowercases and
    collapses runs of ``-_.`` to a single ``-`` so e.g. ``pyside6>=6.10``,
    ``cupy-cuda13x>=14.0.1,<15`` and ``opencv-python-headless>=4.13`` become
    ``pyside6``, ``cupy-cuda13x`` and ``opencv-python-headless``. Uses only stdlib
    ``re`` because ``packaging`` may not be in the PyInstaller bundle.
    """
    m = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", spec)
    name = m.group(1) if m else spec
    return re.sub(r"[-_.]+", "-", name).lower()


def cp3_package_specs(names: tuple[str, ...]) -> list[str]:
    """Return the CP3_PACKAGES entries for ``names``, in ``names`` order.

    The repair path and the manual-fix command in the "CP3 env is incomplete"
    error both need a subset of the CP3 pins. Looking them up here keeps
    CP3_PACKAGES the only place a CP3 version is written, so the drift check
    scripts/sync_deps.py runs against pyproject.toml covers those call sites
    too — otherwise a repair could reinstall the pin the check just rejected.

    Raises KeyError if a name is absent, because a silently dropped package is
    exactly the failure the repair path exists to fix.
    """
    by_name = {_dist_name(spec): spec for spec in CP3_PACKAGES}
    missing = [name for name in names if _dist_name(name) not in by_name]
    if missing:
        raise KeyError(
            f"not in CP3_PACKAGES: {', '.join(missing)} (requested names={names!r}). "
            "Either correct the name at the call site (CP3_REPAIR_PACKAGES, or the "
            "cp3_package_specs(...) argument) to match a CP3_PACKAGES entry, or add a "
            "pinned requirement for it to CP3_PACKAGES in install/bfs2_installer.py and "
            "re-run 'python scripts/sync_deps.py --check --skip-locks' to confirm the "
            "pin matches the pyproject.toml core dependency."
        )
    return [by_name[_dist_name(name)] for name in names]


def _run(
    cmd: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    log_fn=None,
) -> subprocess.CompletedProcess:
    """Run a command, streaming output to log_fn if provided."""
    merged_env = {**os.environ, **(env or {})}
    if log_fn:
        log_fn(f"$ {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    output_lines: list[str] = []
    last_output_at = time.monotonic()

    def _reader():
        nonlocal last_output_at
        if not proc.stdout:
            return
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            output_lines.append(line)
            last_output_at = time.monotonic()
            if log_fn and line:
                log_fn(line)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()

    try:
        deadline = time.monotonic() + 1800
        next_heartbeat = time.monotonic() + 30
        while True:
            returncode = proc.poll()
            if returncode is not None:
                break
            now = time.monotonic()
            if now >= deadline:
                raise subprocess.TimeoutExpired(cmd, 1800)
            if log_fn and now >= next_heartbeat and (now - last_output_at) >= 30:
                log_fn("  Still running...")
                next_heartbeat = now + 30
            time.sleep(1)
    except subprocess.TimeoutExpired:
        proc.kill()
        reader.join(timeout=2)
        raise

    reader.join(timeout=2)
    stdout = "\n".join(output_lines)
    return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr=stdout)


def _find_uv() -> str | None:
    """Return path to uv binary if found."""
    return shutil.which("uv")


def _uv_install_url() -> str:
    """Return the uv install script URL for this platform."""
    if IS_WINDOWS:
        return "https://astral.sh/uv/install.ps1"
    return "https://astral.sh/uv/install.sh"


def _uv_dir_env(bfs_dir: Path) -> dict[str, str]:
    """Env vars that pin uv's Python installs, cache, and scratch/temp into
    the install dir instead of AppData (blocked by group policy on locked-down
    domains; os error 1260). install.sh / install.ps1 set the uv pair the same
    way; the TMP/TEMP/TMPDIR redirect is specific to the frozen installer."""
    return {
        "UV_PYTHON_INSTALL_DIR": str(bfs_dir / ".uv-python"),
        "UV_CACHE_DIR": str(bfs_dir / ".uv-cache"),
        # Move both uv build scratch and Python tempfile.TemporaryDirectory
        # (wheel downloads, model staging) off AppData\Local\Temp too.
        "TMP": str(bfs_dir / ".uv-tmp"),
        "TEMP": str(bfs_dir / ".uv-tmp"),
        "TMPDIR": str(bfs_dir / ".uv-tmp"),
    }


def _managed_python_executable(install_dir: Path, requested: str) -> str | None:
    """Return the interpreter path of a uv-managed Python matching ``requested``.

    We set UV_PYTHON_INSTALL_DIR ourselves, so after ``uv python install`` the
    interpreter is at a deterministic location and we can find it without
    asking uv. That matters because ``uv python list`` filters its output by
    the machine's ``python-preference``: on a workstation pinned to
    ``only-system`` every uv-managed install is invisible, so the list scan
    finds nothing right after a successful download (the 3.14 install failure
    this function was written for).

    uv's layout (crates/uv-python/src/managed.rs):
      <install_dir>/cpython-<X.Y.Z>[+freethreaded]-<os>-<arch>-<libc|none>/
      then "install/" if that subdir exists, else the key dir itself, then
        Windows      python.exe          (free-threaded: python3.14t.exe if
                                          python.exe is absent)
        Unix         bin/python<X.Y>     (free-threaded: bin/python<X.Y>t)

    Prerelease keys (``cpython-3.14.0rc2-...``) are matched too — an older uv
    resolves "3.14" to an rc — but any final release outranks any prerelease,
    and highest patch wins within each group. That is deliberately coarser than
    a real version comparison, which this does not need to be.
    """
    is_freethreaded = requested.endswith("t")
    base_version = requested[:-1] if is_freethreaded else requested

    # groups: patch digits, prerelease remainder ("" when final), +freethreaded
    pattern = re.compile(
        r"^cpython-" + re.escape(base_version) + r"\.(\d+)([^-+]*)(\+freethreaded)?-",
    )
    # (is_final, patch) so a final release always outranks a prerelease, and the
    # highest patch wins within each group.
    matches: list[tuple[bool, int, Path]] = []
    try:
        entries = list(install_dir.iterdir())
    except OSError:
        return None
    for entry in entries:
        m = pattern.match(entry.name)
        if not m or (m.group(3) is not None) != is_freethreaded:
            continue
        matches.append((m.group(2) == "", int(m.group(1)), entry))

    suffix = "t" if is_freethreaded else ""
    for _is_final, _patch, entry in sorted(matches, key=lambda item: item[:2], reverse=True):
        root = entry / "install" if (entry / "install").is_dir() else entry
        if IS_WINDOWS:
            candidates = [root / "python.exe", root / f"python{base_version}{suffix}.exe"]
        else:
            candidates = [root / "bin" / f"python{base_version}{suffix}"]
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
    return None


def _is_python_discovery_failure(output: str) -> bool:
    """True when uv failed to *find or provision* an interpreter.

    Covers both lockdown flavors we've seen in the field: the AppData write
    block (os error 1260) and a ``python-preference`` pinned to ``only-system``,
    which makes uv refuse the managed interpreter it just downloaded. Callers
    use this to decide whether a system-Python fallback is worth attempting —
    an unrelated failure (disk full, permissions) must NOT divert into it.
    """
    lowered = output.lower()
    return any(
        marker in lowered
        for marker in (
            "group policy",
            "os error 1260",
            "no interpreter found",
            "python preference is set to",
        )
    )


# ---------------------------------------------------------------------------
# Core installer logic
# ---------------------------------------------------------------------------
# Keep in step with bfs2/ui/streamlit_launcher._DISCONNECTED_SESSION_TTL_SECONDS
# and .streamlit/config.toml. The TTL keeps a disconnected session's *state*
# for 24h so a reloaded page can re-attach to the background stage job it
# started; it does not keep a script alive (Streamlit stops the script the
# moment the websocket closes). The generated launchers run
# `python -m streamlit run` on the packaged bfs2/ui/streamlit_entrypoint.py, so
# Streamlit reads the wheel's bfs2/ui/.streamlit/config.toml (theme) and serves
# bfs2/ui/static (Inter fonts); the TTL is still passed on the command line.
_STREAMLIT_TTL_FLAG = "--server.disconnectedSessionTTL 86400"


def _packaged_streamlit_entrypoint(bfs_dir: Path) -> Path | None:
    """The installed ``bfs2/ui/streamlit_entrypoint.py`` in ``bfs_dir``'s venv, or None."""
    tail = Path("site-packages") / "bfs2" / "ui" / "streamlit_entrypoint.py"
    venv = bfs_dir / ".venv"
    candidates = [venv / "Lib" / tail] if IS_WINDOWS else sorted(venv.glob(f"lib/python*/{tail.as_posix()}"))
    return next((c for c in candidates if c.is_file()), None)


class BFS2Installer:
    """Handles the full BFS2 installation."""

    def __init__(
        self,
        install_dir: str | Path,
        python_version: str = DEFAULT_PYTHON,
        gpu: bool = True,
        install_cp3: bool = True,
        dev: bool = False,
        models_path: str | Path | None = None,
        log_fn=None,
        shortcuts: bool = True,
    ):
        self.install_dir = Path(install_dir).resolve()
        self.python_version = python_version
        self.gpu = gpu
        self.install_cp3 = install_cp3
        self.dev = dev
        self.models_path = Path(models_path).expanduser() if models_path else None
        self.shortcuts = shortcuts
        self.log = log_fn or print
        self._uv: str | None = None
        self._using_bundled_source = False
        self._bundled_wheel: Path | None = None
        self._torch_index_url: str | None = None  # resolved on first use via _select_torch_index
        self._ssl_ctx: ssl.SSLContext | None = None  # resolved on first use via _ssl_context
        # Normalized names of dists pre-installed from fork wheels; excluded
        # from the main uv resolve so uv can't downgrade/source-build them (the
        # only cp314t artifact is the local wheel, not on any index).
        self._preinstalled_dist_names: set[str] = set()
        # Normalized names of dists that CANNOT be installed on this interpreter
        # (no wheel published, no buildable sdist). Also excluded from the main
        # resolve, but for the opposite reason: they are absent rather than
        # already present, so leaving them in would make uv attempt a source
        # build that is guaranteed to fail.
        self._unavailable_dist_names: set[str] = set()
        self._normalize_requested_python_version()

    def _mark_preinstalled(self, name: str) -> None:
        """Record a fork-wheel dist so it is dropped from the main uv resolve."""
        self._preinstalled_dist_names.add(_dist_name(name))

    def _mark_unavailable(self, name: str) -> None:
        """Record a dist with no installable artifact so the resolve skips it."""
        self._unavailable_dist_names.add(_dist_name(name))

    def _select_torch_index(self) -> str:
        """Pick the PyTorch wheel index based on the installed NVIDIA driver.

        Default is cu132 (needs driver R580+ for Blackwell). If nvidia-smi
        reports a driver major < 580, falls back to cu130 (R570 baseline).
        If nvidia-smi is unavailable (no GPU, or CLI missing), defaults to cu132
        on the assumption that the user requested GPU install for a reason.
        Result is cached for the lifetime of the installer.
        """
        if self._torch_index_url is not None:
            return self._torch_index_url
        if not self.gpu:
            self._torch_index_url = PYTORCH_CU132_INDEX
            return self._torch_index_url
        try:
            result = _run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                log_fn=lambda _msg: None,
            )
            if result.returncode == 0 and result.stdout:
                first_line = result.stdout.strip().splitlines()[0].strip()
                driver_major = int(first_line.split(".")[0])
                if driver_major >= CU132_MIN_DRIVER_MAJOR:
                    self.log(
                        f"  Detected NVIDIA driver {first_line} (>= R{CU132_MIN_DRIVER_MAJOR}). "
                        "Using PyTorch CUDA 13.2 wheels."
                    )
                    self._torch_index_url = PYTORCH_CU132_INDEX
                else:
                    self.log(
                        f"  Detected NVIDIA driver {first_line} (< R{CU132_MIN_DRIVER_MAJOR}). "
                        "Falling back to PyTorch CUDA 13.0 wheels — Blackwell perf "
                        "improvements present only in cu132 will be unavailable. "
                        f"Update your driver to R{CU132_MIN_DRIVER_MAJOR}+ for cu132."
                    )
                    self._torch_index_url = PYTORCH_CU130_INDEX
                return self._torch_index_url
        except (FileNotFoundError, ValueError, IndexError, OSError):
            pass
        self.log(
            "  Could not detect NVIDIA driver via nvidia-smi. "
            f"Defaulting to PyTorch CUDA 13.2. If your driver is < R{CU132_MIN_DRIVER_MAJOR}, "
            "torch install will fail — re-run with cu130 by editing PYTORCH_CU132_INDEX."
        )
        self._torch_index_url = PYTORCH_CU132_INDEX
        return self._torch_index_url

    def _ssl_context(self) -> ssl.SSLContext:
        """Return a verifying TLS context that works inside the frozen EXE.

        A PyInstaller freeze has no CA store of its own, so the stdlib default
        context can't build a trust chain to GitHub's CDN and every fork-wheel
        download fails with ``CERTIFICATE_VERIFY_FAILED: unable to get local
        issuer certificate``. Resolve a context with a layered fallback so it
        works whether the machine trusts public CAs or a corporate MITM root:

        1. ``SSL_CERT_FILE`` / ``REQUESTS_CA_BUNDLE`` env var (admin override).
        2. ``truststore`` — delegates verification to the OS trust store
           (Windows CryptoAPI), which already contains corporate roots.
        3. ``certifi`` cacert.pem — bundled public-CA set (covers the GitHub
           CDN chain that is the reported failure).
        4. stdlib default (last resort; warn — it is what already fails).

        Computed once and cached for the installer's lifetime.
        """
        if getattr(self, "_ssl_ctx", None) is not None:
            return self._ssl_ctx

        for env_var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
            cafile = os.environ.get(env_var)
            if cafile and Path(cafile).is_file():
                self._ssl_ctx = ssl.create_default_context(cafile=cafile)
                return self._ssl_ctx

        try:
            import truststore

            self._ssl_ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            return self._ssl_ctx
        except Exception:
            pass

        try:
            import certifi

            self._ssl_ctx = ssl.create_default_context(cafile=certifi.where())
            return self._ssl_ctx
        except Exception:
            pass

        self.log(
            "  WARNING: no truststore/certifi CA bundle available; falling back "
            "to the system default TLS context. Downloads may fail with "
            "CERTIFICATE_VERIFY_FAILED on machines without a usable CA store."
        )
        self._ssl_ctx = ssl.create_default_context()
        return self._ssl_ctx

    def _download_file(self, url: str, dest: Path, *, timeout: int = 120) -> None:
        """Download ``url`` to ``dest`` using the verified TLS context.

        ``urlopen`` follows the GitHub 302 → ``objects.githubusercontent.com``
        redirect and applies the context to the redirected HTTPS host too.
        Callers keep their own try/except + SHA256 verification.
        """
        with urllib.request.urlopen(url, timeout=timeout, context=self._ssl_context()) as resp, dest.open("wb") as out:
            shutil.copyfileobj(resp, out)

    # -- Steps ---------------------------------------------------------------

    def _redirect_uv_dirs_into_install_path(self) -> None:
        bfs_dir = self.install_dir / "BFS"
        env = _uv_dir_env(bfs_dir)
        for value in {env["UV_PYTHON_INSTALL_DIR"], env["UV_CACHE_DIR"], env["TMP"]}:
            Path(value).mkdir(parents=True, exist_ok=True)
        os.environ.update(env)
        # CPython caches tempfile.gettempdir() in a module global on first use
        # and never re-reads TMP/TEMP/TMPDIR, so updating os.environ alone is not
        # enough: the GUI keeps running between installs, and a second install
        # into a different directory kept writing wheel downloads and the uv
        # --overrides file into the FIRST install's .uv-tmp (and died with
        # FileNotFoundError once that directory was removed).
        tempfile.tempdir = env["TMP"]
        self.log(f"  Redirecting uv Python/cache/temp into {bfs_dir} (avoids AppData group-policy block)")
        self.log(f"    UV_PYTHON_INSTALL_DIR = {env['UV_PYTHON_INSTALL_DIR']}")
        self.log(f"    UV_CACHE_DIR          = {env['UV_CACHE_DIR']}")
        self.log(f"    TMP/TEMP              = {env['TMP']}")

        # A machine-level python-preference of "only-system" makes uv refuse the
        # managed interpreter it just downloaded ("No interpreter found for
        # Python 3.14 ... the Python preference is set to 'only system'"), which
        # breaks 3.14/3.14t outright since no system build of those exists.
        # "managed" is uv's own default: prefer managed, still allow the system
        # interpreters the fallback paths below hand to `uv venv`.
        #
        # UV_MANAGED_PYTHON / UV_NO_MANAGED_PYTHON are the newer spelling of the
        # same setting and uv rejects EITHER of them alongside a preference
        # ("the argument '--python-preference' cannot be used with
        # '--managed-python'"), on presence rather than value — so leaving one
        # set would break every uv command, not just this one. Drop them first.
        for conflicting in ("UV_MANAGED_PYTHON", "UV_NO_MANAGED_PYTHON"):
            os.environ.pop(conflicting, None)
        previous_preference = os.environ.get("UV_PYTHON_PREFERENCE")
        os.environ["UV_PYTHON_PREFERENCE"] = "managed"
        if previous_preference and previous_preference != "managed":
            self.log(f"    UV_PYTHON_PREFERENCE  = managed (overriding '{previous_preference}')")
        else:
            self.log("    UV_PYTHON_PREFERENCE  = managed")

    def run_all(self) -> bool:
        """Execute the full installation. Returns True on success."""
        try:
            self._redirect_uv_dirs_into_install_path()
        except OSError as e:
            self.log(f"\nERROR while configuring uv directories: {e}")
            return False
        steps = [
            ("Checking/installing uv", self._step_install_uv),
            ("Cloning BFS2 repository", self._step_clone_repo),
            ("Creating main environment", self._step_create_main_env),
            ("Installing BFS2", self._step_install_bfs2),
        ]
        if self.models_path is not None:
            steps.append(("Copying models folder", self._step_copy_models))
        if self.install_cp3:
            steps.append(("Creating CP3 environment", self._step_create_cp3_env))
        steps.append(("Creating launch scripts", self._step_create_launchers))
        if IS_WINDOWS:
            steps.append(("Registering BFS2 in Settings > Apps", self._step_register_windows_app))
        steps.append(("Verifying installation", self._step_verify))

        for i, (desc, fn) in enumerate(steps, 1):
            self.log(f"\n[{i}/{len(steps)}] {desc}...")
            try:
                fn()
            except Exception as e:
                self.log(f"\nERROR in step '{desc}': {e}")
                return False

        self.log("\n" + "=" * 50)
        self.log("  Installation complete!")
        self.log("=" * 50)
        self._print_summary()
        return True

    def _normalize_requested_python_version(self):
        """Surface warnings about wheel availability for the chosen Python version."""
        if self.python_version == "3.14":
            # Upstream pylibCZIrw on PyPI has no cp314 wheels yet. We
            # pre-install it from a fork release before the main
            # `uv pip install` runs so the resolve sees it as already
            # satisfied. Drop this hop once upstream ships cp314.
            self.log(
                "  NOTE: Python 3.14 selected. Upstream pylibCZIrw has no cp314 "
                "wheels on PyPI yet; the installer will pre-install pylibCZIrw "
                f"{PYLIBCZIRW_CP314_VERSION} from a derekthirstrup fork release."
            )
        if self.python_version == "3.14t":
            # cp314t wheel coverage on PyPI is platform-asymmetric. The
            # installer fills the gaps from derekthirstrup fork releases
            # before uv's main resolve runs:
            #
            # All platforms (Linux + Windows):
            #   - pylibCZIrw                 (CZI reader, Cython source-built)
            #   - opencv-python-headless     (rebuilt with PR #1051's patch)
            #
            # Windows-only (Linux has these on PyPI as of cupy 14.1.0):
            #   - cupy-cuda13x  (14.0.1+py314.fork wheel; PyPI lacks
            #                    cp314t for Windows at any version)
            #   - fastrlock     (only needed because the Windows cupy
            #                    fork wheel is 14.0.x which still
            #                    requires it; cupy 14.1.0 dropped the dep)
            #   - pywin32, PySide6  (Windows-specific deps, retagged wheels)
            #
            # Some packages (cupy, opencv, PySide6, pywin32) aren't yet
            # declared free-threading-safe upstream, so CPython will
            # auto-re-enable the GIL when they import. BFS2's own code
            # still benefits from free-threading until that point.
            self.log(
                "  NOTE: Python 3.14t (free-threaded) selected. Fork "
                "wheels for cp314t-missing deps will be pre-installed: "
                "pylibCZIrw + opencv-python-headless on "
                "all platforms; cupy-cuda13x + fastrlock + pywin32 on "
                "Windows only (Linux gets cupy 14.1.0 from "
                "PyPI). Torch 2.12.1 has upstream cp314t wheels and "
                "installs normally. Some packages haven't declared "
                "free-threading safety yet, so CPython will auto-re-enable "
                "the GIL when they're imported."
            )
            if not PYSIDE6_CP314T_SHA256:
                self.log(
                    "  NOTE: No cp314t PySide6 wheel is pinned yet, so PySide6 "
                    "and napari will be dropped from this install and the "
                    "napari viewer will be unavailable on 3.14t. Headless "
                    "processing is unaffected. Use Python 3.13 or 3.14 if you "
                    "need the viewer."
                )

    def _step_install_uv(self):
        self._uv = _find_uv()
        if self._uv:
            self.log(f"  uv found: {self._uv}")
            return

        self.log("  Installing uv package manager...")
        if IS_WINDOWS:
            _run(
                ["powershell", "-ExecutionPolicy", "Bypass", "-c", "irm https://astral.sh/uv/install.ps1 | iex"],
                log_fn=self.log,
            )
            # Refresh PATH
            for p in [
                Path.home() / ".local" / "bin",
                Path.home() / ".cargo" / "bin",
                Path(os.environ.get("LOCALAPPDATA", "")) / "uv" / "bin",
            ]:
                if p.exists():
                    os.environ["PATH"] = f"{p}{os.pathsep}{os.environ['PATH']}"
        else:
            _run(
                ["bash", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"],
                log_fn=self.log,
            )
            local_bin = Path.home() / ".local" / "bin"
            if local_bin.exists():
                os.environ["PATH"] = f"{local_bin}{os.pathsep}{os.environ['PATH']}"

        self._uv = _find_uv()
        if not self._uv:
            raise RuntimeError("Failed to install uv. Install manually: https://docs.astral.sh/uv/")
        self.log(f"  uv installed: {self._uv}")

    def _step_clone_repo(self):
        bfs_dir = self.install_dir / "BFS"
        self.install_dir.mkdir(parents=True, exist_ok=True)
        self._bundled_wheel = self._find_bundled_wheel()

        if self._bundled_wheel:
            self.log(f"  Using bundled wheel from {self._bundled_wheel}")
            bfs_dir.mkdir(parents=True, exist_ok=True)
            return

        bundled = self._find_bundled_source()

        if bundled:
            self._using_bundled_source = True
            self.log(f"  Using bundled source from {bundled}")

            if bundled.resolve() == bfs_dir.resolve():
                self._verify_source_tree(bfs_dir)
                return

            refresh_needed = True
            if bfs_dir.exists():
                try:
                    self._verify_source_tree(bfs_dir)
                except RuntimeError as e:
                    self.log(f"  Existing staged source is unusable: {e}")
                else:
                    installed_version = self._read_installed_version(bfs_dir)
                    expected_version = BFS2_VERSION if BFS2_VERSION != "__VERSION__" else None
                    if expected_version and installed_version != expected_version:
                        found = f"v{installed_version}" if installed_version else "an unknown version"
                        self.log(
                            f"  Existing staged source is {found}, "
                            f"but installer expects v{expected_version}. Refreshing..."
                        )
                    else:
                        self.log(f"  Reusing existing staged source at {bfs_dir}")
                        refresh_needed = False

            if refresh_needed:
                self._copy_source_tree(bundled, bfs_dir)
            return

        if not (bfs_dir / "pyproject.toml").exists():
            self.log(f"  Cloning {BFS2_REPO_URL} (branch: {BFS2_BRANCH})...")
            self.install_dir.mkdir(parents=True, exist_ok=True)
            result = _run(
                ["git", "clone", "--depth", "1", "--branch", BFS2_BRANCH, BFS2_REPO_URL, str(bfs_dir)],
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"git clone failed (exit {result.returncode})")
        else:
            self._verify_source_tree(bfs_dir)
            installed_version = self._read_installed_version(bfs_dir)
            expected_version = BFS2_VERSION if BFS2_VERSION != "__VERSION__" else None
            if expected_version and installed_version != expected_version:
                found = f"v{installed_version}" if installed_version else "an unknown version"
                self.log(f"  Existing source is {found}, but installer expects v{expected_version}. Updating...")
                self._update_existing_clone(bfs_dir)
            else:
                self.log(f"  BFS2 source already exists at {bfs_dir} (v{installed_version})")

    def _copy_source_tree(self, src: Path, dst: Path):
        """Copy source tree without preserving any permissions or ACLs.

        shutil helpers on Windows can still preserve file metadata or ACLs from
        PyInstaller's extracted temp tree. This walks the tree manually and
        copies raw bytes into freshly created files so the destination inherits
        normal permissions from the chosen install directory.
        """
        self._copy_tree_fresh(src, dst, reset_dst=True)
        self._verify_source_tree(dst)

    def _copy_tree_fresh(self, src: Path, dst: Path, *, reset_dst: bool = False):
        """Walk ``src`` and copy every file into ``dst`` with fresh ACLs."""
        if reset_dst and dst.exists():
            self.log(f"  Resetting tree at {dst}")
            shutil.rmtree(dst)

        for dirpath, _dirnames, filenames in os.walk(src):
            rel = Path(dirpath).relative_to(src)
            dst_dir = dst / rel
            dst_dir.mkdir(parents=True, exist_ok=True)
            self._make_writable(dst_dir, is_dir=True)
            for fname in filenames:
                src_file = Path(dirpath) / fname
                dst_file = dst_dir / fname
                self._copy_file_fresh(src_file, dst_file)

    def _copy_file_fresh(self, src: Path, dst: Path):
        """Copy file contents without carrying over source ACLs or metadata."""
        tmp_file = dst.parent / f".{dst.name}.tmp-copy"

        with src.open("rb") as src_handle, tmp_file.open("wb") as dst_handle:
            shutil.copyfileobj(src_handle, dst_handle, length=1024 * 1024)
            dst_handle.flush()
            os.fsync(dst_handle.fileno())

        self._make_writable(tmp_file)
        os.replace(tmp_file, dst)
        self._make_writable(dst)

    def _make_writable(self, path: Path, *, is_dir: bool = False):
        """Best-effort writable permissions for staged install files."""
        try:
            if IS_WINDOWS:
                mode = stat.S_IREAD | stat.S_IWRITE
                if is_dir:
                    mode |= stat.S_IEXEC
                os.chmod(path, mode)
            elif is_dir:
                path.chmod(0o755)
            else:
                path.chmod(0o644)
        except OSError:
            # Permissions are best-effort; verification below catches real failures.
            pass

    def _verify_source_tree(self, dst: Path):
        """Fail early if critical metadata files are unreadable after staging."""
        required_files = [
            dst / "pyproject.toml",
            dst / "README.md",
        ]
        for path in required_files:
            if not path.exists():
                raise RuntimeError(f"Bundled source is missing required file: {path}")
            try:
                self._read_file_bytes(path)
                if path.name == "pyproject.toml":
                    self._read_file_text(path)
            except OSError as e:
                raise RuntimeError(f"Bundled source file is not readable: {path}: {e}") from e

        # Confirm staged content matches bundled content so we catch partial or
        # security-filtered copies before invoking uv.
        source_root = self._find_bundled_source()
        if not source_root:
            return

        for rel_path in [Path("pyproject.toml"), Path("README.md")]:
            src_file = source_root / rel_path
            dst_file = dst / rel_path
            if src_file.exists() and dst_file.exists():
                if self._sha256(src_file) != self._sha256(dst_file):
                    raise RuntimeError(f"Bundled source file was copied incorrectly: {dst_file}")

    def _step_copy_models(self):
        """Copy the user-supplied models folder (or zip) into <install>/BFS/models/.

        Accepts either a directory or a ``.zip`` archive. When a zip is given,
        it's extracted to a temp dir and then the extracted tree is scanned for
        a ``models`` subfolder; if one is present, that subfolder becomes the
        copy source, otherwise the extraction root itself is the source. Same
        rule applies to directory inputs, so users can point at either their
        ``models/`` folder or its parent.
        """
        src = self.models_path
        if src is None:
            return

        if not src.exists():
            raise RuntimeError(
                f"Models path does not exist: {src}. Pass a directory or .zip archive, "
                f"or re-run without --models-path to skip."
            )

        bfs_dir = self.install_dir / "BFS"
        if not bfs_dir.exists():
            raise RuntimeError(f"BFS source tree missing at {bfs_dir}; cannot place models.")

        with tempfile.TemporaryDirectory(prefix="bfs2-models-") as tmp_str:
            tmp_dir = Path(tmp_str)

            if src.is_file():
                if src.suffix.lower() != ".zip":
                    raise RuntimeError(
                        f"Unsupported archive format: {src.suffix}. Only .zip is supported; "
                        f"unpack manually and pass the folder instead."
                    )
                self.log(f"  Extracting {src.name}...")
                with zipfile.ZipFile(src) as zf:
                    tmp_root = tmp_dir.resolve()
                    for member in zf.namelist():
                        member_path = (tmp_root / member).resolve()
                        try:
                            member_path.relative_to(tmp_root)
                        except ValueError:
                            raise RuntimeError(
                                f"Zip archive contains unsafe path: {member}. "
                                "Unpack manually and pass the folder instead."
                            )
                    zf.extractall(tmp_dir)
                scan_root = tmp_dir
            else:
                scan_root = src

            models_root = self._locate_models_root(scan_root)
            dst = bfs_dir / "models"
            self.log(f"  Copying models from {models_root} to {dst}")
            self._copy_tree_fresh(models_root, dst, reset_dst=False)
            self._report_copied_models(models_root, dst)

    def _report_copied_models(self, source_root: Path, dest_dir: Path):
        """Log the models this run copied, warning when it copied none.

        Reporting only ``segmentation_models/{nuclei,cell}`` meant a bundle using
        the legacy ``cellpose/`` tree name — or a variant layout — copied fine but
        printed nothing, so a silent mis-copy looked identical to a good one. Scan
        for role dirs at any depth instead.

        Scanning ``source_root`` rather than ``dest_dir`` is deliberate: the copy
        merges (``reset_dst=False``), so models from an earlier install survive in
        the destination and a flattened or empty source would otherwise report
        *those* as freshly copied. Counts come from the source; paths are
        translated to the destination so the user sees where the models now live.
        """
        found = False
        for role in ("nuclei", "cell"):
            for role_dir in sorted(source_root.rglob(role)):
                if not role_dir.is_dir():
                    continue
                count = sum(1 for p in role_dir.iterdir() if not p.name.startswith("."))
                if count:
                    installed = dest_dir / role_dir.relative_to(source_root)
                    self.log(f"  Found {count} {role} model(s) at {installed}")
                    found = True
        if not found:
            self.log(
                f"  WARNING: no nuclei/cell models found in {source_root}. "
                f"Cellpose models must live in a 'nuclei' or 'cell' subfolder "
                f"(e.g. models/segmentation_models/nuclei/<model>); pass the folder "
                f"that *contains* 'models', not a role folder itself."
            )

    @staticmethod
    def _locate_models_root(scan_root: Path) -> Path:
        """Return the ``models/`` folder if it exists under ``scan_root``, else ``scan_root``.

        Handles both "zipped the models folder" and "zipped the contents" layouts,
        including nested wrappers like ``BFS/models/...``.  Matching is case-insensitive.
        """
        if not scan_root.is_dir():
            return scan_root
        # Top-level check first (fast path).
        for child in scan_root.iterdir():
            if child.is_dir() and child.name.lower() == "models":
                return child
        # Recursive fallback for wrapped archives (e.g. repo-root zip).
        for match in scan_root.rglob("*"):
            if match.is_dir() and match.name.lower() == "models":
                return match
        return scan_root

    def _read_file_bytes(self, path: Path) -> bytes:
        """Read a file, retrying on transient Windows sharing violations."""
        last_error: OSError | None = None
        attempts = 12 if IS_WINDOWS else 1
        delay = 0.5

        for attempt in range(1, attempts + 1):
            try:
                return path.read_bytes()
            except OSError as e:
                last_error = e
                if not self._is_retryable_windows_lock(e) or attempt == attempts:
                    break
                if attempt == 1:
                    self.log(f"  Waiting for Windows to release {path.name}...")
                time.sleep(delay)
                delay = min(delay * 1.5, 3.0)

        raise last_error  # type: ignore[misc]

    def _read_file_text(self, path: Path) -> str:
        """Read text with the same retry behavior used for binary reads."""
        return self._read_file_bytes(path).decode("utf-8")

    def _is_retryable_windows_lock(self, error: OSError) -> bool:
        """Return True for Windows errors that usually indicate a transient file lock."""
        if not IS_WINDOWS:
            return False
        winerror = getattr(error, "winerror", None)
        return error.errno in {errno.EACCES, errno.EPERM} or winerror in {5, 32, 33}

    def _sha256(self, path: Path) -> str:
        """Hash file contents without loading the full file into memory."""
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _venv_python(self, venv_dir: Path) -> str:
        """Return the interpreter path inside a uv-created virtualenv."""
        if IS_WINDOWS:
            return str(venv_dir / "Scripts" / "python.exe")
        return str(venv_dir / "bin" / "python")

    def _find_bundled_source(self) -> Path | None:
        """Check common locations for bundled BFS2 source."""
        # When running from PyInstaller bundle
        if getattr(sys, "_MEIPASS", None):
            candidate = Path(sys._MEIPASS) / "bfs2_source"
            if (candidate / "pyproject.toml").exists():
                return candidate

        # When running from repo directly
        repo_root = Path(__file__).resolve().parent.parent
        if (repo_root / "pyproject.toml").exists():
            return repo_root

        return None

    def _find_bundled_wheel(self) -> Path | None:
        """Return a bundled BFS2 wheel when present."""
        if getattr(sys, "_MEIPASS", None):
            wheel_dir = Path(sys._MEIPASS) / "bundled_wheels"
            matches = sorted(wheel_dir.glob("bfs2-*.whl"))
            if matches:
                return matches[-1]
        return None

    def _find_bundled_prebuilt_wheel(self, wheel_filename: str) -> Path | None:
        """Return a prebuilt dependency wheel bundled into the installer, if present.

        The installer-build CI stages prebuilt wheels (e.g. mahotas for the
        Windows cp313/cp314 ABIs PyPI doesn't cover) into the PyInstaller bundle
        so the install needs neither a C++ compiler nor network access to a
        possibly-private wheel-release host. Returns None when running from the
        repo (not frozen) or when the wheel was not bundled.
        """
        if getattr(sys, "_MEIPASS", None):
            candidate = Path(sys._MEIPASS) / "bundled_wheels" / wheel_filename
            if candidate.exists():
                return candidate
        return None

    def _read_installed_version(self, bfs_dir: Path) -> str | None:
        """Read the version from an existing BFS2 source tree's pyproject.toml."""
        pyproject = bfs_dir / "pyproject.toml"
        if not pyproject.exists():
            return None
        try:
            import tomllib

            with open(pyproject, "rb") as f:
                data = tomllib.load(f)
            return data.get("project", {}).get("version")
        except (OSError, tomllib.TOMLDecodeError):
            return None

    def _update_existing_clone(self, bfs_dir: Path):
        """Update an existing git clone to match BFS2_BRANCH."""
        try:
            result = _run(
                ["git", "fetch", "--depth", "1", "origin", BFS2_BRANCH],
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode == 0:
                result = _run(
                    ["git", "checkout", "FETCH_HEAD"],
                    cwd=bfs_dir,
                    log_fn=self.log,
                )
                if result.returncode == 0:
                    self._verify_source_tree(bfs_dir)
                    self.log(f"  Updated to {BFS2_BRANCH}")
                    return
        except RuntimeError as e:
            self.log(f"  Updated checkout failed verification: {e}")

        # Fallback: remove and re-clone
        self.log(f"  Git update failed; re-cloning from {BFS2_BRANCH}...")
        shutil.rmtree(bfs_dir)
        result = _run(
            ["git", "clone", "--depth", "1", "--branch", BFS2_BRANCH, BFS2_REPO_URL, str(bfs_dir)],
            log_fn=self.log,
        )
        if result.returncode != 0:
            raise RuntimeError(f"git clone failed (exit {result.returncode})")

    def _find_system_python(self, desired: str, minimum: tuple[int, int]) -> str | None:
        """Find a system-installed Python >= ``minimum``, preferring ``desired``.

        ``desired`` is passed in rather than read off self.python_version because
        the CP3 env needs CP3_PYTHON (3.12), not the main env's version — hunting
        for the main env's 3.14t there would defeat the whole point of the split.
        ``minimum`` differs for the same reason: the main env must clear
        pyproject's ``requires-python = ">=3.13"`` or the bfs2 wheel refuses to
        install, while CP3 legitimately wants 3.12.
        """
        # Candidate executable names, ordered by preference. If a free-threaded
        # build (e.g. "3.14t") was requested, try the t-suffixed binary first
        # since it's a distinct interpreter from the GIL build.
        candidates: list[str] = []
        is_free_threaded = desired.endswith("t")
        base = desired[:-1] if is_free_threaded else desired
        major_minor = base.split(".")
        if len(major_minor) == 2:
            if is_free_threaded:
                candidates.append(f"python{base}t")
            candidates.append(f"python{base}")
        candidates += ["python3.13", "python3.12", "python3", "python"]
        if IS_WINDOWS:
            # Also check common Windows install locations, most-preferred first.
            # Collect then prepend as a block: inserting at index 0 inside the
            # loop reversed the list, so `desired` ended up probed LAST and a
            # lower version that merely cleared `minimum` won. With the exact-tag
            # check in _step_create_main_env that turned "3.14 is installed at
            # C:\Python314" into an abort.
            windows_candidates: list[str] = []
            for ver in [base, "3.13", "3.12"]:
                ver_nodot = ver.replace(".", "")
                for prefix in [
                    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / f"Python{ver_nodot}",
                    Path("C:/Python" + ver_nodot),
                    Path("C:/Program Files/Python" + ver_nodot),
                ]:
                    exe = prefix / "python.exe"
                    if exe.exists():
                        windows_candidates.append(str(exe))
            candidates = windows_candidates + candidates

        for name in candidates:
            path = shutil.which(name) or (name if Path(name).is_file() else None)
            if not path:
                continue
            try:
                out = subprocess.run(
                    [path, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                ).stdout.strip()
                # e.g. "Python 3.13.1"
                m = re.search(r"(\d+)\.(\d+)", out)
                if m and (int(m.group(1)), int(m.group(2))) >= minimum:
                    return path
            except Exception:
                continue
        return None

    def _python_unavailable_message(self, requested: str, uv_output: str, *, is_main_env: bool) -> str:
        """Actionable error for "uv could not give us Python <requested>".

        Names every lockdown that produces this, because the uv message alone
        ("No interpreter found ... the Python preference is set to 'only system'")
        does not say where the preference came from.

        ``is_main_env`` picks the closing suggestion: the CP3 env is pinned to
        CP3_PYTHON regardless of ``--python``, so telling that caller to re-run
        with a different version would send the user in a circle.
        """
        message = (
            f"Could not provision Python {requested}.\n\n"
            f"uv reported:\n{uv_output.strip() or '(no output)'}\n\n"
            "Common causes and fixes:\n"
            "  1. uv is restricted to system interpreters. Clear whichever of these "
            "is set, then re-run:\n"
            "       UV_PYTHON_PREFERENCE (must not be 'only-system'/'system')\n"
            "       UV_NO_MANAGED_PYTHON / UV_MANAGED_PYTHON\n"
            "       the `python-preference` key in uv.toml "
            "(%APPDATA%\\uv\\uv.toml on Windows, ~/.config/uv/uv.toml otherwise)\n"
            "  2. Group policy blocks uv's Python directory (os error 1260). Ask IT to "
            "whitelist the install dir's .uv-python folder.\n"
            "  3. Python downloads are disabled (UV_PYTHON_DOWNLOADS=never). Unset it, or "
            f"install Python {requested} from https://www.python.org/downloads/ first."
        )
        if not is_main_env:
            # `--python` does not reach the CP3 env — it is pinned to CP3_PYTHON.
            message += (
                f"\n\nPython {CP3_PYTHON} is required by the Cellpose 3 denoising environment "
                "specifically (cellpose 3 caps numpy<2.1, which has no wheel for newer "
                "Python). To finish the install without denoising, re-run with `--no-cp3`."
            )
        elif requested != DEFAULT_PYTHON:
            # Only worth suggesting when it is actually a different choice — the
            # default is the one version allowed to accept a different system build.
            message += (
                f"\n\nYou can also re-run the installer with `--python {DEFAULT_PYTHON}`, "
                "which is allowed to fall back to a different system interpreter."
            )
        return message

    def _step_create_main_env(self):
        bfs_dir = self.install_dir / "BFS"
        venv_dir = bfs_dir / ".venv"

        if venv_dir.exists():
            self.log("  Removing existing .venv...")
            shutil.rmtree(venv_dir)

        self.log(f"  Creating venv with Python {self.python_version}...")
        python_arg = self._resolve_uv_python_path(self.python_version) or self.python_version
        result = _run(
            [self._uv, "venv", "--python", python_arg, str(venv_dir)],
            log_fn=self.log,
        )

        if result.returncode != 0 and _is_python_discovery_failure(result.stdout or ""):
            self.log("  uv could not provide a Python interpreter. Searching for a system-installed Python...")
            # Search for the version that was actually requested: uv's discovery
            # misses interpreters that _find_system_python probes explicitly
            # (C:\Python314, %LOCALAPPDATA%\Programs\Python\Python314, ...), so a
            # correct 3.14 install is still reachable when .uv-python is blocked.
            system_py = self._find_system_python(self.python_version, (3, 13))
            if system_py and self.python_version != DEFAULT_PYTHON:
                # Accepting a *different* version is only OK for the default.
                # Someone who deliberately picked 3.14 or 3.14t did so for the
                # ABI, and silently handing them 3.13 would invalidate any
                # cp314/cp314t wheels built to match. The candidate list falls
                # through to other versions and the Windows paths carry no
                # free-threaded marker, so verify by asking the interpreter.
                found = self._interpreter_minor_tag(system_py)
                if found != self.python_version:
                    self.log(
                        f"  Ignoring system Python {system_py}: it reports "
                        f"{found or 'an unknown version'}, not the requested {self.python_version}."
                    )
                    system_py = None
            if system_py:
                self.log(f"  Found system Python: {system_py}")
                # Clean up failed venv attempt
                if venv_dir.exists():
                    shutil.rmtree(venv_dir)
                result = _run(
                    [self._uv, "venv", "--python", system_py, str(venv_dir)],
                    log_fn=self.log,
                )
                if result.returncode != 0:
                    raise RuntimeError(f"Failed to create venv with system Python ({system_py}): {result.stderr}")
            else:
                raise RuntimeError(
                    self._python_unavailable_message(self.python_version, result.stdout or "", is_main_env=True)
                )
        elif result.returncode != 0:
            raise RuntimeError(f"Failed to create venv: {result.stderr}")

        self._ensure_pip(venv_dir)
        self._validate_venv_python(venv_dir)
        self._warn_if_venv_variant_mismatch(venv_dir, self.python_version)

    def _step_install_bfs2(self):
        bfs_dir = self.install_dir / "BFS"
        venv_dir = bfs_dir / ".venv"

        # Pre-install fork wheels for deps that lack upstream Python 3.14
        # wheels (covers both regular cp314 and free-threaded cp314t).
        # pylibCZIrw is a core dep (bfs2.io.czi_reader); cupy is in the [gpu]
        # extra. Must run before uv's main resolve so it sees them as already
        # satisfied and doesn't attempt source builds.
        self._preinstall_pylibczirw_py314(venv_dir, bfs_dir)
        # fastrlock must be installed before cupy — uv's resolver picks up
        # cupy's Requires-Dist: fastrlock>=0.5 during the cupy install and
        # would try to source-build it from PyPI if not already satisfied.
        self._preinstall_fastrlock_py314(venv_dir, bfs_dir)
        self._preinstall_cupy_py314(venv_dir, bfs_dir)
        # opencv ships only abi3 wheels which uv rejects on cp314t. Pre-install
        # a repackaged copy whose Tag has been rewritten to cp314-cp314t.
        self._preinstall_opencv_py314(venv_dir, bfs_dir)
        # pywin32 (napari transitive on Windows) — same retag situation.
        self._preinstall_pywin32_py314(venv_dir, bfs_dir)
        # PySide6 (napari GUI dep) — same abi3 retag situation as opencv.
        self._preinstall_pyside6_py314(venv_dir, bfs_dir)
        # triton-windows ([compile] extra) has no cp314t wheel on PyPI; pre-install
        # a source-built cp314t wheel so torch.compile/TRT work on 3.14t Windows.
        # No-op on 3.13/3.14 (installed from PyPI post-resolve) and off-Windows.
        self._preinstall_triton_py314(venv_dir, bfs_dir)
        # mahotas (cp_measure transitive) has no cp313/cp314 win_amd64 wheel on
        # PyPI; pre-install a prebuilt one so Windows doesn't need a C++ compiler.
        self._preinstall_mahotas(venv_dir, bfs_dir)
        # centrosome (cp_measure's other compiled dep) has no cp314 wheel on PyPI
        # for ANY platform. No-op on 3.13 (upstream wheel) and on 3.14t, which
        # _preinstall_freethreaded below owns.
        self._preinstall_centrosome(venv_dir, bfs_dir)
        # Free-threaded (cp314t) gaps: zstandard/duckdb/numcodecs/centrosome have
        # no cp314t wheel on PyPI; pre-install prebuilt ones so 3.14t doesn't need
        # a compiler. No-op on every other ABI.
        self._preinstall_freethreaded(venv_dir, bfs_dir)

        # Always install the headless processing bundle (see BASE_INSTALL_EXTRAS).
        extras = list(BASE_INSTALL_EXTRAS)
        if self.gpu:
            extras.append("gpu")
        if self.dev:
            extras.append("dev")

        pkg_spec = "."
        if extras:
            pkg_spec = f".[{','.join(extras)}]"

        self.log(f"  Installing BFS2 with extras: {extras or ['base']}")
        if self._bundled_wheel:
            self.log("  Installing from bundled wheel...")
            result = _run(
                self._pip_install_cmd(venv_dir, "--no-deps", str(self._bundled_wheel)),
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"pip install failed: {result.stderr}")

            self._install_resolved_dependencies(venv_dir, bfs_dir, extras)
            self._install_tensorrt_stack(venv_dir, bfs_dir)
            self._install_triton_windows(venv_dir, bfs_dir)
            self._install_cupy_ctk_headers(venv_dir, bfs_dir)
            self._install_cpdino_backbone(venv_dir, bfs_dir)
            return
        if self._using_bundled_source:
            self.log("  Installing bundled source into the target environment...")
        if self._using_bundled_source and not self._bundled_wheel:
            self._verify_source_tree(bfs_dir)
        self.log("  This may take several minutes...")

        if self._preinstalled_dist_names or self._unavailable_dist_names:
            # Fork wheels were pre-installed, and/or some deps have no installable
            # artifact here (cp314t): install BFS2 WITHOUT deps, then resolve deps
            # separately so _install_resolved_dependencies can drop both sets.
            # Resolving `.[extras]` directly here would re-resolve those pyproject
            # ranges and downgrade/source-build them (the original Qt-binding
            # >=6.10 -> qmake source-build failure). The unavailable set must be
            # checked too: on a platform where nothing was pre-installed but the
            # Qt stack is unbuildable, the plain path below would ignore the
            # filter and reintroduce the source build.
            self.log("  Installing BFS2 (deps resolved separately to protect pre-installed wheels)...")
            result = _run(
                [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), "--no-deps", pkg_spec],
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"pip install failed: {result.stderr}")
            self._install_resolved_dependencies(venv_dir, bfs_dir, extras)
        else:
            result = _run(
                [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), pkg_spec],
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"pip install failed: {result.stderr}")
        self._install_tensorrt_stack(venv_dir, bfs_dir)
        self._install_triton_windows(venv_dir, bfs_dir)
        self._install_cupy_ctk_headers(venv_dir, bfs_dir)
        self._install_cpdino_backbone(venv_dir, bfs_dir)

    def _install_resolved_dependencies(self, venv_dir: Path, bfs_dir: Path, extras: list[str]) -> None:
        """Install BFS2's resolved dependencies, excluding pre-installed fork wheels.

        Shared by both install paths after BFS2 itself is installed ``--no-deps``.
        Drops distributions already pre-installed from fork wheels (so uv can't
        downgrade/source-build them), then installs the remaining base deps and,
        separately, the PyTorch packages via the CUDA wheel index.
        """
        dependency_requirements = self._resolve_dependency_requirements(extras)
        if not dependency_requirements:
            return
        base_requirements, pytorch_requirements = self._split_pytorch_requirements(dependency_requirements)
        base_requirements = self._drop_preinstalled_requirements(base_requirements)

        if base_requirements:
            self.log("  Installing BFS2 dependencies with uv...")
            overrides_text = self._uv_overrides_text()
            with tempfile.TemporaryDirectory(prefix="bfs2-uv-overrides-") as tmpdir:
                cmd = [self._uv, "pip", "install", "--python", self._venv_python(venv_dir)]
                if overrides_text:
                    overrides_file = Path(tmpdir) / "overrides.txt"
                    overrides_file.write_text(overrides_text, encoding="utf-8")
                    cmd += ["--overrides", str(overrides_file)]
                result = _run(cmd + base_requirements, cwd=bfs_dir, log_fn=self.log)
            if result.returncode != 0:
                raise RuntimeError(f"pip install failed: {result.stderr}")

        if pytorch_requirements:
            self.log("  Removing any preinstalled CPU PyTorch packages...")
            self._remove_pytorch_packages(venv_dir, bfs_dir)
            torch_cmd = [
                self._uv,
                "pip",
                "install",
                "--python",
                self._venv_python(venv_dir),
                "--reinstall",
            ]
            if self.gpu:
                torch_index = self._select_torch_index()
                # Pin torch/torchvision to the exact versions that match
                # the chosen CUDA index (both variants: torch 2.12.1).
                pytorch_requirements = self._torch_specs_for_index(torch_index)
                self.log("  Installing PyTorch CUDA packages with uv...")
                torch_cmd += ["--index-url", torch_index]
            else:
                self.log("  Installing PyTorch CPU-only packages with uv...")
            result = _run(
                torch_cmd + pytorch_requirements,
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"pip install failed: {result.stderr}")

    def _resolve_uv_python_path(self, requested: str) -> str | None:
        """Find a uv-managed Python whose version + ABI match ``requested``.

        ``uv venv --python 3.14`` happily substitutes the cp314t free-threaded
        build when only that variant is in uv's cache (the original cause of
        the cp314t cupy fork wheel landing in installs where the user picked
        3.14 GIL). ``uv python find 3.14`` has the same loose-matching
        behavior. So we resolve explicitly:

          1. ``uv python install <requested>`` — uv treats "3.14" and "3.14t"
             as distinct requests here, so this downloads the missing variant
             if needed and is a no-op when already present.
          2. Scan UV_PYTHON_INSTALL_DIR on disk (``_managed_python_executable``).
             We own that directory, so the interpreter uv just installed is at a
             known path — and unlike ``uv python list`` this cannot be filtered
             out by the machine's ``python-preference``.
          3. Fall back to ``uv python list --only-installed``, which also covers
             interpreters installed outside our directory:
               cpython-3.14.5-windows-x86_64-none              (GIL)
               cpython-3.14.5+freethreaded-windows-x86_64-none (free-threaded)
             Pick the line whose version matches AND whose ``+freethreaded``
             suffix matches the ``t`` in ``requested``.

        Returning the concrete path makes ``uv venv --python <path>`` byte-
        exact — no substitution possible, and immune to python-preference
        (uv checks explicit paths directly instead of running discovery).
        Returns None when no match is found; callers fall back to passing the
        version string and let uv do whatever it wants (with a post-creation
        warning if the variant diverges).
        """
        is_freethreaded = requested.endswith("t")
        base_version = requested[:-1] if is_freethreaded else requested

        self.log(f"  Ensuring uv-managed Python {requested} is available...")
        install_result = _run([self._uv, "python", "install", requested], log_fn=self.log)
        if install_result.returncode != 0:
            # Not fatal: a suitable interpreter may already exist somewhere uv
            # can see. Surface it though — a silent failure here is what made
            # the original 3.14 breakage so hard to diagnose.
            self.log(
                f"  WARNING: `uv python install {requested}` failed "
                f"(exit {install_result.returncode}); looking for an existing interpreter."
            )

        install_dir = os.environ.get("UV_PYTHON_INSTALL_DIR")
        if install_dir:
            on_disk = _managed_python_executable(Path(install_dir), requested)
            if on_disk:
                return on_disk

        result = _run(
            [self._uv, "python", "list", "--only-installed"],
            log_fn=lambda _msg: None,
        )
        if result.returncode != 0:
            return None

        pattern = re.compile(
            r"^cpython-" + re.escape(base_version) + r"(?:\.\d+)?(\+freethreaded)?-\S*\s+(.+)$",
        )
        for line in (result.stdout or "").splitlines():
            line = line.strip()
            m = pattern.match(line)
            if not m:
                continue
            line_is_freethreaded = m.group(1) is not None
            if line_is_freethreaded != is_freethreaded:
                continue
            # Everything after the (whitespace-free) distribution id is the
            # interpreter path, which on Windows routinely contains spaces
            # ("C:\\Program Files\\Python Install\\python.exe"), so it must
            # NOT be split on whitespace. uv appends " -> <target>" for
            # symlinked entries; keep the left side, since the target may be
            # relative to the link's directory ("python3 -> python3.13").
            candidate = m.group(2).strip()
            p = Path(candidate)
            try:
                if p.is_file():
                    return str(p)
                # A POSIX path may itself contain " -> ", so only strip the
                # symlink suffix once the complete candidate is not a file.
                if " -> " in candidate:
                    p = Path(candidate.rsplit(" -> ", 1)[0].strip())
                    if p.is_file():
                        return str(p)
            except OSError:
                continue
        return None

    def _warn_if_venv_variant_mismatch(self, venv_dir: Path, requested: str) -> None:
        """Log a warning (NOT an error) when the venv's ABI tag diverges
        from what the user asked for.

        Does not abort. Wheel pre-install gates (cupy fork, etc.) read
        ``_detect_venv_python_minor`` and select wheels for the venv's
        *actual* ABI, so the install still produces a coherent environment —
        just not the one the user clicked. Surfacing the divergence lets
        the user notice when uv silently substitutes (e.g. picking 3.14 but
        getting 3.14t because uv could not provide a 3.14 GIL build).
        """
        actual = self._detect_venv_python_minor(venv_dir)
        if actual is None or actual == requested:
            return
        self.log(
            f"  WARNING: virtualenv Python ABI is {actual}, not the requested "
            f"{requested}. uv substituted variants — most often because the "
            f"requested variant could not be installed. Wheel pre-installs "
            f"will be selected for {actual}. To force the requested variant, "
            f"exit now and run `uv python install {requested}`, then re-run "
            "the installer."
        )

    def _detect_venv_python_minor(self, venv_dir: Path) -> str | None:
        """Return the venv interpreter's "major.minor[t]" tag, or None on failure.

        Examples: "3.13", "3.14", "3.14t" (free-threaded). self.python_version
        is the user's *requested* version; uv can fall back to a different
        system Python (3.13/3.12) during venv creation when the requested one
        is blocked or unavailable. The actual interpreter governs which wheel
        tag pip will accept, so we gate the cp314 pre-install on it.

        Appending "t" for free-threaded builds matters because
        sys.version_info reports `(3, 14)` for both regular and free-threaded
        Python 3.14, but their wheel ABIs (cp314 vs cp314t) are distinct.
        """
        py = self._venv_python(venv_dir)
        if not py or not Path(py).exists():
            return None
        return self._interpreter_minor_tag(py)

    def _interpreter_minor_tag(self, python_exe: str) -> str | None:
        """Return any interpreter's "major.minor[t]" tag by asking it directly.

        Used both for venvs and for bare system interpreters, where the file
        name is not trustworthy — a `python3.14` on PATH can be a relabelled
        build, and the Windows install locations carry no free-threaded marker
        at all, so the name alone cannot tell cp314 from cp314t.
        """
        probe = (
            "import sys, sysconfig; "
            "t = 't' if sysconfig.get_config_var('Py_GIL_DISABLED') else ''; "
            "print(f'{sys.version_info.major}.{sys.version_info.minor}{t}')"
        )
        try:
            result = _run([python_exe, "-c", probe], log_fn=lambda _msg: None)
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        return (result.stdout or "").strip() or None

    def _preinstall_pylibczirw_py314(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Install pylibCZIrw from a fork release wheel for Python 3.14 / 3.14t.

        pylibCZIrw is a core dep (``bfs2.io.czi_reader``), but upstream
        Zeiss/pylibCZIrw ships no cp314 or cp314t wheels on PyPI yet, so the
        main resolve would fall back to a source build (requiring MSVC on
        Windows). Pre-installing satisfies the dep before that resolve runs.

        The fork release publishes both ABIs (cp314 and cp314t) for the same
        three platforms; selection is driven by the venv interpreter's
        ``Py_GIL_DISABLED`` probe via ``_detect_venv_python_minor``. SHA256
        pinned per asset, hard fail on hash mismatch. Remove this method once
        Zeiss publishes cp314/cp314t wheels.
        """
        # Gate on the venv's REAL interpreter, not the requested string. uv may
        # have fallen back to a different system Python during venv creation.
        venv_py_minor = self._detect_venv_python_minor(venv_dir)
        if venv_py_minor not in ("3.14", "3.14t"):
            return

        # ABI tag and matching SHA dict are picked by the venv's free-threaded
        # vs regular build. The wheel filename embeds python_tag=cp314 for both
        # (both compile against the 3.14 series); only the abi_tag differs.
        if venv_py_minor == "3.14":
            abi_tag = "cp314"
            sha_dict = PYLIBCZIRW_CP314_SHA256
            sha_dict_name = "PYLIBCZIRW_CP314_SHA256"
        else:
            abi_tag = "cp314t"
            sha_dict = PYLIBCZIRW_CP314T_SHA256
            sha_dict_name = "PYLIBCZIRW_CP314T_SHA256"

        # Gate on OS *and* CPU architecture. Hardcoding by OS alone would send
        # a Windows-ARM64 user the win_amd64 wheel and fail at import.
        if IS_WINDOWS and IS_X86_64:
            platform_tag = "win_amd64"
        elif IS_LINUX and IS_X86_64:
            platform_tag = "manylinux_2_39_x86_64"
        elif IS_MACOS and IS_ARM64:
            platform_tag = "macosx_11_0_arm64"
        else:
            self.log(
                f"  Skipping pylibCZIrw {abi_tag} pre-install: no wheel for "
                f"{platform.system()}-{platform.machine()}. Pip may attempt a "
                "source build."
            )
            return

        expected_sha = sha_dict.get(platform_tag)
        if not expected_sha:
            raise RuntimeError(
                f"No SHA256 pinned for pylibCZIrw {abi_tag} / '{platform_tag}'. "
                f"Update {sha_dict_name} in bfs2_installer.py."
            )

        wheel_filename = f"pylibczirw-{PYLIBCZIRW_CP314_VERSION}-cp314-{abi_tag}-{platform_tag}.whl"
        wheel_url = f"{PYLIBCZIRW_CP314_RELEASE}/{wheel_filename}"

        self.log(
            f"  Pre-installing pylibCZIrw {PYLIBCZIRW_CP314_VERSION} from fork "
            f"release ({abi_tag} wheel for {platform_tag})..."
        )

        # Download to a temp file, verify SHA256, install from local path.
        # Aborting on hash mismatch protects against a compromised/replaced
        # release asset on the fork.
        with tempfile.TemporaryDirectory(prefix=f"pylibczirw_{abi_tag}_") as tmpdir:
            local_path = Path(tmpdir) / wheel_filename
            self.log(f"  Downloading {wheel_url}")
            try:
                self._download_file(wheel_url, local_path)
            except (OSError, urllib.error.URLError) as e:
                raise RuntimeError(f"pylibCZIrw {abi_tag} wheel download failed: {e}\n  URL: {wheel_url}") from e

            hasher = hashlib.sha256()
            with local_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
            actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"pylibCZIrw {abi_tag} wheel SHA256 mismatch — refusing to install.\n"
                    f"  URL:      {wheel_url}\n"
                    f"  Expected: {expected_sha}\n"
                    f"  Actual:   {actual_sha}\n"
                    "If you trust a new fork release, update "
                    f"{sha_dict_name} in bfs2_installer.py."
                )
            self.log(f"  SHA256 verified ({actual_sha[:16]}...)")

            result = _run(
                [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), str(local_path)],
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"pylibCZIrw {abi_tag} pip install failed: {result.stderr}")
            self._mark_preinstalled("pylibCZIrw")

    def _preinstall_pyside6_py314(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Install a PySide6 cp314t wheel from the fork release.

        PySide6 ships only abi3 wheels (cp310-abi3); uv refuses abi3 on cp314t.
        Source-building it requires qmake + the full Qt SDK, which no user
        machine has. Same retag pattern as opencv: rewrite the wheel Tag to
        cp314-cp314t. CPython will re-enable the GIL when PySide6 imports —
        fine since napari uses Qt as a GUI layer, not a concurrency primitive.

        No cp314t PySide6 wheel has been published yet, so this logs and skips
        (non-fatal) rather than failing the install: 3.13/3.14 resolve PySide6
        normally from PyPI and are unaffected.

        Remove this method once PySide6 publishes a proper cp314t wheel.
        """
        venv_py_minor = self._detect_venv_python_minor(venv_dir)
        if venv_py_minor != "3.14t":
            return

        if not (IS_WINDOWS and IS_X86_64):
            # Same reasoning as the no-SHA branch below: on 3.14t there is no
            # installable PySide6 artifact for this platform either, so leaving
            # it in the resolve would send uv into a qmake/Qt-SDK source build
            # that always fails. Mark it unavailable so the headless install
            # still completes with the GUI absent.
            self._mark_unavailable("pyside6")
            self._mark_unavailable("napari")
            self.log(
                f"  Skipping PySide6 pre-install: no wheel for "
                f"{platform.system()}-{platform.machine()}. The napari GUI will "
                "be unavailable on this free-threaded interpreter; headless "
                "processing is unaffected."
            )
            return

        platform_tag = "win_amd64"

        expected_sha = PYSIDE6_CP314T_SHA256.get(platform_tag)
        if not expected_sha:
            # Non-fatal by design — see PYSIDE6_CP314T_SHA256. The GUI stays
            # unavailable on 3.14t until a wheel is published; headless
            # processing is unaffected.
            #
            # Skipping the pre-install is not enough on its own: pyside6 and
            # napari[pyside6] are core dependencies, so leaving them in the
            # resolve makes uv reject the abi3 wheel on cp314t and fall through
            # to a qmake/Qt-SDK source build that always fails, taking the whole
            # install with it. Mark both unavailable so the resolve skips them
            # and the headless install still completes. Plain napari is still
            # pulled transitively by the napari-* plugins, just with no Qt
            # binding, which is exactly the intended 3.14t state.
            self._mark_unavailable("pyside6")
            self._mark_unavailable("napari")
            self.log(
                f"  Skipping PySide6 pre-install: no cp314t wheel published for "
                f"'{platform_tag}'. The napari GUI will be unavailable on this "
                "free-threaded interpreter; headless processing is unaffected. "
                "To enable it, repackage the abi3 wheel from PyPI with the Tag "
                "rewritten to cp314-cp314t, publish it to "
                f"{PYSIDE6_CP314_RELEASE}, and add the SHA256 to "
                "PYSIDE6_CP314T_SHA256 in bfs2_installer.py."
            )
            return

        wheel_filename = f"pyside6-{PYSIDE6_CP314T_VERSION}-cp314-cp314t-{platform_tag}.whl"
        wheel_url = f"{PYSIDE6_CP314_RELEASE}/{wheel_filename}"

        self.log(
            f"  Pre-installing PySide6 {PYSIDE6_CP314T_VERSION} from fork release (cp314t wheel for {platform_tag})..."
        )

        with tempfile.TemporaryDirectory(prefix="pyside6_cp314t_") as tmpdir:
            local_path = Path(tmpdir) / wheel_filename
            self.log(f"  Downloading {wheel_url}")
            try:
                self._download_file(wheel_url, local_path)
            except (OSError, urllib.error.URLError) as e:
                raise RuntimeError(f"PySide6 cp314t wheel download failed: {e}\n  URL: {wheel_url}") from e

            hasher = hashlib.sha256()
            with local_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
            actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"PySide6 cp314t wheel SHA256 mismatch — refusing to install.\n"
                    f"  URL:      {wheel_url}\n"
                    f"  Expected: {expected_sha}\n"
                    f"  Actual:   {actual_sha}\n"
                    "If you trust a new fork release, update "
                    "PYSIDE6_CP314T_SHA256 in bfs2_installer.py."
                )
            self.log(f"  SHA256 verified ({actual_sha[:16]}...)")

            result = _run(
                [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), str(local_path)],
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"PySide6 cp314t pip install failed: {result.stderr}")
            self._mark_preinstalled("pyside6")

    def _preinstall_triton_py314(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Pre-install a SOURCE-BUILT cp314t triton-windows wheel on free-threaded Windows.

        triton-windows ships cp314 (GIL) win_amd64 wheels but NO cp314t on PyPI,
        and retagging the cp314 wheel does not work (its libtriton.pyd links
        against python314.dll, absent from a free-threaded interpreter). So we
        consume a genuine cp314t wheel built from source via cibuildwheel
        (build-freethreaded-wheels.yml: build-triton-windows). Linux cp314t triton
        ships on PyPI, so this is Windows-only.

        NON-FATAL: torch.compile/TRT are optional and degrade to eager via the
        segmentation guard, so a missing/unpinned wheel only warns. Must run
        before the main resolve so [compile]'s triton-windows pin is satisfied.
        """
        if not self.gpu:
            return  # triton is a GPU-only kernel backend (matches _install_triton_windows)
        if self._detect_venv_python_minor(venv_dir) != "3.14t":
            return  # 3.13/3.14 install triton-windows from PyPI (_install_triton_windows)
        if not (IS_WINDOWS and IS_X86_64):
            return  # Linux 3.14t gets triton from PyPI; only Windows lacks a cp314t wheel

        expected_sha = TRITON_CP314T_SHA256.get("win_amd64")
        if not expected_sha:
            self.log(
                "  No cp314t triton-windows wheel pinned; torch.compile/TensorRT will be "
                "unavailable on 3.14t Windows (segmentation falls back to eager). Run the "
                "build-triton-windows job in build-freethreaded-wheels.yml and pin its "
                "SHA256 in TRITON_CP314T_SHA256."
            )
            return

        wheel_filename = f"triton_windows-{TRITON_WINDOWS_VERSION}-cp314-cp314t-win_amd64.whl"
        wheel_url = f"{FREETHREADED_WHEELS_RELEASE}/{wheel_filename}"
        self.log(f"  Pre-installing triton-windows {TRITON_WINDOWS_VERSION} cp314t wheel (win_amd64)...")
        try:
            self._install_fork_wheel(
                venv_dir,
                bfs_dir,
                label="triton-windows",
                wheel_url=wheel_url,
                expected_sha=expected_sha,
            )
        except RuntimeError as e:
            self.log(f"  WARNING: triton-windows cp314t wheel pre-install failed (non-fatal): {e}")

    def _preinstall_pywin32_py314(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Install pywin32 cp314t wheel from the cupy fork release.

        napari (bfs2[label-free] runtime dep) requires pywin32 on Windows.
        pywin32 311 ships per-version wheels (cp38-cp314) but no cp314t —
        its C extension binds the Windows API and hasn't been ported to
        free-threading. We host a repackaged copy whose wheel Tag has
        been rewritten from cp314-cp314-win_amd64 to cp314-cp314t-
        win_amd64 (same trick as opencv). CPython will re-enable the
        GIL when pywin32 imports — fine for BFS2 since pywin32 is used
        by napari for Windows-specific file/process operations, not
        concurrency primitives. Linux installs don't need pywin32.

        Remove this method once pywin32 publishes a proper cp314t wheel.
        """
        venv_py_minor = self._detect_venv_python_minor(venv_dir)
        if venv_py_minor != "3.14t":
            return

        # pywin32 is Windows-only — skip on Linux/macOS entirely.
        if not (IS_WINDOWS and IS_X86_64):
            return

        abi_tag = "cp314t"
        platform_tag = "win_amd64"

        expected_sha = PYWIN32_CP314T_SHA256.get(platform_tag)
        if not expected_sha:
            raise RuntimeError(
                f"No SHA256 pinned for pywin32 {abi_tag} / '{platform_tag}'. "
                "Repackage the cp314 wheel from PyPI with the Tag rewritten "
                f"to cp314-cp314t, publish it to {PYWIN32_CP314_RELEASE}, and "
                "add the SHA256 to PYWIN32_CP314T_SHA256 in bfs2_installer.py."
            )

        wheel_filename = f"pywin32-{PYWIN32_CP314T_VERSION}-cp314-{abi_tag}-{platform_tag}.whl"
        wheel_url = f"{PYWIN32_CP314_RELEASE}/{wheel_filename}"

        self.log(
            f"  Pre-installing pywin32 {PYWIN32_CP314T_VERSION} from fork "
            f"release ({abi_tag} wheel for {platform_tag})..."
        )

        with tempfile.TemporaryDirectory(prefix=f"pywin32_{abi_tag}_") as tmpdir:
            local_path = Path(tmpdir) / wheel_filename
            self.log(f"  Downloading {wheel_url}")
            try:
                self._download_file(wheel_url, local_path)
            except (OSError, urllib.error.URLError) as e:
                raise RuntimeError(f"pywin32 {abi_tag} wheel download failed: {e}\n  URL: {wheel_url}") from e

            hasher = hashlib.sha256()
            with local_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
            actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"pywin32 {abi_tag} wheel SHA256 mismatch — refusing to install.\n"
                    f"  URL:      {wheel_url}\n"
                    f"  Expected: {expected_sha}\n"
                    f"  Actual:   {actual_sha}\n"
                    "If you trust a new fork release, update "
                    "PYWIN32_CP314T_SHA256 in bfs2_installer.py."
                )
            self.log(f"  SHA256 verified ({actual_sha[:16]}...)")

            result = _run(
                [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), str(local_path)],
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"pywin32 {abi_tag} pip install failed: {result.stderr}")
            self._mark_preinstalled("pywin32")

    def _preinstall_opencv_py314(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Install opencv-python-headless cp314t wheel from the cupy fork release.

        opencv-python-headless ships only abi3 wheels, 5.0.x included
        (cp37-abi3-win_amd64). uv rejects abi3 wheels on cp314t per PEP 703
        — the stable ABI isn't formally guaranteed to be thread-safe under
        free-threaded Python. We host a repackaged copy whose wheel Tag
        has been rewritten from cp37-abi3-win_amd64 to
        cp314-cp314t-win_amd64; this is the same trick we used to get cupy
        installed. At runtime CPython will detect that opencv hasn't
        declared free-threading safety and auto-re-enable the GIL during
        cv2 imports (RuntimeWarning, same as cupy emits). For BFS2's
        image-processing workloads this is fine — opencv calls are leaf
        compute ops, not concurrency bottlenecks.

        Remove this method once opencv-python ships a proper cp314t-
        compatible free-threaded wheel.
        """
        venv_py_minor = self._detect_venv_python_minor(venv_dir)
        if venv_py_minor != "3.14t":
            return

        abi_tag = "cp314t"

        if IS_WINDOWS and IS_X86_64:
            platform_tag = "win_amd64"
        elif IS_LINUX and IS_X86_64:
            platform_tag = OPENCV_CP314T_LINUX_PLATFORM_TAG
        else:
            self.log(
                f"  Skipping opencv-python-headless {abi_tag} pre-install: no wheel for "
                f"{platform.system()}-{platform.machine()}. Pip may attempt a "
                "source build."
            )
            return

        expected_sha = OPENCV_CP314T_SHA256.get(platform_tag)
        if not expected_sha:
            # Skip, don't abort. An empty pin means "no wheel published yet",
            # which is the same condition FREETHREADED_WHEELS treats as
            # skip-with-warning, and what install.sh already does here. Raising
            # instead took down the whole install: on Linux 3.14t this fired
            # before the free-threaded wheels ran, so `--python 3.14t` could
            # never complete on Linux at all.
            self.log(
                f"  Skipping opencv-python-headless {abi_tag} pre-install: no wheel "
                f"pinned for '{platform_tag}'. uv will fall back to a source build, "
                "which needs cmake and a C++ toolchain and can take a long time.\n"
                f"    To pin one: repackage the abi3 wheel from PyPI with the Tag "
                f"rewritten to cp314-{abi_tag}, publish it to {OPENCV_CP314_RELEASE}, "
                "and add the SHA256 to OPENCV_CP314T_SHA256 in bfs2_installer.py."
            )
            return

        # PEP 427: dist name 'opencv-python-headless' → 'opencv_python_headless'.
        wheel_filename = f"opencv_python_headless-{OPENCV_CP314T_VERSION}-cp314-{abi_tag}-{platform_tag}.whl"
        wheel_url = f"{OPENCV_CP314_RELEASE}/{wheel_filename}"

        self.log(
            f"  Pre-installing opencv-python-headless {OPENCV_CP314T_VERSION} ({abi_tag} wheel for {platform_tag})..."
        )
        # Bundled copy first, download second — _install_fork_wheel SHA-verifies
        # either way. The Windows wheel is staged into the .exe by
        # build-installer.yml, so a Windows 3.14t install needs no network and no
        # dependency on the fork repo staying public. The Linux wheel is not
        # staged (install.sh has no bundled path at all), so Linux still
        # downloads it — which works because the fork repo IS public, unlike the
        # wheel-release host every other prebuilt wheel uses.
        #
        # Fatal on failure, unlike the TensorRT callers that wrap this in a
        # try/except: opencv is a core dependency and uv cannot fall back to the
        # PyPI abi3 wheel on cp314t, so continuing would build a venv whose
        # `import cv2` fails at first use.
        self._install_fork_wheel(
            venv_dir,
            bfs_dir,
            label="opencv-python-headless",
            wheel_url=wheel_url,
            expected_sha=expected_sha,
        )

    def _preinstall_fastrlock_py314(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Install fastrlock cp314t wheel from the cupy fork release (Windows-only).

        fastrlock was a hard runtime dep of cupy 14.0.x — used by
        cupy.cuda.Stream for thread-safe stream/event management. PyPI
        has no cp314t wheel for fastrlock; uv source builds fail with
        __pyx_vectorcallfunc errors because fastrlock's setup.py can't
        detect Cython 3.x and falls back to a stale pre-generated .c.

        cupy 14.1.0 DROPPED the fastrlock requirement entirely, so:
          - Linux 3.14t installs cupy 14.1.0 from PyPI → no fastrlock
            needed at all → this pre-install is irrelevant.
          - Windows 3.14t installs cupy 14.0.1+py314.fork (the fork wheel,
            since no Windows cp314t wheel exists on PyPI at any version)
            → cupy 14.0.1's metadata still requires fastrlock → we
            pre-install the cp314t fastrlock wheel to satisfy it.

        Remove this method when Windows gets a cupy 14.1+ cp314t wheel on
        PyPI (whichever happens first: Windows wheel or fastrlock's own
        upstream cp314t support).
        """
        if not self.gpu:
            return

        venv_py_minor = self._detect_venv_python_minor(venv_dir)
        if venv_py_minor != "3.14t":
            return

        # Skip everything that isn't Windows x86_64 — see docstring.
        if not (IS_WINDOWS and IS_X86_64):
            return

        abi_tag = "cp314t"
        platform_tag = "win_amd64"

        expected_sha = FASTRLOCK_CP314T_SHA256.get(platform_tag)
        if not expected_sha:
            raise RuntimeError(
                f"No SHA256 pinned for fastrlock {abi_tag} / '{platform_tag}'. "
                f"Build the wheel, publish it to {FASTRLOCK_CP314_RELEASE}, "
                "and add the SHA256 to FASTRLOCK_CP314T_SHA256 in "
                "bfs2_installer.py."
            )

        wheel_filename = f"fastrlock-{FASTRLOCK_CP314T_VERSION}-cp314-{abi_tag}-{platform_tag}.whl"
        wheel_url = f"{FASTRLOCK_CP314_RELEASE}/{wheel_filename}"

        self.log(
            f"  Pre-installing fastrlock {FASTRLOCK_CP314T_VERSION} from fork "
            f"release ({abi_tag} wheel for {platform_tag})..."
        )

        with tempfile.TemporaryDirectory(prefix=f"fastrlock_{abi_tag}_") as tmpdir:
            local_path = Path(tmpdir) / wheel_filename
            self.log(f"  Downloading {wheel_url}")
            try:
                self._download_file(wheel_url, local_path)
            except (OSError, urllib.error.URLError) as e:
                raise RuntimeError(f"fastrlock {abi_tag} wheel download failed: {e}\n  URL: {wheel_url}") from e

            hasher = hashlib.sha256()
            with local_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
            actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"fastrlock {abi_tag} wheel SHA256 mismatch — refusing to install.\n"
                    f"  URL:      {wheel_url}\n"
                    f"  Expected: {expected_sha}\n"
                    f"  Actual:   {actual_sha}\n"
                    "If you trust a new fork release, update "
                    "FASTRLOCK_CP314T_SHA256 in bfs2_installer.py."
                )
            self.log(f"  SHA256 verified ({actual_sha[:16]}...)")

            result = _run(
                [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), str(local_path)],
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"fastrlock {abi_tag} pip install failed: {result.stderr}")
            self._mark_preinstalled("fastrlock")

    def _preinstall_cupy_py314(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Install cupy-cuda13x cp314t wheel from a fork release (Windows-only).

        cp314t wheel availability on PyPI is platform-asymmetric:
          - Linux x86_64: upstream cupy 14.1.0 ships a real cp314t manylinux
            wheel. uv resolves it directly; no pre-install needed.
          - Windows x86_64: no cp314t wheel exists at any version on PyPI.
            We pre-install the v14.0.1+py314.fork wheel (real cp314t-tagged
            binary built with Cython 3.1) to satisfy the [gpu] extra's
            ``cupy-cuda13x>=14.0.1,<15`` pin (PEP 440 ignores local-version
            segments in spec matching).

        So this method is Windows-only; non-Windows platforms fall through
        to uv's regular PyPI resolve. SHA256 pinned per asset, hard fail
        on hash mismatch. Remove this method once Windows gets a cupy
        14.1+ cp314t wheel on PyPI.
        """
        # cupy is in the [gpu] extra only — non-GPU installs don't pull it in.
        if not self.gpu:
            return

        # Only cp314t needs the fork wheel. cp314 (GIL) and 3.13 are on PyPI.
        venv_py_minor = self._detect_venv_python_minor(venv_dir)
        if venv_py_minor != "3.14t":
            return

        # Linux cp314t lands on PyPI as of cupy 14.1.0 — uv handles it. macOS
        # has no CUDA. Skip everything that isn't Windows x86_64.
        if not (IS_WINDOWS and IS_X86_64):
            return

        abi_tag = "cp314t"
        platform_tag = "win_amd64"

        expected_sha = CUPY_CP314T_SHA256.get(platform_tag)
        if not expected_sha:
            raise RuntimeError(
                f"No SHA256 pinned for cupy-cuda13x {abi_tag} / '{platform_tag}'. "
                f"Build the wheel, publish it to {CUPY_CP314_RELEASE}, and add "
                "the SHA256 to CUPY_CP314T_SHA256 in bfs2_installer.py. Until "
                "then, Python 3.14t installs cannot satisfy "
                "cupy-cuda13x>=14.0.1,<15 without a 30-60 min local CUDA Toolkit "
                "source build."
            )

        # PEP 427: dist name 'cupy-cuda13x' normalizes to 'cupy_cuda13x' (hyphen → underscore).
        wheel_filename = f"cupy_cuda13x-{CUPY_CP314T_VERSION}-cp314-{abi_tag}-{platform_tag}.whl"
        wheel_url = f"{CUPY_CP314_RELEASE}/{wheel_filename}"

        self.log(
            f"  Pre-installing cupy-cuda13x {CUPY_CP314T_VERSION} from fork "
            f"release ({abi_tag} wheel for {platform_tag})..."
        )

        with tempfile.TemporaryDirectory(prefix=f"cupy_{abi_tag}_") as tmpdir:
            local_path = Path(tmpdir) / wheel_filename
            self.log(f"  Downloading {wheel_url}")
            try:
                self._download_file(wheel_url, local_path)
            except (OSError, urllib.error.URLError) as e:
                raise RuntimeError(f"cupy-cuda13x {abi_tag} wheel download failed: {e}\n  URL: {wheel_url}") from e

            hasher = hashlib.sha256()
            with local_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
            actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"cupy-cuda13x {abi_tag} wheel SHA256 mismatch — refusing to install.\n"
                    f"  URL:      {wheel_url}\n"
                    f"  Expected: {expected_sha}\n"
                    f"  Actual:   {actual_sha}\n"
                    "If you trust a new fork release, update "
                    "CUPY_CP314T_SHA256 in bfs2_installer.py."
                )
            self.log(f"  SHA256 verified ({actual_sha[:16]}...)")

            result = _run(
                [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), str(local_path)],
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"cupy-cuda13x {abi_tag} pip install failed: {result.stderr}")
            self._mark_preinstalled("cupy-cuda13x")

    def _preinstall_mahotas(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Pre-install a prebuilt mahotas wheel on Windows for Python 3.13/3.14.

        mahotas is pulled in transitively by cp_measure (feature extraction).
        PyPI ships mahotas win_amd64 wheels only through cp312, so on Windows
        Python 3.13/3.14 uv falls back to a source build that needs the MSVC
        C++ Build Tools — failing on any workstation that lacks them with:
            error: Microsoft Visual C++ 14.0 or greater is required.
        We pre-install a wheel built once in CI (see
        .github/workflows/build-mahotas-wheels.yml) so no workstation needs a
        compiler. Linux/macOS get upstream wheels or ship a system compiler, so
        this is Windows-x86_64-only.

        Unlike the fork pre-installs, an unpinned SHA does NOT hard-fail: mahotas
        can still be source-built where Build Tools exist, so we log and fall
        through to uv's normal resolve. Pin the SHA in MAHOTAS_SHA256 to make
        the install compiler-free.

        Remove this method once PyPI ships cp313/cp314 win_amd64 mahotas wheels.
        """
        # Only Windows x86_64 lacks both a wheel and a default compiler.
        if not (IS_WINDOWS and IS_X86_64):
            return

        venv_py_minor = self._detect_venv_python_minor(venv_dir)
        abi_tag = {"3.13": "cp313", "3.14": "cp314", "3.14t": "cp314t"}.get(venv_py_minor or "")
        if abi_tag is None:
            return  # 3.12 and below have upstream wheels

        platform_tag = "win_amd64"
        expected_sha = MAHOTAS_SHA256.get(abi_tag, {}).get(platform_tag)
        if not expected_sha:
            self.log(
                f"  No prebuilt mahotas {abi_tag} wheel pinned for '{platform_tag}'; "
                "uv will source-build mahotas (needs Microsoft C++ Build Tools). "
                "Build + publish via .github/workflows/build-mahotas-wheels.yml and "
                "pin its SHA256 in MAHOTAS_SHA256 to make this compiler-free."
            )
            return

        self._preinstall_prebuilt_wheel(
            venv_dir,
            bfs_dir,
            label="mahotas",
            version=MAHOTAS_VERSION,
            abi_tag=abi_tag,
            platform_tag=platform_tag,
            release_url=MAHOTAS_WHEEL_RELEASE,
            expected_sha=expected_sha,
            sha_constant="MAHOTAS_SHA256",
        )

    def _preinstall_centrosome(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Pre-install a prebuilt centrosome wheel for Python 3.14 (GIL).

        centrosome is a hard requirement of cp_measure (feature extraction), and
        `features` is in BASE_INSTALL_EXTRAS, so it is installed on every
        install. centrosome 1.3.3's PyPI wheels stop at cp313 on every platform,
        so on 3.14 uv falls back to a source build that needs a C/C++ toolchain —
        failing on any Windows workstation without the MSVC Build Tools with:
            error: Microsoft Visual C++ 14.0 or greater is required.
        We pre-install a wheel built once in CI (see
        .github/workflows/build-centrosome-wheels.yml) so no workstation needs a
        compiler. Unlike mahotas this also covers Linux, because there is no
        cp314 manylinux centrosome wheel upstream either.

        cp314 (GIL) only: 3.13 resolves the upstream cp313 wheel, and 3.14t is
        owned by _preinstall_freethreaded — pre-installing here too would install
        the same wheel twice.

        Like mahotas, an unpinned SHA does NOT hard-fail: centrosome can still be
        source-built where a compiler exists, so we log and fall through to uv's
        normal resolve. Pin the SHA in CENTROSOME_SHA256 to make the install
        compiler-free.

        Remove this method once PyPI ships cp314 centrosome wheels.
        """
        if not IS_X86_64 or not (IS_WINDOWS or IS_LINUX):
            return  # macOS/arm get upstream wheels or ship a compiler

        # 3.13 AND 3.14 are both pinned here. 3.13 does have an upstream wheel, but
        # it declares pillow<12 like every other centrosome artifact, so resolving it
        # from PyPI drags the environment onto a Pillow with ~25 open advisories
        # (#659). 3.14t stays with _preinstall_freethreaded via FREETHREADED_WHEELS --
        # pre-installing here too would install the same wheel twice.
        minor = self._detect_venv_python_minor(venv_dir)
        if minor == "3.13":
            abi_tag = "cp313"
            linux_tag = CENTROSOME_CP313_LINUX_PLATFORM_TAG
        elif minor == "3.14":
            abi_tag = "cp314"
            linux_tag = CENTROSOME_LINUX_PLATFORM_TAG
        else:
            return

        platform_tag = "win_amd64" if IS_WINDOWS else linux_tag
        expected_sha = CENTROSOME_SHA256.get(abi_tag, {}).get(platform_tag)
        if not expected_sha:
            self.log(
                f"  No prebuilt centrosome {abi_tag} wheel pinned for '{platform_tag}'; "
                "uv will source-build centrosome (needs a C/C++ compiler). "
                "Build + publish via .github/workflows/build-centrosome-wheels.yml and "
                "pin its SHA256 in CENTROSOME_SHA256 to make this compiler-free."
            )
            return

        self._preinstall_prebuilt_wheel(
            venv_dir,
            bfs_dir,
            label="centrosome",
            version=CENTROSOME_VERSION,
            abi_tag=abi_tag,
            platform_tag=platform_tag,
            release_url=CENTROSOME_WHEEL_RELEASE,
            expected_sha=expected_sha,
            sha_constant="CENTROSOME_SHA256",
        )

    def _preinstall_prebuilt_wheel(
        self,
        venv_dir: Path,
        bfs_dir: Path,
        *,
        label: str,
        version: str,
        abi_tag: str,
        platform_tag: str,
        release_url: str,
        expected_sha: str,
        sha_constant: str,
    ) -> None:
        """Install one SHA-pinned prebuilt wheel we host, bundled copy first.

        Shared by _preinstall_mahotas and _preinstall_centrosome: both cover a
        compiled cp_measure dependency PyPI ships no wheel for at the target ABI,
        so uv would source-build it and fail where no compiler exists.

        Download failure is NON-FATAL (log and return, so uv can source-build
        where a toolchain exists). A SHA mismatch or a failed install DOES raise:
        those mean the artifact is wrong, not merely absent. ``sha_constant``
        names the pin table so the mismatch message stays actionable.

        Callers own the platform/ABI gate and the unpinned-SHA warning, because
        the remediation text differs per package (which workflow to dispatch).

        NOTE: this deliberately does not reuse _install_fork_wheel, which raises
        on a failed download — the fork wheels are mandatory, these two are not.
        """
        # PEP 427: dist name normalizes '-' to '_'. The filename carries the
        # interpreter tag then the ABI tag, e.g.
        # mahotas-1.4.18-cp313-cp313-win_amd64.whl,
        # centrosome-1.3.3-cp314-cp314-win_amd64.whl,
        # mahotas-1.4.18-cp314-cp314t-win_amd64.whl (free-threaded).
        dist = label.replace("-", "_")
        py_tag = "cp314" if abi_tag.endswith("t") else abi_tag
        wheel_filename = f"{dist}-{version}-{py_tag}-{abi_tag}-{platform_tag}.whl"

        self.log(f"  Pre-installing {label} {version} prebuilt wheel ({abi_tag} for {platform_tag})...")

        # Prefer a wheel bundled into the installer: it needs no compiler and no
        # network, so it works even when the wheel-release host is private or
        # unreachable (the failure mode that 404'd every cp313/cp314 install).
        bundled = self._find_bundled_prebuilt_wheel(wheel_filename)
        if bundled is not None:
            self.log(f"  Installing bundled {label} wheel {bundled.name}")
            # Verify the bundled bytes, exactly as the download path does. Being
            # inside the .exe is not provenance: the staging step fetches from a
            # release whose assets can be replaced in place (a rebuild of one
            # package in build-freethreaded-wheels.yml re-uploads all of them),
            # so an unverified bundle is how a wheel nobody reviewed ships to
            # every user under the expected filename.
            hasher = hashlib.sha256()
            with bundled.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
            actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"{label} {abi_tag} bundled wheel SHA256 mismatch — refusing to install.\n"
                    f"  Wheel:    {bundled}\n"
                    f"  Expected: {expected_sha}\n"
                    f"  Actual:   {actual_sha}\n"
                    f"The installer bundled a different build than {sha_constant} pins — "
                    "check the staging step in build-installer.yml."
                )
            result = _run(
                [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), str(bundled)],
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"{label} {abi_tag} bundled wheel install failed: {result.stderr}")
            # Same marking as the download path below: without it `mahotas>=1.4` /
            # `centrosome>=1.3` (features extra) stay in the main resolve and uv
            # can source-build them — the exact compiler dependency bundling the
            # wheel removes.
            self._mark_preinstalled(label)
            return

        wheel_url = f"{release_url}/{wheel_filename}"

        with tempfile.TemporaryDirectory(prefix=f"{dist}_{abi_tag}_") as tmpdir:
            local_path = Path(tmpdir) / wheel_filename
            self.log(f"  Downloading {wheel_url}")
            try:
                # 60s timeout bounds a stalled connection; socket.timeout is an
                # OSError subclass.
                self._download_file(wheel_url, local_path, timeout=60)
            except (OSError, urllib.error.URLError) as e:
                # Non-fatal: with no bundled wheel and an unreachable host, fall
                # through so uv can source-build where a compiler exists.
                # Hard-failing here is what aborted the whole install when the
                # (private) wheel-release host returned 404.
                self.log(
                    f"  WARNING: {label} {abi_tag} wheel download failed ({e}).\n"
                    f"  URL: {wheel_url}\n"
                    f"  Continuing — uv will source-build {label} if a C/C++ "
                    "compiler (on Windows, the Microsoft C++ Build Tools) is installed."
                )
                return

            hasher = hashlib.sha256()
            with local_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
            actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"{label} {abi_tag} wheel SHA256 mismatch — refusing to install.\n"
                    f"  URL:      {wheel_url}\n"
                    f"  Expected: {expected_sha}\n"
                    f"  Actual:   {actual_sha}\n"
                    f"If you trust a new build, update {sha_constant} in bfs2_installer.py."
                )
            self.log(f"  SHA256 verified ({actual_sha[:16]}...)")

            result = _run(
                [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), str(local_path)],
                cwd=bfs_dir,
                log_fn=self.log,
            )
            if result.returncode != 0:
                raise RuntimeError(f"{label} {abi_tag} pip install failed: {result.stderr}")
            self._mark_preinstalled(label)

    def _preinstall_freethreaded(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Pre-install prebuilt cp314t wheels for compiled deps PyPI lacks.

        On free-threaded CPython 3.14t, several compiled deps (zstandard,
        duckdb, numcodecs, centrosome) have no cp314t wheel and no abi3
        fallback on PyPI, so uv would source-build them — needing a C/C++
        compiler the typical workstation doesn't have. We pre-install wheels
        built once in CI (see .github/workflows/build-freethreaded-wheels.yml)
        from UNMODIFIED source. 3.14 (GIL) and 3.13 get upstream wheels, so this
        is cp314t-only.

        Like mahotas, an unpinned/empty SHA does NOT hard-fail: uv can still
        source-build where a compiler exists, so we log and fall through. Pin the
        SHA in FREETHREADED_WHEELS to make the install compiler-free. Drop a
        package once PyPI ships its cp314t wheel.
        """
        if self._detect_venv_python_minor(venv_dir) != "3.14t":
            return  # only the free-threaded ABI lacks these wheels

        if not IS_X86_64 or not (IS_WINDOWS or IS_LINUX):
            return  # macOS/arm get upstream wheels or ship a compiler

        for pkg, cfg in FREETHREADED_WHEELS.items():
            version = cfg["version"]
            sha_map = cfg["sha256"]
            # Each package has its own Linux platform tag (auditwheel emits a
            # per-package compound manylinux tag); Windows is always win_amd64.
            platform_tag = "win_amd64" if IS_WINDOWS else str(cfg["linux_tag"])
            expected_sha = sha_map.get(platform_tag) if isinstance(sha_map, dict) else None
            if not expected_sha:
                self.log(
                    f"  No prebuilt {pkg} cp314t wheel pinned for '{platform_tag}'; uv will "
                    f"source-build {pkg} (needs a C/C++ compiler). Build + publish via "
                    ".github/workflows/build-freethreaded-wheels.yml and pin its SHA256 in "
                    "FREETHREADED_WHEELS to make this compiler-free."
                )
                continue

            # PEP 427: dist name normalizes '-' to '_'. Python tag is cp314 for
            # the free-threaded ABI (cp314t), e.g. duckdb-1.5.3-cp314-cp314t-<plat>.whl
            dist = pkg.replace("-", "_")
            wheel_filename = f"{dist}-{version}-cp314-cp314t-{platform_tag}.whl"
            release_url = str(cfg.get("release") or FREETHREADED_WHEELS_RELEASE)
            wheel_url = f"{release_url}/{wheel_filename}"
            self.log(f"  Pre-installing {pkg} {version} prebuilt cp314t wheel ({platform_tag})...")
            try:
                self._install_fork_wheel(
                    venv_dir,
                    bfs_dir,
                    label=pkg,
                    wheel_url=wheel_url,
                    expected_sha=expected_sha,
                )
            except RuntimeError as e:
                # Non-fatal: uv can still source-build downstream where a
                # compiler exists. Warn and continue with the next package.
                self.log(f"  WARNING: {pkg} cp314t wheel pre-install failed (non-fatal): {e}")

    def _install_triton_windows(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Install triton-windows on Windows GPU envs (torch.compile / TRT backend).

        torch pins `triton` only on Linux and PyPI has no Windows triton, so
        without this a Windows GPU env can't run torch.compile / TensorRT inductor
        (kernel lowering fails with "object() takes no arguments"). The pin lives
        in pyproject [compile]; it is installed here post-resolve rather than via
        the locked `gpu` extra because triton-windows has no cp314t wheel, which
        would break the free-threaded resolve (see pyproject [compile]).

        - 3.13 / 3.14: resolve `triton-windows` from PyPI (cp313/cp314 wheels).
        - 3.14t: skipped — _preinstall_triton_py314 already installed the retagged
          cp314t wheel, which is the only cp314t artifact that exists.

        GPU-only and NON-FATAL: torch.compile degrades to eager, so a hiccup never
        aborts the install (mirrors _install_tensorrt_stack).
        """
        if not self.gpu or not IS_WINDOWS:
            return  # Linux gets triton via torch; nothing to do off-Windows

        if _dist_name("triton-windows") in self._preinstalled_dist_names:
            # The cp314t fork wheel (TRITON_WINDOWS_VERSION) is already in place.
            # pyproject [compile] pins a newer version that has no cp314t wheel on
            # PyPI, so resolving it here can only fail — it used to print a WARNING
            # on every 3.14t GPU install while the fork wheel sat there working.
            self.log("  triton-windows already pre-installed from the cp314t fork wheel; skipping resolve.")
            return

        # No hardcoded fallback: TRITON_WINDOWS_VERSION is the cp314t *fork wheel*
        # version and does not exist on PyPI, so using it here would pin a version
        # the resolve can never satisfy. pyproject [compile] is the only source.
        specs = self._resolve_extra_requirements(["compile"])
        if not specs:
            self.log("  No triton-windows pin in the [compile] extra; skipping (torch.compile falls back to eager).")
            return

        self.log("  Installing triton-windows (torch.compile / TensorRT kernel backend)...")
        result = _run(
            [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), *specs],
            cwd=bfs_dir,
            log_fn=self.log,
        )
        if result.returncode != 0:
            # Non-fatal: torch.compile/TRT fall back to eager at runtime.
            self.log(f"  WARNING: triton-windows install failed (non-fatal): {result.stderr}")

    def _install_cpdino_backbone(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Install Meta's dinov3 so Cellpose ``cpdino`` / ``cpdino-vitb`` load.

        cpdino's architecture comes from Meta's dinov3 repo (code only — the
        checkpoint downloads at runtime like cpsam). Without it Cellpose logs
        "Could not import CPDINO" and silently falls back to cpsam_v2, which BFS
        now hard-fails on rather than mislabelling a run (see
        ``bfs2.segmentation.orchestrator._assert_builtin_model_available``).

        Installed as a dedicated post-resolve step — like tensorrt/triton —
        because dinov3 is a VCS/archive source pip can't put in published-wheel
        metadata. The GitHub ARCHIVE URL (not ``git+``) is used so a target box
        without git on PATH still installs it (this happened on a real
        workstation). cpdino is one of four benchmark models BFS ships, so it is
        installed on every install (GPU and CPU), matching how the other model
        backends are always available.

        NON-FATAL: a dinov3 install hiccup (e.g. a transitive dep lacking a
        Python 3.14 wheel) must never abort the whole BFS install. A user who
        then selects cpdino gets a clear remediation error at model-load time.
        """
        self.log("  Installing dinov3 (Cellpose cpdino backbone)...")
        try:
            result = _run(
                [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), DINOV3_ARCHIVE_URL],
                cwd=bfs_dir,
                log_fn=self.log,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            # _run's 30-min watchdog (TimeoutExpired) or a Popen OSError must not
            # propagate out of a NON-FATAL step and abort the whole BFS install.
            self.log(f"  WARNING: dinov3 install failed (non-fatal): {exc}")
            return
        if result.returncode != 0:
            self.log(
                "  WARNING: dinov3 install failed (non-fatal) — the cpdino / "
                "cpdino-vitb models stay unavailable until it is installed with "
                f'`pip install "{DINOV3_ARCHIVE_URL}"`. Details: {result.stderr.strip()[:400]}'
            )

    def _install_tensorrt_stack(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Always-install the TensorRT optimization stack (onnx, tensorrt, torch-tensorrt).

        TensorRT gives ~1.5-2x faster Cellpose inference and powers the
        label-free TRT backend. It is installed as a dedicated post-resolve step
        — not via the locked core deps — because NVIDIA ships `tensorrt-cu13` /
        `tensorrt-cu13-libs` as sdist download-stubs that break `uv pip compile`.
        This mirrors how torch is handled: its own indices, run after the main
        resolve, with the CUDA torch already present (torch-tensorrt depends on
        the installed ``torch>=2.12,<2.13``).

        GPU installs only — TRT is a CUDA optimization with no CPU value.
        Failures are NON-FATAL: TRT degrades gracefully to plain torch at
        runtime, so a TRT install hiccup must never abort the BFS install.

        - py3.13 (and any version with upstream wheels): resolve from PyPI
          (bindings + torch-tensorrt) and pypi.nvidia.com (tensorrt libs).
        - py3.14 / 3.14t: `onnx` resolves from PyPI; `tensorrt-cu13-bindings`
          and `torch-tensorrt` come from fork wheels (skipped-with-warning until
          those wheels are published — see the *_CP314_* constants block).
        """
        if not self.gpu:
            return

        specs = self._resolve_extra_requirements(["tensorrt"]) or [
            "onnx>=1.17",
            "tensorrt>=10.16.1,<10.17",
            "torch-tensorrt>=2.12,<2.13",
        ]
        venv_py_minor = self._detect_venv_python_minor(venv_dir)

        if venv_py_minor in ("3.14", "3.14t"):
            # onnx HAS cp314/cp314t wheels on PyPI; bindings + torch-tensorrt do
            # not, so they route through fork wheels.
            onnx_specs = [s for s in specs if s.strip().lower().startswith("onnx")]
            if onnx_specs:
                self.log("  Installing onnx (TensorRT stack) from PyPI...")
                result = _run(
                    [self._uv, "pip", "install", "--python", self._venv_python(venv_dir)] + onnx_specs,
                    cwd=bfs_dir,
                    log_fn=self.log,
                )
                if result.returncode != 0:
                    self.log(f"  WARNING: onnx install failed (non-fatal): {result.stderr.strip()[:300]}")
            self._preinstall_tensorrt_py314(venv_dir, bfs_dir, venv_py_minor)
            self._preinstall_torchtensorrt_py314(venv_dir, bfs_dir, venv_py_minor)
            return

        # py3.13 path: upstream wheels exist for everything.
        torch_index = self._select_torch_index() if self.gpu else PYTORCH_CU132_INDEX
        self.log("  Installing TensorRT stack (onnx, tensorrt, torch-tensorrt)...")
        cmd = [
            self._uv,
            "pip",
            "install",
            "--python",
            self._venv_python(venv_dir),
            # NVIDIA index serves tensorrt-cu13[-bindings/-libs]; the torch index
            # keeps any torch resolution on the +cuXXX build. unsafe-best-match
            # lets uv pick the best wheel across all three indices.
            "--extra-index-url",
            NVIDIA_PYPI_INDEX,
            "--extra-index-url",
            torch_index,
            "--index-strategy",
            "unsafe-best-match",
        ] + specs
        result = _run(cmd, cwd=bfs_dir, log_fn=self.log)
        if result.returncode != 0:
            self.log(
                "  WARNING: TensorRT stack install failed — continuing without it. "
                "Segmentation and label-free will fall back to plain PyTorch "
                f"(slower, still correct). Details: {result.stderr.strip()[:500]}"
            )

    def _install_cupy_ctk_headers(self, venv_dir: Path, bfs_dir: Path) -> None:
        """Install CUDA Toolkit headers so CuPy's NVRTC JIT works (Windows GPU only).

        CuPy compiles kernels at runtime (cupyx.scipy.ndimage.label, RawKernels)
        and needs CUDA headers to do so. On Linux torch pulls `cuda-toolkit`
        transitively; torch's Windows wheel does not, so a clean Windows box with
        only the driver fails the first CuPy kernel launch with "Failed to find
        CUDA headers". Installing cupy's own `[ctk]` header set fixes it.

        No-op off Windows (Linux already has the headers via torch) and on CPU
        installs. Failure is NON-FATAL: without the headers CuPy still imports and
        BFS2 degrades to CPU for JIT-backed ops rather than aborting the install.
        """
        if not (self.gpu and IS_WINDOWS):
            return
        self.log("  Installing CUDA Toolkit headers for CuPy JIT...")
        try:
            result = _run(
                [
                    self._uv,
                    "pip",
                    "install",
                    "--python",
                    self._venv_python(venv_dir),
                    CUPY_CTK_HEADER_SPEC,
                ],
                cwd=bfs_dir,
                log_fn=self.log,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            # _run raises on a missing uv binary (OSError) or the 30-min
            # watchdog (subprocess.TimeoutExpired); keep this step non-fatal.
            self.log(f"  WARNING: CUDA header install failed (non-fatal): {exc}")
            return
        if result.returncode != 0:
            self.log(
                "  WARNING: CUDA header install failed — CuPy JIT kernels "
                "(GPU ROI/label ops) may fall back to CPU. Install a CUDA "
                "Toolkit or set CUDA_PATH to enable them. "
                f"Details: {result.stderr.strip()[:500]}"
            )

    def _install_fork_wheel(
        self,
        venv_dir: Path,
        bfs_dir: Path,
        *,
        label: str,
        wheel_url: str,
        expected_sha: str,
        pip_extra_args: list[str] | None = None,
    ) -> None:
        """Install a single SHA-pinned prebuilt wheel, bundled copy first.

        Shared by the TensorRT py3.14 pre-install steps. ``pip_extra_args`` is
        appended to the install command (e.g. ``--extra-index-url`` so a wheel's
        runtime Requires-Dist resolves). Raises RuntimeError on download failure
        or SHA mismatch; callers decide whether that is fatal (it is not, for the
        optional TRT stack — they wrap accordingly).

        A wheel bundled into the installer wins over the download: it needs no
        network and no credentials, so it works on end-user machines, where every
        wheel-release host we use is private and 404s (the failure that left the
        whole TensorRT stack uninstalled on every 3.14 install). Unlike
        _preinstall_prebuilt_wheel, the bundled copy is SHA-verified too — a
        bundled artifact that is not the reviewed one is exactly the drift these
        pins exist to catch, and the callers' non-fatal wrapper turns it into
        "no TensorRT" rather than a bad binary.
        """
        wheel_filename = wheel_url.rsplit("/", 1)[-1]

        bundled = self._find_bundled_prebuilt_wheel(wheel_filename)
        if bundled is not None:
            self.log(f"  Installing bundled {label} wheel {bundled.name}")
            hasher = hashlib.sha256()
            with bundled.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
            actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"{label} bundled wheel SHA256 mismatch — refusing to install.\n"
                    f"  Wheel:    {bundled}\n"
                    f"  Expected: {expected_sha}\n"
                    f"  Actual:   {actual_sha}\n"
                    "The installer bundled a different build than the one pinned in "
                    "bfs2_installer.py — check the staging step in build-installer.yml."
                )
            cmd = [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), str(bundled)]
            cmd += pip_extra_args or []
            result = _run(cmd, cwd=bfs_dir, log_fn=self.log)
            if result.returncode != 0:
                raise RuntimeError(f"{label} bundled wheel install failed: {result.stderr}")
            self._mark_preinstalled(label)
            return

        with tempfile.TemporaryDirectory(prefix="trt_fork_") as tmpdir:
            local_path = Path(tmpdir) / wheel_filename
            self.log(f"  Downloading {wheel_url}")
            try:
                self._download_file(wheel_url, local_path, timeout=60)
            except (OSError, urllib.error.URLError) as e:
                raise RuntimeError(f"{label} wheel download failed: {e}\n  URL: {wheel_url}") from e

            hasher = hashlib.sha256()
            with local_path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
            actual_sha = hasher.hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"{label} wheel SHA256 mismatch — refusing to install.\n"
                    f"  URL:      {wheel_url}\n"
                    f"  Expected: {expected_sha}\n"
                    f"  Actual:   {actual_sha}"
                )
            self.log(f"  SHA256 verified ({actual_sha[:16]}...)")

            cmd = [self._uv, "pip", "install", "--python", self._venv_python(venv_dir), str(local_path)]
            cmd += pip_extra_args or []
            result = _run(cmd, cwd=bfs_dir, log_fn=self.log)
            if result.returncode != 0:
                raise RuntimeError(f"{label} pip install failed: {result.stderr}")
            self._mark_preinstalled(label)

    def _preinstall_tensorrt_py314(self, venv_dir: Path, bfs_dir: Path, venv_py_minor: str) -> None:
        """Install the cp314/cp314t `tensorrt` binding wheel from a prebuilt release.

        Upstream NVIDIA tops out at cp313. For cp314 (GIL) we use the SHA-pinned
        community wheel from NevermindNilas/tensorrt-py3.14 (TensorRT 10.16.1.11,
        CUDA 13, bindings-only). For cp314t (free-threaded) no prebuilt wheel
        exists — build via .github/workflows/build-tensorrt-wheels.yml and fill
        TENSORRT_CP314T_SHA256.

        The wheel declares Requires-Dist: tensorrt-cu13-libs==10.16.1.11, so the
        install adds the NVIDIA index to resolve the runtime libs. SKIPS-with-
        warning when no SHA is pinned. "Non-fatal" describes the INSTALL, not the
        consequence: a missing wheel does not abort the base install, but it does
        cost this GPU environment the TRT acceleration it was installed for, so
        the warning has to say so rather than read as an optional extra.
        """
        # The prebuilt wheels use bare linux_x86_64 / win_amd64 platform tags.
        if IS_WINDOWS and IS_X86_64:
            platform_tag = "win_amd64"
        elif IS_LINUX and IS_X86_64:
            platform_tag = "linux_x86_64"
        else:
            self.log("  Skipping tensorrt cp314 wheel (no CUDA/wheel for this platform).")
            return

        is_freethreaded = venv_py_minor == "3.14t"
        abi_tag = "cp314t" if is_freethreaded else "cp314"
        release = TENSORRT_CP314T_RELEASE if is_freethreaded else TENSORRT_CP314_RELEASE
        sha_map = TENSORRT_CP314T_SHA256 if is_freethreaded else TENSORRT_CP314_SHA256
        expected_sha = sha_map.get(platform_tag)
        if not expected_sha:
            self.log(
                f"  NOTE: no prebuilt tensorrt wheel for {abi_tag}/{platform_tag}. "
                f"TensorRT acceleration is unavailable on Python {venv_py_minor} until one is "
                "built (.github/workflows/build-tensorrt-wheels.yml) and its SHA256 added to bfs2_installer.py. "
                "Segmentation falls back to plain PyTorch."
            )
            return

        # Wheel filename: tensorrt-<ver>-cp314-<abi>-<platform>.whl
        wheel_filename = f"tensorrt-{TENSORRT_CP314_VERSION}-cp314-{abi_tag}-{platform_tag}.whl"
        wheel_url = f"{release}/{wheel_filename}"
        self.log(f"  Pre-installing tensorrt {TENSORRT_CP314_VERSION} ({abi_tag}/{platform_tag})...")
        try:
            self._install_fork_wheel(
                venv_dir,
                bfs_dir,
                label="tensorrt",
                wheel_url=wheel_url,
                expected_sha=expected_sha,
                # tensorrt-cu13-libs (the runtime .so/.dll) lives on the NVIDIA index.
                pip_extra_args=["--extra-index-url", NVIDIA_PYPI_INDEX],
            )
        except RuntimeError as e:
            self.log(
                "  WARNING: tensorrt wheel install FAILED. The install continues, but this\n"
                "    GPU environment will run Cellpose inference on plain PyTorch (~1.5-2x\n"
                "    slower) and the label-free TRT backend will fall back at runtime.\n"
                f"    Cause: {e}"
            )

    def _preinstall_torchtensorrt_py314(self, venv_dir: Path, bfs_dir: Path, venv_py_minor: str) -> None:
        """Install torch-tensorrt cp314/cp314t from the BFS-hosted wheel release.

        Upstream tops out at cp313 (3.14 disabled in its matrix), so BFS builds
        the wheels in .github/workflows/build-torch-tensorrt-wheels.yml and
        publishes them to a release. SKIPS-with-warning when no SHA is pinned:
        the label-free TRT backend degrades gracefully to plain torch, so a
        missing wheel must never abort the base install.

        Installed with --no-deps: torch and `tensorrt` are already present (from
        the prior install steps), and torch-tensorrt's declared `tensorrt-cu13`
        deps would otherwise drag in the cp314-less `tensorrt-cu13-bindings`.
        """
        # Windows is win_amd64; the Linux wheel carries the COMPOUND
        # manylinux_2_38+2_39 platform tag that auditwheel emits on ubuntu24.04
        # (glibc 2.39, matching the BFS Docker base) — the published asset
        # filename contains it verbatim, so we match it exactly.
        if IS_WINDOWS and IS_X86_64:
            platform_tag = "win_amd64"
        elif IS_LINUX and IS_X86_64:
            platform_tag = TORCH_TENSORRT_LINUX_PLATFORM_TAG
        else:
            self.log("  Skipping torch-tensorrt wheel (no CUDA/wheel for this platform).")
            return

        abi_tag = "cp314t" if venv_py_minor == "3.14t" else "cp314"
        expected_sha = TORCH_TENSORRT_SHA256.get(abi_tag, {}).get(platform_tag)
        if not expected_sha:
            self.log(
                f"  NOTE: no torch-tensorrt wheel for {abi_tag}/{platform_tag}. The label-free "
                f"TensorRT backend is unavailable on Python {venv_py_minor} until one is built "
                "(.github/workflows/build-torch-tensorrt-wheels.yml) and its SHA256 added to "
                "TORCH_TENSORRT_SHA256 in bfs2_installer.py."
            )
            return

        # Python tag is always cp314 (the interpreter); only the ABI tag differs
        # (cp314 vs cp314t). Filename: torch_tensorrt-VER-cp314-<abi>-<platform>.whl
        wheel_filename = f"torch_tensorrt-{TORCH_TENSORRT_VERSION}-cp314-{abi_tag}-{platform_tag}.whl"
        wheel_url = f"{TORCH_TENSORRT_WHEEL_RELEASE}/{wheel_filename}"
        self.log(f"  Pre-installing torch-tensorrt {TORCH_TENSORRT_VERSION} ({abi_tag}/{platform_tag})...")
        try:
            self._install_fork_wheel(
                venv_dir,
                bfs_dir,
                label="torch-tensorrt",
                wheel_url=wheel_url,
                expected_sha=expected_sha,
                pip_extra_args=["--no-deps", "--extra-index-url", NVIDIA_PYPI_INDEX],
            )
        except RuntimeError as e:
            self.log(
                "  WARNING: torch-tensorrt wheel install FAILED. The install continues, but\n"
                "    the label-free TRT compile path is unavailable and will fall back to\n"
                f"    eager PyTorch at runtime.\n    Cause: {e}"
            )

    def _uv_overrides_text(self) -> str:
        """Return the uv ``--overrides`` body for the dependency resolve.

        pyproject's ``[tool.uv] override-dependencies`` is what keeps the GPL-3.0
        Qt binding out of every other artifact (the locked requirements files,
        the conda envs, and the editable installs done by install.sh/install.ps1,
        all of which resolve with pyproject.toml in the working directory).

        This installer cannot rely on it. It installs BFS2 from a bundled wheel
        with ``--no-deps`` and then resolves an explicit requirement list in the
        install directory, which has no pyproject.toml, so uv never reads that
        table. Without the override written out here, nellie's ``napari[all]``
        requirement expands to the GPL binding and pulls it into a BSD-3-Clause
        install alongside the LGPL one we actually use.

        Returns an empty string when there is nothing to override, so the caller
        can omit ``--overrides`` entirely.
        """
        if _dist_name("napari") in self._unavailable_dist_names:
            # cp314t: no Qt binding of any licence has an installable wheel, so
            # napari has to leave the resolve entirely -- including nellie's
            # transitive requirement on it, which _drop_preinstalled_requirements
            # cannot reach because it only filters our own explicit list. An
            # always-false marker makes uv treat the requirement as inapplicable
            # and omit it. Mirrors install.sh's qt_override_args and install.ps1's
            # $qtOverrideArgs.
            #
            # Only the Qt entries are replaced: the non-Qt overrides (e.g. the
            # pillow security floor) still have to apply here, or cp314t would
            # be the one platform that resolves back to the vulnerable pin.
            #
            # kaleido 1.x requires orjson, which has no cp314t wheel on PyPI and
            # fails to source-build (no Rust compiler on user machines). kaleido
            # 0.2.1 ships a py2.py3-none wheel (static binary, no Python ABI),
            # installs on any interpreter including 3.14t, and has zero Python
            # deps. Pin >=0.2,<1 (preserving the declared lower bound) to avoid
            # the orjson dep entirely. plotly>=6.1 dropped kaleido 0.x support so
            # pin plotly<6 too, keeping write_image functional with kaleido 0.2.1.
            # Remove both pins once orjson ships a cp314t wheel and kaleido 1.x
            # resolves on free-threaded Python without a source build.
            qt = {"napari", "pyside6"}
            kept = [req for req in BFS2_OVERRIDE_DEPS if _dist_name(req) not in qt]
            return (
                "# Generated by bfs2_installer.py: no Qt wheel exists on this interpreter.\n"
                "# An always-false marker removes the requirement from uv's resolve.\n"
                "# kaleido>=0.2,<1 + plotly<6: kaleido 1.x needs orjson (no cp314t wheel);\n"
                "# plotly>=6.1 dropped kaleido 0.x, so pin both to a compatible pair.\n"
                'pyside6 ; python_version < "0"\n'
                'napari ; python_version < "0"\n'
                "kaleido>=0.2,<1\n"
                "plotly<6\n" + "".join(f"{req}\n" for req in kept)
            )
        if not BFS2_OVERRIDE_DEPS:
            return ""
        body = "\n".join(BFS2_OVERRIDE_DEPS)
        return f"# Generated by bfs2_installer.py from [tool.uv] override-dependencies.\n{body}\n"

    def _resolve_dependency_requirements(self, extras: list[str]) -> list[str]:
        """Expand bundled base and extra dependencies into concrete requirement strings."""
        requirements: list[str] = []
        seen: set[str] = set()
        for requirement in BFS2_BASE_DEPS:
            if requirement not in seen:
                requirements.append(requirement)
                seen.add(requirement)

        for extra in extras:
            for requirement in BFS2_OPTIONAL_DEPS.get(extra, []):
                if requirement not in seen:
                    requirements.append(requirement)
                    seen.add(requirement)
        return requirements

    def _resolve_extra_requirements(self, extras: list[str]) -> list[str]:
        """Backward-compatible wrapper for older call sites."""
        requirements: list[str] = []
        seen: set[str] = set()
        for extra in extras:
            for requirement in BFS2_OPTIONAL_DEPS.get(extra, []):
                if requirement not in seen:
                    requirements.append(requirement)
                    seen.add(requirement)
        return requirements

    def _split_pytorch_requirements(self, requirements: list[str]) -> tuple[list[str], list[str]]:
        """Separate PyTorch packages so only they use the CUDA wheel index."""
        base_requirements: list[str] = []
        pytorch_requirements: list[str] = []
        for requirement in requirements:
            normalized = requirement.strip().lower()
            if normalized.startswith(PYTORCH_PACKAGES):
                pytorch_requirements.append(requirement)
            else:
                base_requirements.append(requirement)
        return base_requirements, pytorch_requirements

    def _drop_preinstalled_requirements(self, requirements: list[str]) -> list[str]:
        """Remove requirements already satisfied by a pre-installed fork wheel.

        The main resolve must not re-resolve packages the installer pre-installed
        from fork wheels: their only cp314t artifact is the local wheel, so uv
        would either downgrade to a PyPI version with a buildable sdist (a Qt
        binding → qmake source build → fail) or attempt a source build. Dropping
        them here leaves the pre-installed wheel in place.

        Also drops dists marked unavailable (``_mark_unavailable``) — packages
        with no installable artifact on this interpreter at all. Leaving those in
        would send uv down the same doomed source-build path, failing the whole
        install for one optional component.
        """
        if not self._preinstalled_dist_names and not self._unavailable_dist_names:
            return requirements
        kept: list[str] = []
        dropped: list[str] = []
        unavailable: list[str] = []
        for requirement in requirements:
            dist = _dist_name(requirement)
            if dist in self._preinstalled_dist_names:
                dropped.append(requirement)
            elif dist in self._unavailable_dist_names:
                unavailable.append(requirement)
            else:
                kept.append(requirement)
        if dropped:
            self.log(f"  Excluding pre-installed fork wheels from resolve: {', '.join(dropped)}")
        if unavailable:
            self.log(f"  Excluding unavailable-on-this-interpreter deps from resolve: {', '.join(unavailable)}")
        return kept

    def _torch_specs_for_index(self, index_url: str) -> list[str]:
        """Return the torch/torchvision pip specs that match the chosen index.

        Both the cu132 default and the cu130 fallback pin torch==2.12.1 (each
        index ships matching cp313/cp314 wheels), so this returns the same specs
        today. The per-index lookup remains so the pins can diverge again if
        upstream wheel availability forces it.
        """
        torch_spec, torchvision_spec = PYTORCH_PINS_BY_INDEX.get(index_url, PYTORCH_PINS_BY_INDEX[PYTORCH_CU132_INDEX])
        return [torch_spec, torchvision_spec]

    def _remove_pytorch_packages(self, venv_dir: Path, cwd: Path):
        """Remove torch packages that may have been pulled in transitively as CPU wheels."""
        result = _run(
            [self._uv, "pip", "uninstall", "--python", self._venv_python(venv_dir), "torch", "torchvision"],
            cwd=cwd,
            log_fn=self.log,
        )
        if result.returncode != 0:
            self.log("  Continuing after PyTorch uninstall check.")

    def _ensure_pip(self, venv_dir: Path):
        """Seed pip into the venv so local wheel installs do not depend on uv parsing."""
        python = self._venv_python(venv_dir)
        result = _run(
            [self._uv, "pip", "install", "--python", python, "pip"],
            log_fn=self.log,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Failed to install pip into virtualenv: {result.stderr}")

    def _validate_venv_python(self, venv_dir: Path) -> None:
        """Verify the venv interpreter can import critical stdlib C extensions.

        uv-managed python-build-standalone builds — especially the brand-new
        free-threaded 3.14t variant on Windows — occasionally ship with broken
        or DLL-incomplete `.pyd` files. The failure surfaces as
        `ImportError: DLL load failed while importing _socket` (or `_ssl`,
        `_ctypes`) the first time anything subprocesses the venv's Python.
        Without this check, that failure appears mid-install as a confusing
        pip traceback after several fork wheels have already been installed.
        Probing here makes the install fail at venv creation with a clear
        message naming the broken interpreter and the remediation steps.

        Either source of Python (uv-managed or the system-Python fallback at
        `_find_system_python`) can be broken, so the remediation lists both
        cases.
        """
        python = self._venv_python(venv_dir)
        probe = "import socket, ssl, ctypes"
        result = _run([python, "-c", probe], log_fn=lambda _msg: None)
        if result.returncode == 0:
            return

        captured = (result.stdout or "").strip() or "(no output)"
        raise RuntimeError(
            "Virtualenv Python is broken — cannot import core stdlib modules "
            "(socket / ssl / ctypes).\n"
            f"Interpreter: {python}\n"
            f"Requested version: {self.python_version}\n"
            f"Probe output:\n{captured}\n\n"
            "The selected interpreter (uv-managed or system Python) is "
            "broken, not a BFS2 issue. Fixes, in order of preference:\n"
            "  1. If using uv-managed Python, refresh it: "
            f"`uv python uninstall {self.python_version}` "
            f"&& `uv cache clean` && `uv python install {self.python_version}`, "
            "then re-run the installer.\n"
            f"  2. Re-run the installer with `--python {DEFAULT_PYTHON}` "
            "(the default, stable interpreter).\n"
            "  3. If using a system Python from python.org, reinstall it "
            "(or install a fresh copy from https://www.python.org/downloads/) "
            "— the installer's system-Python fallback will pick it up "
            "automatically."
        )

    def _pip_install_cmd(self, venv_dir: Path, *packages: str) -> list[str]:
        """Return a pip install command for the venv's Python."""
        return [self._venv_python(venv_dir), "-m", "pip", "install", *packages]

    def _step_create_cp3_env(self):
        bfs_dir = self.install_dir / "BFS"
        cp3_dir = bfs_dir / ".venv-cp3"

        if cp3_dir.exists():
            self.log("  Removing existing .venv-cp3...")
            shutil.rmtree(cp3_dir)

        cp3_python_version = CP3_PYTHON
        if self.python_version != cp3_python_version:
            self.log(f"  CP3 requires Python {cp3_python_version}; using that version for the CP3 environment.")
        self.log(f"  Creating CP3 venv with Python {cp3_python_version}...")
        cp3_python_arg = self._resolve_uv_python_path(cp3_python_version) or cp3_python_version
        result = _run(
            [self._uv, "venv", "--python", cp3_python_arg, str(cp3_dir)],
            log_fn=self.log,
        )

        if result.returncode != 0:
            if _is_python_discovery_failure(result.stdout or ""):
                self.log("  uv could not provide a Python interpreter. Trying system Python for CP3...")
                # CP3_PYTHON, not self.python_version: this env exists precisely
                # because cellpose 3 caps numpy<2.1, which has no cp313+ wheel.
                system_py = self._find_system_python(cp3_python_version, (3, 12))
                if system_py:
                    # CP3 needs EXACTLY 3.12 — (3, 12) is only a floor, and the
                    # candidate list falls through to python3.13/python3/python,
                    # so on a box without 3.12 the search happily returns 3.13+.
                    # The main env tolerates a different version for the default;
                    # CP3 never can, because cellpose 3's numpy<2.1 cap has no
                    # cp313 wheel and the failure would surface much later as an
                    # opaque resolve error.
                    found = self._interpreter_minor_tag(system_py)
                    if found != cp3_python_version:
                        self.log(
                            f"  Ignoring system Python {system_py}: it reports "
                            f"{found or 'an unknown version'}, and CP3 requires exactly "
                            f"Python {cp3_python_version}."
                        )
                        system_py = None
                if system_py:
                    self.log(f"  Found system Python: {system_py}")
                    if cp3_dir.exists():
                        shutil.rmtree(cp3_dir)
                    result = _run(
                        [self._uv, "venv", "--python", system_py, str(cp3_dir)],
                        log_fn=self.log,
                    )
                    if result.returncode != 0:
                        raise RuntimeError(f"Failed to create CP3 venv with system Python: {result.stderr}")
                else:
                    raise RuntimeError(
                        self._python_unavailable_message(cp3_python_version, result.stdout or "", is_main_env=False)
                    )
            else:
                raise RuntimeError(f"Failed to create CP3 venv: {result.stderr}")

        self._validate_venv_python(cp3_dir)
        self._warn_if_venv_variant_mismatch(cp3_dir, cp3_python_version)

        # Install CP3 packages. The env is on Python 3.12 (see CP3_PYTHON) so
        # cellpose 3's numpy<2.1 cap resolves to a prebuilt cp312 wheel. The
        # --only-binary guard keeps the compiled libs wheel-only so any future
        # drift can't silently fall back to a from-source numpy build.
        self.log("  Installing Cellpose 3 in CP3 environment...")
        result = _run(
            [self._uv, "pip", "install", "--python", self._venv_python(cp3_dir)] + CP3_ONLY_BINARY_ARGS + CP3_PACKAGES,
            cwd=bfs_dir,
            log_fn=self.log,
        )
        if result.returncode != 0:
            self.log(f"  WARNING: CP3 base install failed: {result.stderr}")

        # Install PyTorch in CP3. When GPU is selected, the index URL is chosen
        # based on the detected NVIDIA driver — and the torch version follows
        # from the index (cu130 caps at torch 2.11.0 for cp313).
        torch_cmd = [
            self._uv,
            "pip",
            "install",
            "--python",
            self._venv_python(cp3_dir),
            "--reinstall",
        ]
        if self.gpu:
            self.log("  Removing any preinstalled CPU PyTorch packages from CP3...")
            self._remove_pytorch_packages(cp3_dir, bfs_dir)
            self.log("  Installing PyTorch with CUDA for CP3...")
            torch_index = self._select_torch_index()
            torch_cmd.extend(self._torch_specs_for_index(torch_index))
            torch_cmd.extend(["--index-url", torch_index])
        else:
            self.log("  Installing PyTorch CPU-only for CP3...")
            torch_cmd.extend(self._torch_specs_for_index(PYTORCH_CU132_INDEX))

        result = _run(torch_cmd, cwd=bfs_dir, log_fn=self.log)
        if result.returncode != 0:
            self.log(f"  WARNING: PyTorch install in CP3 failed: {result.stderr}")

        # The base/torch installs above only WARN on failure so the rest of the
        # install can finish, but a CP3 env missing core packages denoises
        # nothing — the failure otherwise stays hidden until a denoise run
        # subprocesses this env and crashes with ModuleNotFoundError (e.g.
        # `tifffile`). `uv pip install` resolves its batch atomically, so a
        # single unresolvable package leaves the whole batch — tifffile
        # included — uninstalled. Probe the critical imports here so a broken
        # CP3 env fails the install loudly instead of at denoise time.
        self._verify_cp3_env(cp3_dir)

        # Check the torch *build* after import verification, unconditionally for
        # GPU installs — not just when the torch install command succeeded. A
        # failed/no-op GPU torch install only WARNs above, and _verify_cp3_env
        # passes on any importable torch (CPU included), so the CUDA-vs-CPU
        # check must run regardless to surface a silent GPU->CPU degrade.
        if self.gpu:
            self._verify_cp3_torch_is_cuda(cp3_dir, torch_index)
            self._install_cp3_tensorrt_stack(cp3_dir, bfs_dir)

        # Update config with CP3 paths
        self._update_cp3_config(bfs_dir, cp3_dir)

    def _install_cp3_tensorrt_stack(self, cp3_dir: Path, bfs_dir: Path) -> None:
        """Install onnx + tensorrt into the CP3 env so denoise_use_tensorrt works.

        The denoise TRT path runs INSIDE this env: denoise_cp3_runner.py is
        spawned by the CP3 interpreter and calls the shared
        ``compile_model_trt``, which needs `tensorrt` importable *there* and
        `onnx` for the export. Without them the runner logs "TensorRT
        unavailable" and silently denoises on plain PyTorch — measured 2.1x
        slower (docs/performance-benchmark.md).

        `torch-tensorrt` is deliberately NOT installed: the denoise path uses
        the explicit ONNX->engine route, not the torch-TRT compiler, and it
        would drag a second torch resolution into this env.

        CP3 is Python 3.12 (CP3_PYTHON), so upstream wheels exist for both —
        no fork wheels, unlike the main env on py3.14/3.14t. Failures are
        non-fatal: TRT degrades to plain torch at runtime.
        """
        specs = [
            s
            for s in (self._resolve_extra_requirements(["tensorrt"]) or [])
            if not s.strip().lower().startswith("torch-tensorrt")
        ] or [
            "onnx>=1.17",
            "tensorrt>=10.16.1,<11.2",
        ]
        self.log("  Installing TensorRT stack (onnx, tensorrt) in CP3 environment...")
        # Non-fatal by construction: TRT is an optimization and denoise degrades to
        # plain PyTorch without it, so nothing here may abort the install. Checking
        # returncode alone is not enough — _run itself can raise (missing uv binary,
        # OSError spawning the process), and an unhandled raise here would kill an
        # otherwise-complete install over an optional speedup.
        try:
            result = _run(
            [
                self._uv,
                "pip",
                "install",
                "--python",
                self._venv_python(cp3_dir),
                # NVIDIA index serves tensorrt-cu13[-bindings/-libs].
                "--extra-index-url",
                NVIDIA_PYPI_INDEX,
                "--index-strategy",
                "unsafe-best-match",
            ]
            + specs,
                cwd=bfs_dir,
                log_fn=self.log,
            )
        except Exception as exc:  # noqa: BLE001 — optional optimization, never fatal
            self.log(
                "  WARNING: CP3 TensorRT stack install could not run (non-fatal) — denoise "
                f"will use plain PyTorch: {type(exc).__name__}: {exc}"
            )
            return
        if result.returncode != 0:
            self.log(
                "  WARNING: CP3 TensorRT stack install failed (non-fatal) — denoise will "
                f"run on plain PyTorch: {result.stderr.strip()[:300]}"
            )

    def _verify_cp3_torch_is_cuda(self, cp3_dir: Path, torch_index: str) -> None:
        """Warn loudly if the CP3 torch is a CPU build when GPU was requested.

        The CP3 base install pulls torch in transitively as a CPU wheel; the
        GPU step is supposed to replace it from the CUDA index. If that replace
        silently no-ops (e.g. an install run without --reinstall, so the CPU
        ``2.12.1`` already satisfies the pin), denoising falls back to CPU with
        no error. ``torch.version.cuda`` is non-None for any CUDA wheel — even
        with no GPU physically present — so it cleanly distinguishes a CPU
        build from a CUDA build. Probe it and surface the exact reinstall
        command on a CPU build.
        """
        python = self._venv_python(cp3_dir)
        probe = "import torch, sys; sys.stdout.write(torch.version.cuda or '')"
        result = _run([python, "-c", probe], log_fn=lambda _msg: None)
        cuda_tag = (result.stdout or "").strip()
        if result.returncode == 0 and cuda_tag:
            self.log(f"  CP3 PyTorch is a CUDA build (cuda {cuda_tag}).")
            return

        torch_spec, torchvision_spec = self._torch_specs_for_index(torch_index)
        self.log(
            "  WARNING: CP3 PyTorch is a CPU-only build, but GPU was requested — "
            "denoising will run on CPU. The CUDA wheel did not replace the "
            "transitively-installed CPU torch. Reinstall it (note --reinstall, "
            "which the bare `uv pip install torch==...` omits, so the CPU build "
            "is otherwise kept):\n"
            f'    "{self._uv}" pip install --python "{python}" --reinstall '
            f"--index-url {torch_index} {torch_spec} {torchvision_spec}"
        )

    def _verify_cp3_env(self, cp3_dir: Path, *, repair: bool = True) -> None:
        """Verify the CP3 env can import the packages denoising depends on.

        If a probe import fails and ``repair`` is set, reinstall the core CP3
        packages individually (so an unresolvable heavy package can't
        atomically strand the lightweight I/O deps such as ``tifffile``) and
        re-verify once. Raises RuntimeError with an actionable message — and
        the exact reinstall command — only if the env is still incomplete
        after the repair attempt.
        """
        python = self._venv_python(cp3_dir)
        probe = "import tifffile, numpy, cellpose, torch"
        result = _run([python, "-c", probe], log_fn=lambda _msg: None)
        if result.returncode == 0:
            self.log("  CP3 environment verified (tifffile, numpy, cellpose, torch).")
            return

        if repair:
            self.log("  CP3 env incomplete — reinstalling core CP3 packages individually...")
            self._reinstall_cp3_core_packages(cp3_dir)
            self._verify_cp3_env(cp3_dir, repair=False)
            return

        captured = ((result.stderr or "") + (result.stdout or "")).strip() or "(no output)"
        # Same pins the install used — read from CP3_PACKAGES so the hint can't
        # tell the user to reinstall a version the installer no longer ships.
        specs = " ".join(f'"{s}"' for s in cp3_package_specs(("tifffile", "numpy", "cellpose")))
        # The probe also imports torch; if that's the failing module, point at
        # the CUDA-indexed reinstall (a bare PyPI `torch` would land a CPU
        # build) rather than omitting it from the fix command entirely.
        if "torch" in captured:
            specs += (
                ' "torch>=2.11" "torchvision>=0.26" '
                "(use --index-url https://download.pytorch.org/whl/cu132 for the GPU build)"
            )
        reinstall = f'"{python}" -m pip install {specs}'
        raise RuntimeError(
            "CP3 denoising environment is incomplete — a core package failed to "
            "import even after a repair attempt.\n"
            f"Interpreter: {python}\n"
            f"Probe output:\n{captured}\n\n"
            "Fix it by reinstalling the CP3 packages, then re-run the installer "
            "(or just the denoise step):\n"
            f"  {reinstall}"
        )

    def _reinstall_cp3_core_packages(self, cp3_dir: Path) -> None:
        """Reinstall the import-critical CP3 packages, one command each.

        ``uv pip install`` resolves a multi-package batch atomically, so a
        single unresolvable package (e.g. a bioio reader) leaves the entire
        batch — ``tifffile`` included — uninstalled. Installing each package in
        its own command isolates failures so the lightweight deps the denoise
        runner imports at module load still land. Torch is intentionally left
        to its dedicated, index-aware install step.
        """
        python = self._venv_python(cp3_dir)
        for spec in cp3_package_specs(CP3_REPAIR_PACKAGES):
            result = _run(
                [self._uv, "pip", "install", "--python", python] + CP3_ONLY_BINARY_ARGS + [spec],
                log_fn=self.log,
            )
            if result.returncode != 0:
                self.log(f"  WARNING: CP3 reinstall of '{spec}' failed: {result.stderr}")

    def _update_cp3_config(self, bfs_dir: Path, cp3_dir: Path):
        config_file = self._find_installed_config_file(bfs_dir)
        if not config_file.exists():
            return

        self.log("  Updating config with CP3 paths...")
        content = config_file.read_text()
        cp3_abs = str(cp3_dir.resolve())

        if IS_WINDOWS:
            cp3_python = str(cp3_dir.resolve() / "Scripts" / "python.exe")
        else:
            cp3_python = str(cp3_dir.resolve() / "bin" / "python")

        content = re.sub(r"cp3_env_path,[^,]*,", lambda _: f"cp3_env_path,{cp3_abs},", content)
        content = re.sub(r"cp3_python,[^,]*,", lambda _: f"cp3_python,{cp3_python},", content)
        content = re.sub(r"cp3_env_type,[^,]*,", lambda _: "cp3_env_type,venv,", content)
        config_file.write_text(content)

    def _find_installed_config_file(self, bfs_dir: Path) -> Path:
        """Locate processing_parameters.csv in either staged source or installed wheel."""
        python = self._venv_python(bfs_dir / ".venv")
        result = _run(
            [
                python,
                "-c",
                (
                    "import bfs2; from pathlib import Path; "
                    "print(Path(bfs2.__file__).resolve().parent / 'config' / 'processing_parameters.csv')"
                ),
            ],
            cwd=bfs_dir,
        )
        if result.returncode == 0 and result.stdout.strip():
            installed = Path(result.stdout.strip().splitlines()[-1])
            if installed.exists():
                return installed

        source_config = bfs_dir / "bfs2" / "config" / "processing_parameters.csv"
        return source_config

    def _step_create_launchers(self):
        bfs_dir = self.install_dir / "BFS"

        if IS_WINDOWS:
            self._create_windows_launchers(bfs_dir)
        else:
            self._create_linux_launchers(bfs_dir)
        self._copy_workflow_wrappers(bfs_dir)

    def _copy_workflow_wrappers(self, bfs_dir: Path):
        """Place the numbered workflow wrappers where users double-click them.

        They ship as package data inside ``bfs2.tools.wrappers``; this copies them out to
        ``<install>/BFS/scripts`` — which is exactly the ``%BFS%`` the wrappers themselves default
        to — so the workflow is usable without cloning the source repo. Best-effort: a failure here
        must not fail an otherwise-good install, since ``bfs tools-path`` still locates them.
        """
        import shutil

        platform = "windows" if IS_WINDOWS else "linux"
        try:
            venv_dir = bfs_dir / ".venv"
            site = next(
                (p for p in venv_dir.rglob("bfs2/tools/wrappers") if p.is_dir()),
                None,
            )
            if site is None:
                self.log("    (packaged workflow wrappers not found; skipping)")
                return
            src = site / platform
            dst = bfs_dir / "scripts"
            dst.mkdir(parents=True, exist_ok=True)
            copied = 0
            for item in sorted(src.iterdir()) if src.is_dir() else []:
                if item.is_file():
                    shutil.copy2(item, dst / item.name)
                    copied += 1
            self.log(f"    Copied {copied} workflow wrapper(s) to {dst}")
        except OSError as exc:  # noqa: BLE001 - best-effort convenience step
            self.log(f"    (could not copy workflow wrappers: {exc})")

    def _create_windows_launchers(self, bfs_dir: Path):
        self._copy_windows_console_launcher(bfs_dir, "bfs2-cli")
        self._copy_windows_console_launcher(bfs_dir, "bfs2-ui")

        # Batch file launcher for CLI
        cli_bat = bfs_dir / "bfs2-cli.bat"
        cli_bat.write_text(
            "@echo off\n"
            f'cd /d "{bfs_dir}"\n'
            'call ".venv\\Scripts\\activate.bat"\n'
            'if "%~1"=="" (\n'
            "  echo BFS2 CLI environment ready.\n"
            "  echo.\n"
            "  echo Run headless commands like:\n"
            "  echo   python -m bfs2.cli batch C:\\path\\to\\project\\configs\\processing_parameters.csv C:\\path\\to\\project\\paths_csv\\file_list.csv --stages preprocess,segment,features,track,postprocess --output-dir C:\\path\\to\\project --gpu\n"
            "  echo   bfs batch C:\\path\\to\\project\\configs\\processing_parameters.csv C:\\path\\to\\project\\paths_csv\\file_list.csv --stages preprocess,segment,features,track,postprocess --output-dir C:\\path\\to\\project --gpu\n"
            "  echo.\n"
            "  cmd /k\n"
            "  exit /b\n"
            ")\n"
            "python -m bfs2.cli %*\n"
            "if errorlevel 1 pause\n",
        )
        self.log(f"  Created: {cli_bat}")

        cli_py = bfs_dir / "BFS_cli.py"
        cli_py.write_text(
            "from bfs2.cli import main\n\nif __name__ == '__main__':\n    main()\n",
        )
        self.log(f"  Created: {cli_py}")

        streamlit_launcher = self._write_streamlit_launcher(bfs_dir)

        # Batch file launcher for UI
        ui_bat = bfs_dir / "bfs2-ui.bat"
        ui_bat.write_text(
            "@echo off\n"
            f'cd /d "{bfs_dir}"\n'
            f'call "{bfs_dir}\\.venv\\Scripts\\activate.bat"\n'
            f'python -m streamlit run "{streamlit_launcher}" {_STREAMLIT_TTL_FLAG}\n',
        )
        self.log(f"  Created: {ui_bat}")

        # PowerShell launcher for UI (more reliable)
        ui_ps1 = bfs_dir / "bfs2-ui.ps1"
        ui_ps1.write_text(
            f'Set-Location -LiteralPath "{bfs_dir}"\n'
            f'& "{bfs_dir}\\.venv\\Scripts\\Activate.ps1"\n'
            f'python -m streamlit run "{streamlit_launcher}" {_STREAMLIT_TTL_FLAG}\n',
        )
        self.log(f"  Created: {ui_ps1}")

        self._install_windows_icon(bfs_dir)
        if self.shortcuts:
            self._create_windows_shortcuts(bfs_dir)

    def _install_windows_icon(self, bfs_dir: Path) -> None:
        """Copy bfs2.ico into the install for the shortcuts and the Settings > Apps entry."""
        icon_src = _brand_asset("bfs2.ico")
        if icon_src is None:
            return
        try:
            shutil.copy2(icon_src, bfs_dir / "bfs2.ico")
        except OSError as exc:
            self.log(f"  WARNING: could not copy the BFS2 icon (non-fatal): {exc}")

    def _step_register_windows_app(self):
        """List BFS2 in Settings > Apps, with an Uninstall button that runs our uninstaller.

        NON-FATAL: an install that cannot write the registry still works; it just
        has to be removed by hand (or with install/uninstall.ps1).
        """
        bfs_dir = self.install_dir / "BFS"
        uninstaller = bfs_dir / UNINSTALLER_NAME
        try:
            # UTF-8 with BOM: Windows PowerShell 5.1 reads a BOM-less script as
            # the ANSI codepage, which would mangle a non-ASCII install path.
            uninstaller.write_text(_uninstall_script(bfs_dir, self.install_dir), encoding="utf-8-sig")
            self.log("  Measuring install size...")
            icon = bfs_dir / "bfs2.ico"
            values = _uninstall_registry_values(
                bfs_dir=bfs_dir,
                uninstaller=uninstaller,
                icon=icon if icon.is_file() else None,
                size_kb=_dir_size_kb(bfs_dir),
                version=BFS2_VERSION if BFS2_VERSION != "__VERSION__" else "",
                url=BFS2_REPO_URL.removesuffix(".git"),
                install_date=time.strftime("%Y%m%d"),
            )
            _write_uninstall_key(values)
        except OSError as exc:
            self.log(f"  WARNING: could not register BFS2 in Settings > Apps (non-fatal): {exc}")
            return
        self.log(f"  Registered: Settings > Apps > {APP_NAME} (Uninstall runs {uninstaller})")

    def _create_windows_shortcuts(self, bfs_dir: Path):
        """Add BFS2 to the Start Menu and the Desktop, with the BFS2 icon.

        The shortcuts target the venv's ``bfs2-ui.exe`` directly: pip's console
        launcher embeds the venv interpreter, so nothing has to be activated, and
        ``bfs2.ui.streamlit_launcher`` pins the models dir and the session TTL
        itself, so the working directory does not matter either. The console
        window starts minimized; closing it stops the app (the launcher tears
        down the whole process tree).

        Best-effort: a machine where PowerShell or WScript.Shell is locked down
        still gets a working install, launched from ``bfs2-ui.exe``.
        """
        icon = bfs_dir / "bfs2.ico"
        try:
            script = _windows_shortcut_script(
                ui_exe=bfs_dir / ".venv" / "Scripts" / "bfs2-ui.exe",
                cli_bat=bfs_dir / "bfs2-cli.bat",
                working_dir=bfs_dir,
                icon=icon if icon.is_file() else None,
            )
            result = _run(
                ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
                log_fn=lambda _msg: None,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self.log(f"  WARNING: could not create shortcuts (non-fatal): {exc}")
            return
        if result.returncode != 0:
            self.log(f"  WARNING: could not create shortcuts (non-fatal): {(result.stdout or '').strip()}")
            return
        self.log("  Created: Start Menu > BFS2 (BFS2, BFS2 Command Line) and a BFS2 Desktop shortcut")

    def _copy_windows_console_launcher(self, bfs_dir: Path, launcher_name: str):
        """Copy pip-generated Windows console launcher files from the venv into the install root."""
        scripts_dir = bfs_dir / ".venv" / "Scripts"
        copied_any = False

        for src in sorted(scripts_dir.glob(f"{launcher_name}*")):
            if not src.is_file():
                continue
            if src.suffix.lower() not in {".exe", ".py", ".manifest"}:
                continue
            dest = bfs_dir / src.name
            shutil.copy2(src, dest)
            copied_any = True
            self.log(f"  Created: {dest}")

        if not copied_any:
            self.log(f"  WARNING: Could not find generated launcher files for {launcher_name} in {scripts_dir}")

    def _create_linux_launchers(self, bfs_dir: Path):
        # Shell script launcher for CLI
        cli_sh = bfs_dir / "bfs2-cli.sh"
        cli_sh.write_text(
            f'#!/bin/bash\nsource "{bfs_dir}/.venv/bin/activate"\nbfs "$@"\n',
        )
        cli_sh.chmod(0o755)
        self.log(f"  Created: {cli_sh}")

        streamlit_launcher = self._write_streamlit_launcher(bfs_dir)

        # Shell script launcher for UI
        ui_sh = bfs_dir / "bfs2-ui.sh"
        ui_sh.write_text(
            "#!/bin/bash\n"
            f'cd "{bfs_dir}"\n'
            f'source "{bfs_dir}/.venv/bin/activate"\n'
            f'python -m streamlit run "{streamlit_launcher}" {_STREAMLIT_TTL_FLAG}\n',
        )
        ui_sh.chmod(0o755)
        self.log(f"  Created: {ui_sh}")

        # Desktop file
        desktop = bfs_dir / "BFS2.desktop"
        desktop.write_text(
            "[Desktop Entry]\n"
            "Type=Application\n"
            f"Name=BFS2\n"
            f"Exec={ui_sh}\n"
            "Terminal=false\n"
            "Categories=Science;Education;\n",
        )
        self.log(f"  Created: {desktop}")

    def _write_streamlit_launcher(self, bfs_dir: Path) -> Path:
        """Return the script the UI launchers run.

        Streamlit reads ``.streamlit/config.toml`` and serves ``static/`` from the main script's
        directory, so the launchers run the packaged ``bfs2/ui/streamlit_entrypoint.py``, which has
        the theme and the Inter fonts beside it. A root-level BFS.py wrapper (no theme, no fonts)
        is written only when that file cannot be found in the venv.
        """
        packaged = _packaged_streamlit_entrypoint(bfs_dir)
        if packaged is not None:
            self.log(f"  UI launchers run: {packaged}")
            return packaged
        self.log("  WARNING: packaged streamlit_entrypoint.py not found; writing an unthemed BFS.py wrapper")
        launcher = bfs_dir / "BFS.py"
        launcher.write_text(
            "from bfs2.ui.streamlit_app.app import main\n\nif __name__ == '__main__':\n    main()\n",
        )
        self.log(f"  Created: {launcher}")
        return launcher

    def _step_verify(self):
        bfs_dir = self.install_dir / "BFS"
        if IS_WINDOWS:
            python = str(bfs_dir / ".venv" / "Scripts" / "python.exe")
        else:
            python = str(bfs_dir / ".venv" / "bin" / "python")

        verify_script = (
            "import sys; "
            "print(f'  Python: {sys.version}'); "
            "import bfs2; print('  bfs2: OK'); "
            "import numpy; print('  numpy: OK'); "
            "import cellpose; print('  cellpose: OK'); "
            "import cv2; print(f'  cv2: OK ({cv2.__version__})'); "
            "print('  All core imports verified!')"
        )
        result = _run([python, "-c", verify_script], cwd=bfs_dir, log_fn=self.log)
        if result.returncode != 0:
            self.log("  WARNING: Verification had errors (non-fatal)")
        elif self.gpu:
            warmup_script = (
                "try:\n"
                "    import cupy as cp\n"
                "    import cupyx.scipy.ndimage as cp_nd\n"
                "    if cp.cuda.runtime.getDeviceCount() <= 0:\n"
                "        print('  CuPy: no CUDA device detected')\n"
                "    else:\n"
                "        vol = cp.zeros((8, 128, 128), dtype=cp.uint8)\n"
                "        vol[:, 32:96, 40:104] = 1\n"
                "        zmax = vol.sum(axis=0) >= 2\n"
                "        lbl, _ = cp_nd.label(zmax)\n"
                "        _ = cp.bincount(lbl.ravel().astype(cp.int64))\n"
                "        cp.cuda.Stream.null.synchronize()\n"
                "        print('  CuPy ROI kernels warmed')\n"
                "except Exception as e:\n"
                "    print(f'  CuPy warmup skipped: {type(e).__name__}: {e}')\n"
            )
            _run([python, "-c", warmup_script], cwd=bfs_dir, log_fn=self.log)

    def _print_summary(self):
        bfs_dir = self.install_dir / "BFS"
        self.log(f"\n  Install location: {bfs_dir}")
        self.log(f"  Python version:   {self.python_version}")
        self.log(f"  GPU support:      {'Yes' if self.gpu else 'No'}")
        self.log(f"  CP3 denoising:    {'Yes' if self.install_cp3 else 'No'}")
        self.log(f"  Dev tools:        {'Yes' if self.dev else 'No'}")
        if IS_WINDOWS:
            self.log(f"\n  To launch UI:  double-click {bfs_dir / 'bfs2-ui.exe'}")
            self.log(f"  To use CLI:    run {bfs_dir / 'bfs2-cli.exe'} --help")
        else:
            self.log(f"\n  To launch UI:  {bfs_dir / 'bfs2-ui.sh'}")
            self.log(f"  To use CLI:    {bfs_dir / 'bfs2-cli.sh'} --help")


def _ps_quote(value: str | Path) -> str:
    """Quote a value as a PowerShell single-quoted literal (no expansion at all)."""
    return "'" + str(value).replace("'", "''") + "'"


def _windows_shortcut_script(*, ui_exe: Path, cli_bat: Path, working_dir: Path, icon: Path | None) -> str:
    """PowerShell that writes the Start Menu and Desktop shortcuts.

    Folder paths come from ``[Environment]::GetFolderPath`` rather than
    ``%USERPROFILE%\\Desktop``, which is wrong whenever OneDrive or Group Policy
    redirects the Desktop. Re-running overwrites the shortcuts in place.
    WindowStyle 7 starts the UI's server console minimized; 1 is a normal window.
    """
    icon_line = f"$l.IconLocation = {_ps_quote(f'{icon},0')}; " if icon is not None else ""
    return (
        "$ErrorActionPreference = 'Stop'\n"
        "$shell = New-Object -ComObject WScript.Shell\n"
        "function New-BfsLink($path, $target, $description, $style) {\n"
        "  $l = $shell.CreateShortcut($path); $l.TargetPath = $target; "
        f"$l.WorkingDirectory = {_ps_quote(working_dir)}; {icon_line}"
        "$l.Description = $description; $l.WindowStyle = $style; $l.Save()\n"
        "}\n"
        "$menu = Join-Path ([Environment]::GetFolderPath('Programs')) 'BFS2'\n"
        "New-Item -ItemType Directory -Force -Path $menu | Out-Null\n"
        f"New-BfsLink (Join-Path $menu 'BFS2.lnk') {_ps_quote(ui_exe)} {_ps_quote(APP_TAGLINE)} 7\n"
        f"New-BfsLink (Join-Path $menu 'BFS2 Command Line.lnk') {_ps_quote(cli_bat)} "
        "'BFS2 command line (bfs batch, bfs --help)' 1\n"
        "New-BfsLink (Join-Path ([Environment]::GetFolderPath('Desktop')) 'BFS2.lnk') "
        f"{_ps_quote(ui_exe)} {_ps_quote(APP_TAGLINE)} 7\n"
    )


def _dir_size_kb(path: Path) -> int:
    """Total size of the files under ``path`` in KiB (Settings > Apps' EstimatedSize)."""
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                continue
    return total // 1024


def _uninstall_registry_values(
    *,
    bfs_dir: Path,
    uninstaller: Path,
    icon: Path | None,
    size_kb: int,
    version: str,
    url: str,
    install_date: str,
) -> dict[str, str | int]:
    """The Uninstall-key values Settings > Apps reads; str is REG_SZ, int is REG_DWORD."""
    command = f'powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "{uninstaller}"'
    values: dict[str, str | int] = {
        "DisplayName": APP_NAME,
        "Publisher": PUBLISHER,
        "Comments": APP_TAGLINE,
        "InstallLocation": str(bfs_dir),
        "InstallDate": install_date,
        "UninstallString": command,
        "QuietUninstallString": command + " -Quiet",
        "URLInfoAbout": url,
        "NoModify": 1,
        "NoRepair": 1,
        # REG_DWORD: a multi-terabyte install would overflow it, so clamp.
        "EstimatedSize": min(size_kb, 0xFFFFFFFF),
    }
    if version:
        values["DisplayVersion"] = version
    if icon is not None:
        values["DisplayIcon"] = str(icon)
    return values


def _write_uninstall_key(values: dict[str, str | int]) -> None:
    """Write ``values`` under HKCU\\UNINSTALL_KEY (Windows only)."""
    import winreg

    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY, 0, winreg.KEY_SET_VALUE) as key:
        for name, value in values.items():
            kind = winreg.REG_DWORD if isinstance(value, int) else winreg.REG_SZ
            winreg.SetValueEx(key, name, 0, kind, value)


def _uninstall_script(bfs_dir: Path, install_dir: Path) -> str:
    """PowerShell run by Settings > Apps > BFS2 > Uninstall.

    Removes only what the installer created: ``<install>\\BFS`` (the venvs, the
    uv Python and cache all live inside it), the shortcuts that point into it,
    and the registry entry -- then ``<install>`` itself only if that left it
    empty, because a user may have pointed the installer at a folder that holds
    other things. The registry entry goes last, so a removal that fails part
    way stays listed and can simply be run again.
    """
    registry_path = "HKCU:\\" + UNINSTALL_KEY
    # Raw: every backslash below is PowerShell's (paths, the \\?\ long-path prefix).
    return rf"""param([switch]$Quiet)
$ErrorActionPreference = 'Continue'
$BfsDir = {_ps_quote(bfs_dir)}
$InstallDir = {_ps_quote(install_dir)}
$Key = {_ps_quote(registry_path)}
Add-Type -AssemblyName System.Windows.Forms
function Show-Message($text, $buttons, $icon) {{
  if ($Quiet) {{ return 'Yes' }}
  return [string][System.Windows.Forms.MessageBox]::Show($text, 'Uninstall {APP_NAME}', $buttons, $icon)
}}
function Test-InBfsDir($path) {{
  return $path -and $path.StartsWith($BfsDir + '\', [StringComparison]::OrdinalIgnoreCase)
}}

$answer = Show-Message "Remove {APP_NAME} from`n$BfsDir ?`n`nProjects and data saved outside this folder are not touched." 'YesNo' 'Question'
if ($answer -ne 'Yes') {{ exit 1 }}
# Nothing below may run with its working directory inside the folder it deletes.
Set-Location -LiteralPath $env:TEMP

# 1. Stop BFS2: anything running from the install folder (the UI server, its
#    Python workers, a CLI run) holds files open and would block the delete.
Get-Process | Where-Object {{ Test-InBfsDir $_.Path }} | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2

# 2. Shortcuts, but only ones that point into this install.
$shell = New-Object -ComObject WScript.Shell
$menu = Join-Path ([Environment]::GetFolderPath('Programs')) '{APP_NAME}'
$links = @(Get-ChildItem -LiteralPath $menu -Filter *.lnk -ErrorAction SilentlyContinue)
$links += @(Get-Item -LiteralPath (Join-Path ([Environment]::GetFolderPath('Desktop')) '{APP_NAME}.lnk') -ErrorAction SilentlyContinue)
foreach ($link in $links) {{
  if (Test-InBfsDir $shell.CreateShortcut($link.FullName).TargetPath) {{
    Remove-Item -LiteralPath $link.FullName -Force -ErrorAction SilentlyContinue
  }}
}}
if ((Test-Path -LiteralPath $menu) -and -not (Get-ChildItem -LiteralPath $menu -Force)) {{
  Remove-Item -LiteralPath $menu -Force -ErrorAction SilentlyContinue
}}

# 3. Files. rd with the \\?\ prefix removes paths past MAX_PATH (deep venv
#    paths), which Windows PowerShell 5.1's Remove-Item cannot.
$rdPath = if ($BfsDir.StartsWith('\\')) {{ $BfsDir }} else {{ '\\?\' + $BfsDir }}
& cmd.exe /c rd /s /q "$rdPath"
if ((Test-Path -LiteralPath $InstallDir) -and -not (Get-ChildItem -LiteralPath $InstallDir -Force)) {{
  Remove-Item -LiteralPath $InstallDir -Force -ErrorAction SilentlyContinue
}}

if (Test-Path -LiteralPath $BfsDir) {{
  Show-Message "Some files in`n$BfsDir`ncould not be removed. Close any program using them (a terminal, Explorer, an editor) and run Uninstall again from Settings > Apps." 'OK' 'Warning' | Out-Null
  exit 2
}}

# 4. The Settings > Apps entry, last.
Remove-Item -LiteralPath $Key -Recurse -Force -ErrorAction SilentlyContinue
Show-Message '{APP_NAME} was removed.' 'OK' 'Information' | Out-Null
exit 0
"""


# ---------------------------------------------------------------------------
# GUI (tkinter)
# ---------------------------------------------------------------------------
# Palette shared with install/assets/make_brand_assets.py (icon and splash).
BRAND_NAVY = "#081428"
BRAND_INDIGO = "#1E2963"
BRAND_CYAN = "#22D3EE"
BRAND_ACCENT = "#0891B2"
BRAND_ACCENT_ACTIVE = "#0E7490"
BRAND_MUTED = "#94A3B8"
BRAND_BG = "#F1F5F9"
BRAND_CARD = "#FFFFFF"
BRAND_BORDER = "#CBD5E1"
BRAND_TEXT = "#0F172A"
BRAND_ERROR = "#DC2626"
BRAND_SUCCESS = "#059669"

# run_all() logs "[i/N] <step>..." at the start of every step; the GUI reads
# that line to drive its progress bar rather than threading a callback through.
_STEP_LINE_RE = re.compile(r"^\[(\d+)/(\d+)\]\s+(.*?)\.{3}$")


def _brand_asset(name: str) -> Path | None:
    """Locate a brand asset in the PyInstaller bundle, or next to the source."""
    bundle = getattr(sys, "_MEIPASS", None)
    candidates = [Path(bundle) / "brand" / name] if bundle else []
    candidates.append(Path(__file__).resolve().parent / "assets" / name)
    return next((p for p in candidates if p.is_file()), None)


def _parse_step_line(msg: str) -> tuple[int, int, str] | None:
    """Return (step, total, description) for a run_all() step header, else None."""
    m = _STEP_LINE_RE.match(msg.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), m.group(3)


def _hex_blend(a: str, b: str, t: float) -> str:
    """Linear blend between two #RRGGBB colours."""
    ca = [int(a[i : i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb, strict=True))


def _enable_windows_dpi_awareness() -> None:
    """Render crisp text on scaled displays instead of a bitmap-stretched blur."""
    if not IS_WINDOWS:
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass


class InstallerGUI:
    """Tkinter-based installer GUI."""

    def __init__(self):
        _enable_windows_dpi_awareness()
        self.root = tk.Tk()
        self.root.title(f"{APP_NAME} Installer")
        self._scale = max(self.root.winfo_fpixels("1i") / 96.0, 1.0)
        self.root.geometry(f"{self._px(760)}x{self._px(720)}")
        self.root.minsize(self._px(640), self._px(600))
        self.root.resizable(True, True)
        self.root.configure(background=BRAND_BG)

        logo_path = _brand_asset("bfs2_logo_64.png")
        self._logo = tk.PhotoImage(file=str(logo_path)) if logo_path else None
        if self._logo is not None:
            self.root.iconphoto(True, self._logo)

        self._install_running = False
        self._apply_style()
        self._build_ui()

    def _px(self, n: float) -> int:
        return round(n * self._scale)

    def _apply_style(self):
        family = "Segoe UI" if IS_WINDOWS else "TkDefaultFont"
        self._font = (family, 10)
        self._font_bold = (family, 10, "bold")
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", background=BRAND_BG, foreground=BRAND_TEXT, font=self._font)
        style.configure("TFrame", background=BRAND_BG)
        style.configure("Card.TFrame", background=BRAND_CARD)
        style.configure("Section.TLabel", background=BRAND_BG, foreground=BRAND_TEXT, font=self._font_bold)
        style.configure("Card.TLabel", background=BRAND_CARD)
        style.configure("Status.TLabel", background=BRAND_BG, foreground=BRAND_TEXT, font=self._font_bold)
        style.configure("Hint.TLabel", background=BRAND_BG, foreground=BRAND_MUTED)
        style.configure("TEntry", fieldbackground=BRAND_CARD, bordercolor=BRAND_BORDER, padding=4)
        style.map("TEntry", bordercolor=[("focus", BRAND_ACCENT)], lightcolor=[("focus", BRAND_ACCENT)])
        for widget in ("TCheckbutton", "TRadiobutton"):
            style.configure(widget, background=BRAND_CARD, indicatorbackground=BRAND_CARD, focuscolor=BRAND_CARD)
            style.map(
                widget,
                background=[("active", BRAND_CARD)],
                indicatorbackground=[("selected", BRAND_ACCENT), ("pressed", BRAND_BG)],
                indicatorforeground=[("selected", BRAND_CARD)],
            )
        style.configure("TButton", padding=(self._px(12), self._px(5)), bordercolor=BRAND_BORDER)
        style.configure(
            "Accent.TButton",
            background=BRAND_ACCENT,
            foreground="#FFFFFF",
            bordercolor=BRAND_ACCENT,
            font=self._font_bold,
            padding=(self._px(20), self._px(6)),
        )
        style.map(
            "Accent.TButton",
            background=[("disabled", BRAND_BORDER), ("active", BRAND_ACCENT_ACTIVE)],
            foreground=[("disabled", BRAND_MUTED)],
        )
        style.configure(
            "Brand.Horizontal.TProgressbar",
            troughcolor="#E2E8F0",
            background=BRAND_ACCENT,
            bordercolor="#E2E8F0",
            lightcolor=BRAND_ACCENT,
            darkcolor=BRAND_ACCENT,
            thickness=self._px(8),
        )

    def _build_header(self):
        """Dark banner with the mark, product name and version, matching the splash."""
        height = self._px(112)
        header = tk.Canvas(self.root, height=height, highlightthickness=0, background=BRAND_NAVY)
        header.pack(fill="x")
        version_text = BFS2_VERSION if BFS2_VERSION != "__VERSION__" else "dev"
        family = self._font[0]

        def _draw(_event=None):
            header.delete("all")
            width = header.winfo_width()
            for y in range(height):
                header.create_line(0, y, width, y, fill=_hex_blend(BRAND_INDIGO, BRAND_NAVY, y / height))
            x = self._px(24)
            if self._logo is not None:
                header.create_image(x, height // 2, image=self._logo, anchor="w")
                x += self._logo.width() + self._px(16)
            header.create_text(
                x,
                height // 2 - self._px(4),
                text=f"{APP_NAME} Installer",
                anchor="sw",
                fill="#F1F5F9",
                font=(family, 18, "bold"),
            )
            right = width - self._px(24)
            header.create_text(
                right,
                height // 2 - self._px(4),
                text=f"v{version_text}",
                anchor="se",
                fill=BRAND_CYAN,
                font=(family, 10, "bold"),
            )
            # Wrapped, not clipped: the tagline is wider than the header at 10pt.
            header.create_text(
                x,
                height // 2 + self._px(4),
                anchor="nw",
                fill=BRAND_MUTED,
                font=(family, 10),
                width=right - x,
                text="3D nuclei and cell segmentation, feature extraction,\nclassification, and tracking workflow app",
            )

        header.bind("<Configure>", _draw)

    def _build_ui(self):
        root = self.root
        self._build_header()

        # Packed before the body so a short window squeezes the log, not the buttons.
        btn_frame = ttk.Frame(root, padding=(self._px(20), self._px(8), self._px(20), self._px(16)))
        btn_frame.pack(side="bottom", fill="x")
        ttk.Label(btn_frame, text="Installs per user; no administrator rights needed.", style="Hint.TLabel").pack(
            side="left"
        )
        self.install_btn = ttk.Button(btn_frame, text="Install", style="Accent.TButton", command=self._start_install)
        self.install_btn.pack(side="right")
        self.quit_btn = ttk.Button(btn_frame, text="Quit", command=self._quit)
        self.quit_btn.pack(side="right", padx=self._px(8))

        body = ttk.Frame(root, padding=(self._px(20), self._px(16), self._px(20), self._px(8)))
        body.pack(fill="both", expand=True)

        # Options card
        opts = self._card(body, "Installation Options", padding=self._px(12))
        opts.columnconfigure(1, weight=1)
        row_pad = {"pady": self._px(4)}

        # Install directory
        ttk.Label(opts, text="Install to", style="Card.TLabel").grid(row=0, column=0, sticky="w", **row_pad)
        self.dir_var = tk.StringVar(value=self._default_install_dir())
        self.dir_entry = ttk.Entry(opts, textvariable=self.dir_var)
        self.dir_entry.grid(row=0, column=1, sticky="ew", padx=self._px(8), **row_pad)
        self._bind_path_entry(self.dir_entry)
        ttk.Button(opts, text="Browse...", command=self._browse_dir).grid(row=0, column=2, columnspan=2, sticky="ew")

        # Models folder / zip (optional)
        ttk.Label(opts, text="Models (optional)", style="Card.TLabel").grid(row=1, column=0, sticky="w", **row_pad)
        self.models_var = tk.StringVar(value="")
        self.models_entry = ttk.Entry(opts, textvariable=self.models_var)
        self.models_entry.grid(row=1, column=1, sticky="ew", padx=self._px(8), **row_pad)
        self._bind_path_entry(self.models_entry)
        ttk.Button(opts, text="Folder...", command=self._browse_models_dir).grid(row=1, column=2, sticky="ew")
        ttk.Button(opts, text="Zip...", command=self._browse_models_zip).grid(
            row=1, column=3, sticky="ew", padx=(self._px(4), 0)
        )

        # Python version
        ttk.Label(opts, text="Python version", style="Card.TLabel").grid(row=2, column=0, sticky="w", **row_pad)
        py_frame = ttk.Frame(opts, style="Card.TFrame")
        py_frame.grid(row=2, column=1, columnspan=3, sticky="w", padx=self._px(8), **row_pad)
        self.py_var = tk.StringVar(value=DEFAULT_PYTHON)
        for v in PYTHON_VERSIONS:
            ttk.Radiobutton(py_frame, text=v, variable=self.py_var, value=v).pack(side="left", padx=(0, self._px(16)))

        # Checkboxes
        ttk.Separator(opts).grid(row=3, column=0, columnspan=4, sticky="ew", pady=self._px(8))
        self.gpu_var = tk.BooleanVar(value=True)
        self.cp3_var = tk.BooleanVar(value=True)
        self.dev_var = tk.BooleanVar(value=False)
        self.shortcuts_var = tk.BooleanVar(value=IS_WINDOWS)
        options = [
            ("GPU support (NVIDIA CUDA)", self.gpu_var),
            ("CP3 denoising environment (Cellpose 3)", self.cp3_var),
            ("Development tools (pytest, ruff, mypy)", self.dev_var),
        ]
        if IS_WINDOWS:
            options.append(("Desktop and Start Menu shortcuts", self.shortcuts_var))
        for row, (text, var) in enumerate(
            options,
            start=4,
        ):
            ttk.Checkbutton(opts, text=text, variable=var).grid(
                row=row, column=0, columnspan=4, sticky="w", pady=self._px(2)
            )

        # Progress
        progress_frame = ttk.Frame(body)
        progress_frame.pack(fill="x", pady=(self._px(16), 0))
        self.status_var = tk.StringVar(value="Ready to install.")
        self.status_label = ttk.Label(progress_frame, textvariable=self.status_var, style="Status.TLabel")
        self.status_label.pack(anchor="w")
        self.progress = ttk.Progressbar(
            progress_frame, style="Brand.Horizontal.TProgressbar", mode="determinate", maximum=100
        )
        self.progress.pack(fill="x", pady=(self._px(6), 0))

        # Log output
        log_frame = self._card(body, "Installation Log", padding=0, expand=True)

        self.log_text = scrolledtext.ScrolledText(
            log_frame,
            height=12,
            font=("Consolas" if IS_WINDOWS else "TkFixedFont", 9),
            background=BRAND_NAVY,
            foreground="#CBD5E1",
            insertbackground="#CBD5E1",
            selectbackground=BRAND_ACCENT,
            relief="flat",
            borderwidth=0,
            padx=self._px(10),
            pady=self._px(8),
        )
        self.log_text.pack(fill="both", expand=True)

    def _card(self, parent, title: str, *, padding: int, expand: bool = False) -> ttk.Frame:
        """A section heading over a white, 1px-bordered panel; returns the panel."""
        ttk.Label(parent, text=title, style="Section.TLabel").pack(anchor="w", pady=(self._px(8), self._px(4)))
        border = tk.Frame(parent, background=BRAND_CARD, highlightthickness=1, highlightbackground=BRAND_BORDER)
        border.pack(fill="both" if expand else "x", expand=expand)
        inner = ttk.Frame(border, style="Card.TFrame", padding=padding)
        inner.pack(fill="both", expand=True)
        return inner

    def _set_status(self, text: str, color: str = BRAND_TEXT) -> None:
        self.status_var.set(text)
        ttk.Style(self.root).configure("Status.TLabel", foreground=color)

    def _default_install_dir(self) -> str:
        return str(Path.home() / "BFS2")

    def _bind_path_entry(self, entry: ttk.Entry) -> None:
        # Scroll long paths back to the start after paste / focus-out so the
        # leading characters (e.g. the ``\\`` of a UNC path) stay visible
        # instead of being hidden by the entry scrolling to the cursor.
        def _to_start(_event=None):
            entry.after_idle(lambda: entry.xview_moveto(0))

        entry.bind("<<Paste>>", _to_start, add="+")
        entry.bind("<FocusOut>", _to_start, add="+")

    def _set_path_var(self, var: tk.StringVar, entry: ttk.Entry, value: str) -> None:
        var.set(value)
        entry.icursor(0)
        entry.xview_moveto(0)

    def _browse_dir(self):
        d = filedialog.askdirectory(title="Select Installation Directory")
        if d:
            self._set_path_var(self.dir_var, self.dir_entry, d)

    def _browse_models_dir(self):
        d = filedialog.askdirectory(
            title="Select Models Folder (contains models/segmentation_models/, models/labelfree/, ...)"
        )
        if d:
            self._set_path_var(self.models_var, self.models_entry, d)

    def _browse_models_zip(self):
        f = filedialog.askopenfilename(
            title="Select Models Archive",
            filetypes=[("Zip archive", "*.zip"), ("All files", "*.*")],
        )
        if f:
            self._set_path_var(self.models_var, self.models_entry, f)

    def _log(self, msg: str):
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        step = _parse_step_line(msg)
        if step is not None:
            index, total, desc = step
            self.progress.configure(value=100 * (index - 1) / total)
            self._set_status(f"Step {index} of {total}: {desc}")
        self.root.update_idletasks()

    def _log_threadsafe(self, msg: str):
        self.root.after(0, self._log, msg)

    def _start_install(self):
        if self._install_running:
            return

        self._install_running = True
        self.install_btn.configure(state="disabled")
        self.log_text.delete("1.0", "end")
        self.progress.configure(value=0)
        self._set_status("Starting installation...")

        installer = BFS2Installer(
            install_dir=self.dir_var.get(),
            python_version=self.py_var.get(),
            gpu=self.gpu_var.get(),
            install_cp3=self.cp3_var.get(),
            dev=self.dev_var.get(),
            models_path=self.models_var.get().strip() or None,
            log_fn=self._log_threadsafe,
            shortcuts=self.shortcuts_var.get(),
        )

        def _run_install():
            success = installer.run_all()
            self.root.after(0, self._install_done, success)

        thread = threading.Thread(target=_run_install, daemon=True)
        thread.start()

    def _install_done(self, success: bool):
        self._install_running = False
        self.install_btn.configure(state="normal")
        if success:
            self.progress.configure(value=100)
            self._set_status("Installation complete.", BRAND_SUCCESS)
        else:
            self._set_status("Installation failed. See the log below for details.", BRAND_ERROR)
        if success:
            messagebox.showinfo("Success", "BFS2 installed successfully!")
        else:
            messagebox.showerror("Error", "Installation failed. Check the log for details.")

    def _quit(self):
        if self._install_running:
            if not messagebox.askyesno("Confirm", "Installation in progress. Quit anyway?"):
                return
        self.root.destroy()

    def run(self):
        self.root.mainloop()


# ---------------------------------------------------------------------------
# CLI mode
# ---------------------------------------------------------------------------
def cli_main():
    parser = argparse.ArgumentParser(description=f"{APP_NAME} Installer")
    parser.add_argument(
        "--install-dir",
        default=str(Path.home() / "BFS2"),
        help="Installation directory (default: ~/BFS2)",
    )
    parser.add_argument(
        "--python",
        default=DEFAULT_PYTHON,
        choices=PYTHON_VERSIONS,
        help=f"Python version (default: {DEFAULT_PYTHON})",
    )
    parser.add_argument("--no-gpu", action="store_true", help="Skip GPU/CUDA dependencies")
    parser.add_argument("--no-cp3", action="store_true", help="Skip CP3 denoising environment")
    parser.add_argument("--dev", action="store_true", help="Include development tools")
    parser.add_argument(
        "--models-path",
        default=None,
        help="Path to a models folder or .zip archive to copy into <install_dir>/BFS/models/ "
        "(optional; skipped if not provided)",
    )
    parser.add_argument("--no-gui", action="store_true", help="Run in CLI mode (no GUI)")
    parser.add_argument(
        "--no-shortcuts",
        action="store_true",
        help="Windows: skip the Desktop and Start Menu shortcuts",
    )

    args = parser.parse_args()

    installer = BFS2Installer(
        install_dir=args.install_dir,
        python_version=args.python,
        gpu=not args.no_gpu,
        install_cp3=not args.no_cp3,
        dev=args.dev,
        models_path=args.models_path,
        shortcuts=not args.no_shortcuts,
    )
    success = installer.run_all()
    sys.exit(0 if success else 1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def _close_splash() -> None:
    """Dismiss the bootloader's splash screen (Windows builds only)."""
    try:
        import pyi_splash  # type: ignore[import-not-found]
    except ImportError:
        return
    pyi_splash.close()


def main():
    _close_splash()
    # If --no-gui flag is present, use CLI mode
    if "--no-gui" in sys.argv:
        cli_main()
        return

    # Try GUI, fall back to CLI
    try:
        gui = InstallerGUI()
        gui.run()
    except tk.TclError:
        print("No display available. Falling back to CLI mode.")
        print("Use --no-gui flag to skip this message.\n")
        cli_main()


if __name__ == "__main__":
    main()
