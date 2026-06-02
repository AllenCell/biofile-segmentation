"""
BFS 2.0: 3D Nuclei Segmentation, Tracking, and Feature Extraction Pipeline

A modular, well-documented pipeline for automated 3D cell analysis.

Quick Start:
    from bfs2.api import run_segmentation
    from bfs2.types import SegmentationRequest

    request = SegmentationRequest(
        input_path=Path("data/image.nd2"),
        channel="DAPI",
    )
    result = run_segmentation(request)

For CLI usage:
    bfs segment --input-path data/image.nd2 --channel DAPI
    bfs track --masks-dir project/masks/DAPI
    bfs features --masks-dir project/masks --raw-dir project/raw --channels DAPI,GFP
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

__version__ = "2.13.0"  # x-release-please-version


def _ensure_cupy_cache_dir() -> None:
    """Point CuPy's on-disk kernel cache at a writable per-user location.

    CuPy defaults to ``~/.cupy/kernel_cache`` on Windows, which is frequently
    not writable on managed/installer deployments (locked ACLs, antivirus,
    roaming-profile redirection). When the write fails, CuPy raises
    ``PermissionError`` during JIT compile and any kernel-using measurement
    (e.g. Zernike) silently returns no features for every task.

    We set ``CUPY_CACHE_DIR`` to ``~/.cache/bfs2/cupy_kernels`` before any
    CuPy import so the first JIT compile lands somewhere reliably writable.
    Honors a pre-existing ``CUPY_CACHE_DIR`` so users can still override.
    """
    if os.environ.get("CUPY_CACHE_DIR"):
        return
    try:
        cache_dir = Path.home() / ".cache" / "bfs2" / "cupy_kernels"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["CUPY_CACHE_DIR"] = str(cache_dir)
    except (OSError, RuntimeError):
        # Home unwritable / undeterminable / sandboxed FS — fall back to CuPy
        # default and let the kernel-compile error surface where it normally
        # would. RuntimeError covers Path.home() failing to resolve $HOME.
        pass


_ensure_cupy_cache_dir()

# Lazy imports for efficiency
_LAZY_IMPORTS = {
    # Configuration
    "BFS2Configuration": (".config", "BFS2Configuration"),
    "ParameterManager": (".config", "ParameterManager"),
    "get_config_40x_widefield_h2b": (".config", "get_config_40x_widefield_h2b"),
    # I/O
    "ImageMetadata": (".io", "ImageMetadata"),
    "extract_metadata": (".io", "extract_metadata"),
    "auto_populate_config_from_file": (".io", "auto_populate_config_from_file"),
    # API (new)
    "run_preprocessing": (".api", "run_preprocessing"),
    "run_segmentation": (".api", "run_segmentation"),
    "run_tracking": (".api", "run_tracking"),
    "run_features": (".api", "run_features"),
    "run_classification": (".api", "run_classification"),
    "run_pipeline": (".api", "run_pipeline"),
    # Types (new)
    "PreprocessRequest": (".types", "PreprocessRequest"),
    "SegmentationRequest": (".types", "SegmentationRequest"),
    "TrackingRequest": (".types", "TrackingRequest"),
    "FeatureRequest": (".types", "FeatureRequest"),
    "ClassificationRequest": (".types", "ClassificationRequest"),
    "PipelineRequest": (".types", "PipelineRequest"),
    "PreprocessResult": (".types", "PreprocessResult"),
    "SegmentationResult": (".types", "SegmentationResult"),
    "TrackingResult": (".types", "TrackingResult"),
    "FeatureResult": (".types", "FeatureResult"),
    "ClassificationResult": (".types", "ClassificationResult"),
    "PipelineResult": (".types", "PipelineResult"),
    # Exceptions (new)
    "BFS2Error": (".exceptions", "BFS2Error"),
    "SegmentationError": (".exceptions", "SegmentationError"),
    "TrackingError": (".exceptions", "TrackingError"),
    "ConfigurationError": (".exceptions", "ConfigurationError"),
    # Analytics (optional)
    "FeatureCatalog": (".analytics", "FeatureCatalog"),
    "FeatureQuery": (".analytics", "FeatureQuery"),
}

if TYPE_CHECKING:
    from .analytics import (
        FeatureCatalog,
        FeatureQuery,
    )
    from .api import (
        run_classification,
        run_features,
        run_pipeline,
        run_preprocessing,
        run_segmentation,
        run_tracking,
    )
    from .config import (
        BFS2Configuration,
        ParameterManager,
        get_config_40x_widefield_h2b,
    )
    from .exceptions import (
        BFS2Error,
        ConfigurationError,
        SegmentationError,
        TrackingError,
    )
    from .io import (
        ImageMetadata,
        auto_populate_config_from_file,
        extract_metadata,
    )
    from .types import (
        ClassificationRequest,
        ClassificationResult,
        FeatureRequest,
        FeatureResult,
        PipelineRequest,
        PipelineResult,
        PreprocessRequest,
        PreprocessResult,
        SegmentationRequest,
        SegmentationResult,
        TrackingRequest,
        TrackingResult,
    )


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_path, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return ["__version__"] + list(_LAZY_IMPORTS.keys())


__all__ = ["__version__"] + list(_LAZY_IMPORTS.keys())
