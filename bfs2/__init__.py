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
from typing import TYPE_CHECKING

__version__ = "2.11.0"  # x-release-please-version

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
