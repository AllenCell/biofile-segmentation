"""
BFS 2.0 Feature Extraction Module

This module provides GPU-accelerated 3D measurements for Cellpose nuclei masks.

Public API
----------
run_feature_extraction : Main batch processing entry point
process_timepoint : Single timepoint processing
gpu_label_reductions : GPU measurement kernel
RawReader : Raw image reader with normalization
MaskReader : Segmentation mask reader

Examples
--------
Batch processing via CLI:
    See scripts/measure_features.py

Programmatic usage:
    >>> from bfs2.features import RawReader, MaskReader, process_timepoint
    >>> raw_reader = RawReader("/data/raw", "T{t:03d}.tif", "none", 1.0, 99.0)
    >>> mask_reader = MaskReader("/data/masks", "mask_T{t:03d}.tif")
    >>> df = process_timepoint(
    ...     t=0,
    ...     raw_args=("/data/raw", "T{t:03d}.tif", "none", 1.0, 99.0),
    ...     mask_args=("/data/masks", "mask_T{t:03d}.tif"),
    ...     channels=[0],
    ...     gpu_metrics=['voxels', 'int_mean'],
    ...     gpu=True,
    ...     channel_threads=1,
    ...     gpu_sema=None,
    ...     free_gpu_between_tp=False
    ... )

Notes
-----
Refactored from original cp_measure_extract_async_memaware_gpu_only_v2.py
All algorithms preserved exactly for output compatibility.
"""

from typing import TYPE_CHECKING

# Lazy import mapping: attribute name -> (module, attribute)
_LAZY_IMPORTS = {
    "run_feature_extraction": (".batch_processor", "run_feature_extraction"),
    "gpu_label_reductions": (".gpu_measurements", "gpu_label_reductions"),
    "MaskReader": (".image_readers", "MaskReader"),
    "RawReader": (".image_readers", "RawReader"),
    "process_timepoint": (".measurement_pipeline", "process_timepoint"),
}

__all__ = [
    "run_feature_extraction",
    "gpu_label_reductions",
    "process_timepoint",
    "RawReader",
    "MaskReader",
]


def __getattr__(name: str):
    """Lazy import handler for module attributes."""
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        import importlib
        module = importlib.import_module(module_path, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Return list of available attributes for autocompletion."""
    return __all__


# Type checking imports for IDE support
if TYPE_CHECKING:
    from .batch_processor import run_feature_extraction
    from .gpu_measurements import gpu_label_reductions
    from .image_readers import MaskReader, RawReader
    from .measurement_pipeline import process_timepoint
