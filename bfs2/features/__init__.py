"""
BFS 2.0 Feature Extraction Module

This module provides GPU-accelerated 3D measurements for Cellpose nuclei masks,
with optional CellProfiler measurements via the cp_measure package.

Public API
----------
run_feature_extraction : Main batch processing entry point
process_timepoint : Single timepoint processing
gpu_label_reductions : GPU measurement kernel
RawReader : Raw image reader with normalization
MaskReader : Segmentation mask reader

CellProfiler Integration (optional, requires cp_measure package):
    CPMeasureConfig : Configuration for CellProfiler measurements
    run_cp_measurements : Run CellProfiler measurements on a single timepoint
    check_cp_measure_available : Check if cp_measure package is installed
    get_available_measurements : Get list of available CP measurements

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

import warnings
from typing import TYPE_CHECKING


def ignore_third_party_escape_warnings() -> None:
    """Silence the invalid-escape SyntaxWarnings emitted by cp_measure/mahotas.

    Both packages put reStructuredText escapes (``\\ ``, ``\\*``, ``\\|``) in
    plain, non-raw docstrings. Python 3.12+ reports those as SyntaxWarning
    while byte-compiling, so any run with a cold ``__pycache__`` interleaves a
    dozen upstream warnings with the CP measurement progress bar.

    Called at ``bfs2.features`` import time: every path into cp_measure imports
    a ``bfs2.features`` submodule first, so the filter is in place before the
    compile. ``append=True`` keeps a caller's own policy (e.g.
    ``-W error::SyntaxWarning``) ahead of ours, and makes repeat calls a no-op.
    """
    warnings.filterwarnings(
        "ignore",
        message=r"invalid escape sequence",
        category=SyntaxWarning,
        module=r".*[\\/](cp_measure|mahotas)[\\/].*",
        append=True,
    )


ignore_third_party_escape_warnings()

# Lazy import mapping: attribute name -> (module, attribute)
_LAZY_IMPORTS = {
    "run_feature_extraction": (".batch_processor", "run_feature_extraction"),
    "gpu_label_reductions": (".gpu_measurements", "gpu_label_reductions"),
    "MaskReader": (".image_readers", "MaskReader"),
    "RawReader": (".image_readers", "RawReader"),
    "process_timepoint": (".measurement_pipeline", "process_timepoint"),
    # CellProfiler integration
    "CPMeasureConfig": (".cp_measure_wrapper", "CPMeasureConfig"),
    "run_cp_measurements": (".cp_measure_wrapper", "run_cp_measurements"),
    "check_cp_measure_available": (".cp_measure_wrapper", "check_cp_measure_available"),
    "get_available_measurements": (".cp_measure_wrapper", "get_available_measurements"),
    "convert_cp_results_to_dataframe": (".cp_measure_wrapper", "convert_cp_results_to_dataframe"),
}

__all__ = [
    "run_feature_extraction",
    "gpu_label_reductions",
    "process_timepoint",
    "RawReader",
    "MaskReader",
    # CellProfiler integration
    "CPMeasureConfig",
    "run_cp_measurements",
    "check_cp_measure_available",
    "get_available_measurements",
    "convert_cp_results_to_dataframe",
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
    from .cp_measure_wrapper import (
        CPMeasureConfig,
        check_cp_measure_available,
        convert_cp_results_to_dataframe,
        get_available_measurements,
        run_cp_measurements,
    )
    from .gpu_measurements import gpu_label_reductions
    from .image_readers import MaskReader, RawReader
    from .measurement_pipeline import process_timepoint
