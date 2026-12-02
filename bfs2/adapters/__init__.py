"""
Adapters for bridging legacy BFS.py with new modular architecture.

This package provides compatibility layers between:
- CSV-based parameter dictionaries (legacy BFS.py)
- Typed request dataclasses (new bfs2 API)
"""

from __future__ import annotations

from .params_adapter import (
    params_to_classification_request,
    params_to_feature_request,
    params_to_pipeline_request,
    params_to_preprocess_request,
    params_to_profiling_request,
    params_to_segmentation_request,
    params_to_tracking_request,
    result_to_legacy_output,
    tracking_tuning_params_from_csv,
)

__all__ = [
    "params_to_preprocess_request",
    "params_to_segmentation_request",
    "params_to_tracking_request",
    "params_to_feature_request",
    "params_to_classification_request",
    "params_to_pipeline_request",
    "params_to_profiling_request",
    "result_to_legacy_output",
    "tracking_tuning_params_from_csv",
]
