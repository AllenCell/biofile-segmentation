"""
Preprocessing module for image denoising and normalization.

Provides wrappers for Cellpose 3 denoising and other preprocessing steps.
"""

from .denoise import (
    build_denoise_command,
    denoise_cp3,
    parse_channel_selection,
    parse_timepoint_range,
    run_denoise_subprocess,
)
from .orchestrator import run_preprocessing_pipeline

__all__ = [
    "denoise_cp3",
    "build_denoise_command",
    "parse_timepoint_range",
    "parse_channel_selection",
    "run_denoise_subprocess",
    "run_preprocessing_pipeline",
    "LabelFreePredictor",
    "LabelFreeSettings",
    "discover_models",
    "label_free_ui",
    "load_predictors",
    "run_label_free_step",
]


def __getattr__(name: str):
    """Lazy-import label-free symbols (requires torch/monai)."""
    _lf_names = {
        "LabelFreePredictor",
        "LabelFreeSettings",
        "discover_models",
        "label_free_ui",
        "load_predictors",
        "run_label_free_step",
    }
    if name in _lf_names:
        from . import label_free_prediction

        return getattr(label_free_prediction, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
