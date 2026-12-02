"""
CellProfiler Measurements Wrapper for BFS 2.0

This module provides a unified interface to the cp_measure package,
enabling CellProfiler-style morphological feature extraction.

Measurement Types:
- Type 1: 1 image + 1 mask (intensity, size/shape, texture, granularity)
- Type 2: 2 images + 1 mask (colocalization)
- Type 3: 2 masks (neighbors, overlap)
"""

from __future__ import annotations

import inspect
import logging
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class CPMeasurementError(RuntimeError):
    """One CellProfiler measurement raised, so its columns cannot be trusted.

    Every measurement used to sit in an ``except Exception`` that logged a warning and
    moved on. The failed measurement's columns were then absent for that timepoint,
    became NaN when the timepoints were concatenated, and the run reported success -- an
    out-of-memory error looked exactly like an object with no texture. Raising lets the
    caller record the failure and refuse to aggregate, the contract the fast GPU features
    already follow (``FeatureTaskFailure``).
    """

    def __init__(self, measurement: str, context: str | None, error: BaseException):
        self.measurement = measurement
        self.context = context
        where = f" [{context}]" if context else ""
        super().__init__(
            f"CellProfiler measurement '{measurement}' failed{where}: {type(error).__name__}: {error}. "
            f"Its columns would have been NaN for this timepoint while the run reported success. Fix the "
            f"cause (out of memory: lower feat_gpu_slots or enable fewer CP measurements per run), or "
            f"disable '{measurement}' and re-run."
        )


def _abort_if_fatal_cuda(exc: BaseException, *, context: str) -> None:
    """Abort the process if ``exc`` indicates an unrecoverable CUDA state.

    When a kernel performs an out-of-bounds access (``cudaErrorIllegalAddress``)
    or similar, CUDA marks the entire context as destroyed — every subsequent
    CUDA call will raise the same error, including ``cp.asarray`` for innocuous
    host arrays. The surrounding measurement loops historically caught every
    ``Exception`` and logged a warning, so the pipeline would churn through
    every remaining scene producing zero-feature rows while masking the real
    first failure.

    We exit with ``SystemExit`` — it inherits from ``BaseException`` so the
    broad ``except Exception`` blocks in the measurement try/except ladder
    won't swallow it, but ``finally`` cleanup still runs.
    """
    try:
        from cupy_backends.cuda.api.runtime import CUDARuntimeError
    except ImportError:
        return
    if not isinstance(exc, CUDARuntimeError):
        return
    msg = str(exc).lower()
    fatal_markers = (
        "illegal memory access",
        "cudaerrorillegaladdress",
        "context is destroyed",
        "launch failure",
        "cudaerrorlaunchfailure",
        "invalid device pointer",
    )
    if any(marker in msg for marker in fatal_markers):
        logger.critical(
            "Fatal CUDA error during %s: %s. Aborting — the CUDA context is "
            "corrupted and every subsequent call will fail with the same error.",
            context,
            exc,
            exc_info=True,
        )
        raise SystemExit(1) from exc


def _intensity_norm_scale(image: np.ndarray) -> float:
    """Return a dtype/range-aware divisor that maps ``image`` to ~[0, 1].

    cp_measure expects images in the 0-1 range. A fixed ``/65535.0`` only
    matches uint16 inputs: it crushes 8-bit data to <=0.004, and for float
    inputs (already-normalized or percentile-scaled) it is either a no-op-ish
    or a gross mis-scale that breaks magnitude-dependent features (texture,
    granularity, intensity thresholds).

    Rules:
    - Integer dtypes -> divide by the dtype's max (uint8->255, uint16->65535, ...).
    - Float dtypes already within [0, 1] -> divide by 1.0 (leave as-is).
    - Other float dtypes -> divide by the finite max so the peak maps to 1.0.

    A scale of 1.0 is returned for empty/all-nonfinite/non-positive data so the
    caller never divides by zero.
    """
    if np.issubdtype(image.dtype, np.integer):
        info = np.iinfo(image.dtype)
        return float(info.max) if info.max > 0 else 1.0

    # Floating point (or other) input: inspect the finite value range.
    finite = image[np.isfinite(image)]
    if finite.size == 0:
        return 1.0
    vmin = float(finite.min())
    vmax = float(finite.max())
    if vmin >= 0.0 and vmax <= 1.0:
        # Already normalized (e.g. reader-normalized or probability map).
        return 1.0
    return vmax if vmax > 0.0 else 1.0


# Check for cp_measure availability
try:
    from cp_measure.bulk import (
        get_core_measurements as _get_core_measurements,
    )
    from cp_measure.bulk import (
        get_correlation_measurements,
        get_multimask_measurements,
    )

    HAS_CP_MEASURE = True

    # Patch cp_measure's get_intensity to fix 3D bug
    # The bug: 'img' variable is only assigned for 2D inputs, causing UnboundLocalError for 3D
    # See: https://github.com/afermg/cp_measure/blob/main/src/cp_measure/core/measureobjectintensity.py
    def _patch_get_intensity() -> tuple[bool, str | None]:
        """
        Patch get_intensity to work with 3D images when needed.

        Strategy:
        1. Probe the currently installed function on a tiny 3D example.
        2. Only if the known UnboundLocalError appears, apply source patch.
        3. If source is unavailable (common in wheel/zip installs), avoid noisy warnings.

        Returns ``(patched, unusable_reason)``. ``unusable_reason`` is non-None
        only when the probe **proved** 3D intensity is broken and the patch
        could not be applied — the caller must then refuse to run 3D intensity
        rather than let every measurement raise into a broad handler and drop
        the intensity columns from the whole run.
        """
        from cp_measure.core import measureobjectintensity

        original_get_intensity = measureobjectintensity.get_intensity

        # Probe runtime behavior first. If this passes, no patch is required.
        probe_labels = np.zeros((1, 2, 2), dtype=np.int32)
        probe_labels[0, 0, 0] = 1
        probe_pixels = np.ones((1, 2, 2), dtype=np.float32)
        try:
            _ = original_get_intensity(probe_labels, probe_pixels)
            return True, None
        except UnboundLocalError as e:
            # Continue only for the specific historical bug.
            if "img" not in str(e):
                logger.warning(f"cp_measure get_intensity failed during probe: {e}")
                return False, f"cp_measure get_intensity raised UnboundLocalError on a 3D probe: {e}"
        except Exception:
            # Non-bug exceptions are not patch targets here.
            return True, None

        # Known bug detected: try source-based patch.
        try:
            original_source = inspect.getsource(original_get_intensity)

            buggy_pattern = """if pixels.ndim == 2:
        img = pixels.reshape(1, *pixels.shape)
        masked_image = img"""

            fixed_pattern = """if pixels.ndim == 2:
        img = pixels.reshape(1, *pixels.shape)
        masked_image = img
    else:
        img = pixels"""

            if buggy_pattern not in original_source:
                logger.warning("cp_measure get_intensity 3D bug detected but patch pattern was not found")
                return False, (
                    "the installed cp_measure's get_intensity no longer matches the source "
                    "pattern this patch rewrites, so the 3D fix could not be applied"
                )

            fixed_source = original_source.replace(buggy_pattern, fixed_pattern)
            module_globals = measureobjectintensity.__dict__.copy()
            exec(compile(fixed_source, "<patched>", "exec"), module_globals)
            measureobjectintensity.get_intensity = module_globals["get_intensity"]
            return True, None

        except OSError:
            # Source unavailable (e.g., zipped/compiled install).
            logger.info("cp_measure source unavailable; skipping source patch for get_intensity")
            return (
                False,
                "cp_measure's source is unavailable (zipped/compiled install), so the 3D fix cannot be applied",
            )
        except Exception as e:
            logger.warning(f"Failed to patch cp_measure get_intensity: {e}")
            return False, f"applying the 3D fix to cp_measure get_intensity failed: {e}"

    # Apply the patch
    _INTENSITY_PATCHED, _INTENSITY_PATCH_ERROR = _patch_get_intensity()

    def get_core_measurements():
        """Get core measurements with patched intensity function."""
        return _get_core_measurements()

except ImportError:
    HAS_CP_MEASURE = False
    get_core_measurements = None
    get_correlation_measurements = None
    get_multimask_measurements = None
    _INTENSITY_PATCHED = False
    _INTENSITY_PATCH_ERROR = None


# Package the GPU measurement functions are defined in. Used to tell "our GPU
# backend" from "cp_measure's CPU backend" without relying on callable identity.
_GPU_MEASUREMENT_PACKAGE = "bfs2.features.cp_measure_gpu"


def _check_intensity_patch_usable(intensity_func, mask) -> None:
    """Refuse to run 3D CPU intensity when the cp_measure 3D patch is missing.

    Without this the unpatched function raises ``UnboundLocalError`` on every
    object, the broad handler in :func:`run_measurements` logs one warning per
    timepoint, and the run finishes "successfully" with **no** intensity
    columns in any row — a result that looks like a configuration choice rather
    than a broken install. Fail with an actionable message instead.

    Only the CPU path is affected: ``cp_measure_gpu`` has its own
    implementation, so the guard keys on which backend produced the callable
    rather than trusting ``config.use_gpu`` (which stays True after the GPU
    import falls back to CPU).

    That check is by *defining module*, not by callable identity against
    ``measureobjectintensity.get_intensity``. cp_measure gives no guarantee
    that the dict from ``get_core_measurements()`` holds that same object —
    today it re-reads the module attribute, but a registry lookup or a
    sanitizing wrapper would break identity while still routing to the same
    broken 3D code. An identity test would then silently skip the guard, i.e.
    reintroduce exactly the defect it exists to prevent. The GPU
    implementations all live under ``bfs2.features.cp_measure_gpu``; anything
    else reaching here is a cp_measure CPU callable, and the import-time probe
    has already proved that backend cannot do 3D intensity.

    Raises ``SystemExit``, not ``Exception``, for the same reason
    :func:`_abort_if_fatal_cuda` does: every production path into
    :func:`run_cp_measurements` sits inside a broad ``except Exception`` —
    ``_process_timepoint_cp_unified`` wraps the whole timepoint
    (``batch_processor.py:1449-1794``) and the future-draining loop wraps
    ``future.result()`` — so an ``Exception`` here is downgraded to a
    per-timepoint warning and the run still finishes "successfully", except now
    with *every* CP column missing instead of only the intensity ones. The
    condition is deterministic and install-level (the probe already proved 3D
    intensity is broken and the patch could not be applied), so it recurs
    identically on every remaining timepoint: stop on the first one.
    """
    if _INTENSITY_PATCH_ERROR is None:
        return
    if getattr(mask, "ndim", 2) != 3:
        return  # the bug is 3D-only; 2D input still measures correctly
    if (getattr(intensity_func, "__module__", "") or "").startswith(_GPU_MEASUREMENT_PACKAGE):
        return  # our GPU implementation, which does not go through cp_measure at all
    message = (
        f"3D intensity measurements are unavailable: {_INTENSITY_PATCH_ERROR}. "
        f"Every intensity column would be missing from this run. Install a cp_measure "
        f"build whose get_intensity handles 3D input (or one still matching the patched "
        f"source), use the GPU measurement path, or disable intensity features "
        f"(enable_intensity=False) to run the remaining measurements."
    )
    logger.critical(message)
    raise SystemExit(message)


# ============================================================================
# MEASUREMENT DEFINITIONS
# ============================================================================

# Core measurements (Type 1: 1 image + 1 mask)
CORE_MEASUREMENTS = {
    "intensity": {
        "name": "Intensity",
        "description": "Intensity statistics (mean, std, min, max, integrated, edge, quartiles)",
        "type": 1,
        "requires_image": True,
        "requires_mask": True,
        "parameters": {},
    },
    "sizeshape": {
        "name": "Size & Shape",
        "description": "Morphological measurements (area, perimeter, eccentricity, solidity, etc.)",
        "type": 1,
        "requires_image": True,
        "requires_mask": True,
        "parameters": {
            "calculate_advanced": {
                "type": "bool",
                "default": True,
                "description": "Calculate advanced moment-based features",
            },
            "new_features": {
                "type": "bool",
                "default": True,
                "description": "Include features not in CellProfiler 4",
            },
        },
    },
    "texture": {
        "name": "Texture (Haralick)",
        "description": "Haralick texture features from co-occurrence matrix",
        "type": 1,
        "requires_image": True,
        "requires_mask": True,
        "parameters": {
            "scale": {
                "type": "int",
                "default": 3,
                "min": 1,
                "max": 20,
                "description": "Distance scale for texture (pixels)",
            },
            "gray_levels": {
                "type": "int",
                "default": 256,
                "min": 2,
                "max": 256,
                "description": "Gray level quantization",
            },
        },
    },
    "granularity": {
        "name": "Granularity",
        "description": "Granular spectrum for texture size distribution",
        "type": 1,
        "requires_image": True,
        "requires_mask": True,
        "parameters": {
            "subsample_size": {
                "type": "float",
                "default": 0.25,
                "min": 0.1,
                "max": 1.0,
                "description": "Subsampling factor",
            },
            "image_sample_size": {
                "type": "float",
                "default": 0.25,
                "min": 0.1,
                "max": 1.0,
                "description": "Background subsampling",
            },
            "element_size": {
                "type": "int",
                "default": 10,
                "min": 1,
                "max": 50,
                "description": "Structuring element radius",
            },
            "granular_spectrum_length": {
                "type": "int",
                "default": 16,
                "min": 1,
                "max": 64,
                "description": "Number of granularity bins",
            },
        },
    },
    "radial_distribution": {
        "name": "Radial Distribution",
        "description": "Intensity distribution in radial bins from center",
        "type": 1,
        "requires_image": True,
        "requires_mask": True,
        "parameters": {
            "scaled": {
                "type": "bool",
                "default": True,
                "description": "Scale bins to object size",
            },
            "bin_count": {
                "type": "int",
                "default": 4,
                "min": 2,
                "max": 20,
                "description": "Number of radial bins",
            },
            "maximum_radius": {
                "type": "int",
                "default": 100,
                "min": 10,
                "max": 500,
                "description": "Max radius for unscaled mode",
            },
        },
    },
    "radial_zernikes": {
        "name": "Radial Zernike Moments",
        "description": "Zernike polynomial descriptors of intensity distribution",
        "type": 1,
        "requires_image": True,
        "requires_mask": True,
        "parameters": {
            "zernike_degree": {
                "type": "int",
                "default": 9,
                "min": 1,
                "max": 20,
                "description": "Maximum Zernike degree",
            },
        },
    },
    "zernike": {
        "name": "Zernike Shape",
        "description": "Zernike polynomial descriptors of object shape",
        "type": 1,
        "requires_image": True,
        "requires_mask": True,
        "parameters": {
            "zernike_numbers": {
                "type": "int",
                "default": 9,
                "min": 1,
                "max": 20,
                "description": "Maximum Zernike order",
            },
        },
    },
    "ferret": {
        "name": "Feret Diameter",
        "description": "Min/max Feret diameters via convex hull",
        "type": 1,
        "requires_image": True,
        "requires_mask": True,
        "parameters": {},
    },
}

# Colocalization measurements (Type 2: 2 images + 1 mask)
COLOCALIZATION_MEASUREMENTS = {
    "pearson": {
        "name": "Pearson Correlation",
        "description": "Pearson correlation coefficient between channels",
        "type": 2,
        "requires_image": True,
        "requires_second_image": True,
        "requires_mask": True,
        "parameters": {},
    },
    "manders_fold": {
        "name": "Manders Coefficients",
        "description": "Manders colocalization coefficients M1/M2",
        "type": 2,
        "requires_image": True,
        "requires_second_image": True,
        "requires_mask": True,
        "parameters": {
            "thr": {
                "type": "int",
                "default": 15,
                "min": 0,
                "max": 100,
                "description": "Threshold percentile",
            },
        },
    },
    "costes": {
        "name": "Costes Correlation",
        "description": "Costes automatic threshold correlation",
        "type": 2,
        "requires_image": True,
        "requires_second_image": True,
        "requires_mask": True,
        "parameters": {
            "thr": {
                "type": "int",
                "default": 15,
                "min": 0,
                "max": 100,
                "description": "Threshold percentile",
            },
        },
    },
    "rwc": {
        "name": "Rank Weighted Colocalization",
        "description": "RWC with intensity-based weighting",
        "type": 2,
        "requires_image": True,
        "requires_second_image": True,
        "requires_mask": True,
        "parameters": {
            "thr": {
                "type": "int",
                "default": 15,
                "min": 0,
                "max": 100,
                "description": "Threshold percentile",
            },
        },
    },
}

# Multi-mask measurements (Type 3: 2 masks)
MULTIMASK_MEASUREMENTS = {
    "overlap": {
        "name": "Object Overlap",
        "description": "Overlap metrics between two mask sets",
        "type": 3,
        "requires_mask": True,
        "requires_second_mask": True,
        "parameters": {},
    },
    "neighbors": {
        "name": "Object Neighbors",
        "description": "Neighbor relationships between objects",
        "type": 3,
        "requires_mask": True,
        "requires_second_mask": True,
        "parameters": {},
    },
}


@dataclass
class CPMeasureConfig:
    """
    Configuration for CellProfiler measurements.

    This dataclass holds all configuration for cp_measure feature extraction,
    including which measurements to run and their parameters.
    """

    # Enable/disable measurement categories
    enable_intensity: bool = False
    enable_sizeshape: bool = False
    enable_texture: bool = False
    enable_granularity: bool = False
    enable_radial_distribution: bool = False
    enable_radial_zernikes: bool = False
    enable_zernike: bool = False
    enable_ferret: bool = False

    # Colocalization
    enable_pearson: bool = False
    enable_manders: bool = False
    enable_costes: bool = False
    enable_rwc: bool = False
    enable_coloc_overlap: bool = False

    # Multi-mask
    enable_overlap: bool = False
    enable_neighbors: bool = False

    # Channel configuration
    intensity_channel: int = 0
    second_channel: int = 1  # For colocalization

    # Mask configuration
    primary_mask: str = "tracked"  # 'tracked', 'nuclei', 'cytoplasm'
    secondary_mask: str = "cytoplasm"  # For multi-mask measurements

    # Texture parameters - supports multiple scales (e.g., "2,3,4,5" or [2,3,4,5])
    texture_scales: str | list[int] = "3"
    texture_gray_levels: int = 256

    @property
    def texture_scale_list(self) -> list[int]:
        """Parse texture_scales into list of integers."""
        if isinstance(self.texture_scales, list):
            return self.texture_scales
        if isinstance(self.texture_scales, int):
            return [self.texture_scales]
        # Parse comma-separated string
        return [int(s.strip()) for s in str(self.texture_scales).split(",") if s.strip()]

    # Granularity parameters
    granularity_subsample: float = 0.25
    granularity_image_sample: float = 0.25
    granularity_element_size: int = 10
    granularity_spectrum_length: int = 16

    # Radial parameters
    radial_scaled: bool = True
    radial_bin_count: int = 4
    radial_max_radius: int = 100

    # Zernike parameters
    zernike_degree: int = 9
    zernike_3d_mode: str = "projections"  # "projections" or "full3d"

    # Colocalization parameters
    coloc_threshold: int = 15

    # Size/shape parameters
    sizeshape_advanced: bool = True
    sizeshape_new_features: bool = True
    # Emit the 192 moment/inertia features the CPU path always returns, so a GPU
    # run and a CPU fallback produce the SAME columns (#654).
    sizeshape_moments: bool = False

    # Physical calibration (for 3D surface area)
    spacing: tuple[float, float, float] | None = None

    # Neighbor parameters
    neighbor_distance_method: str = "adjacent"  # "adjacent", "expand", or "within"
    neighbor_expand_distance: int = 0  # Expansion distance (pixels) for "expand" method

    # GPU acceleration
    use_gpu: bool = False  # Use GPU-accelerated cp_measure (requires CuPy)

    # Instrumentation
    timing_logs: bool = False  # Emit per-stage timing logs to stderr

    def get_enabled_measurements(self) -> list[str]:
        """Return list of enabled measurement names."""
        enabled = []
        if self.enable_intensity:
            enabled.append("intensity")
        if self.enable_sizeshape:
            enabled.append("sizeshape")
        if self.enable_texture:
            enabled.append("texture")
        if self.enable_granularity:
            enabled.append("granularity")
        if self.enable_radial_distribution:
            enabled.append("radial_distribution")
        if self.enable_radial_zernikes:
            enabled.append("radial_zernikes")
        if self.enable_zernike:
            enabled.append("zernike")
        if self.enable_ferret:
            enabled.append("ferret")
        if self.enable_pearson:
            enabled.append("pearson")
        if self.enable_manders:
            enabled.append("manders_fold")
        if self.enable_costes:
            enabled.append("costes")
        if self.enable_rwc:
            enabled.append("rwc")
        if self.enable_coloc_overlap:
            enabled.append("coloc_overlap")
        if self.enable_overlap:
            enabled.append("overlap")
        if self.enable_neighbors:
            enabled.append("neighbors")
        return enabled

    def any_enabled(self) -> bool:
        """Check if any CellProfiler measurement is enabled."""
        return len(self.get_enabled_measurements()) > 0

    def colocalization_enabled(self) -> bool:
        """Check if any two-channel colocalization measurement is enabled."""
        return (
            self.enable_pearson
            or self.enable_manders
            or self.enable_costes
            or self.enable_rwc
            or self.enable_coloc_overlap
        )

    def optimize_for_3d(self, ndim: int) -> CPMeasureConfig:
        """Return a copy with reduced texture gray levels for 3D images.

        GLCM cost scales as O(gray_levels^2). For 3D volumes the number of
        voxel pairs per label is already large, so 64 gray levels (4K GLCM
        cells) is sufficient vs 256 (65K cells).
        """
        if ndim < 3 or self.texture_gray_levels <= 64:
            return self
        from dataclasses import replace

        return replace(self, texture_gray_levels=64)

    def make_image_only_variant(self) -> CPMeasureConfig:
        """Return a copy with mask-only measurements disabled.

        Used when processing 2nd+ channel of the same mask: the first
        channel already produced sizeshape, neighbors, overlap, zernike,
        and ferret results which are mask-only (identical across channels).
        """
        from dataclasses import replace

        return replace(
            self,
            enable_sizeshape=False,
            enable_neighbors=False,
            enable_overlap=False,
            enable_zernike=False,
            enable_ferret=False,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "enable_intensity": self.enable_intensity,
            "enable_sizeshape": self.enable_sizeshape,
            "enable_texture": self.enable_texture,
            "enable_granularity": self.enable_granularity,
            "enable_radial_distribution": self.enable_radial_distribution,
            "enable_radial_zernikes": self.enable_radial_zernikes,
            "enable_zernike": self.enable_zernike,
            "enable_ferret": self.enable_ferret,
            "enable_pearson": self.enable_pearson,
            "enable_manders": self.enable_manders,
            "enable_costes": self.enable_costes,
            "enable_rwc": self.enable_rwc,
            "enable_coloc_overlap": self.enable_coloc_overlap,
            "enable_overlap": self.enable_overlap,
            "enable_neighbors": self.enable_neighbors,
            "intensity_channel": self.intensity_channel,
            "second_channel": self.second_channel,
            "primary_mask": self.primary_mask,
            "secondary_mask": self.secondary_mask,
            "texture_scales": self.texture_scales,
            "texture_gray_levels": self.texture_gray_levels,
            "granularity_subsample": self.granularity_subsample,
            "granularity_image_sample": self.granularity_image_sample,
            "granularity_element_size": self.granularity_element_size,
            "granularity_spectrum_length": self.granularity_spectrum_length,
            "radial_scaled": self.radial_scaled,
            "radial_bin_count": self.radial_bin_count,
            "radial_max_radius": self.radial_max_radius,
            "zernike_degree": self.zernike_degree,
            "zernike_3d_mode": self.zernike_3d_mode,
            "coloc_threshold": self.coloc_threshold,
            "sizeshape_advanced": self.sizeshape_advanced,
            "sizeshape_new_features": self.sizeshape_new_features,
            "sizeshape_moments": self.sizeshape_moments,
            "use_gpu": self.use_gpu,
            "timing_logs": self.timing_logs,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CPMeasureConfig:
        """Create from dictionary."""
        return cls(**{k: v for k, v in d.items() if hasattr(cls, k)})

    @classmethod
    def from_params(cls, params: dict[str, str], get_param_func) -> CPMeasureConfig:
        """
        Create config from BFS parameter dictionary.

        Parameters
        ----------
        params : dict[str, str]
            Parameter dictionary from BFS
        get_param_func : callable
            Function to get parameter values (handles defaults)

        Notes
        -----
        Uses the shared feat_channels and feat_compartments parameters:
        - Primary channel: first channel in feat_channels
        - Secondary channel: second channel in feat_channels (for colocalization)
        - Primary mask: first compartment in feat_compartments
        - Secondary mask: second compartment in feat_compartments (for multi-mask)
        """
        # Parse channels from shared feat_channels parameter (e.g., "0" or "0,1")
        channels_str = str(get_param_func(params, "feat_channels", "0"))
        channels = [int(c.strip()) for c in channels_str.split(",") if c.strip()]
        primary_channel = channels[0] if channels else 0
        secondary_channel = channels[1] if len(channels) > 1 else (primary_channel + 1)

        # Parse compartments from shared feat_compartments parameter (e.g., "nuclei" or "nuclei,cytoplasm")
        compartments_str = str(get_param_func(params, "feat_compartments", "nuclei"))
        compartments = [c.strip() for c in compartments_str.split(",") if c.strip()]
        # Map compartment names to mask types
        primary_mask = compartments[0] if compartments else "nuclei"
        if primary_mask == "nuclei":
            primary_mask = "tracked"  # nuclei uses tracked masks
        secondary_mask = compartments[1] if len(compartments) > 1 else "cytoplasm"

        # Check if GPU should be used for cp_measure (separate from feat_require_gpu)
        # Default to True - GPU acceleration is enabled by default
        use_gpu = str(get_param_func(params, "cp_use_gpu", "True")) == "True"

        return cls(
            enable_intensity=str(get_param_func(params, "cp_enable_intensity", "False")) == "True",
            enable_sizeshape=str(get_param_func(params, "cp_enable_sizeshape", "False")) == "True",
            enable_texture=str(get_param_func(params, "cp_enable_texture", "False")) == "True",
            enable_granularity=str(get_param_func(params, "cp_enable_granularity", "False")) == "True",
            enable_radial_distribution=str(get_param_func(params, "cp_enable_radial_distribution", "False")) == "True",
            enable_radial_zernikes=str(get_param_func(params, "cp_enable_radial_zernikes", "False")) == "True",
            enable_zernike=str(get_param_func(params, "cp_enable_zernike", "False")) == "True",
            enable_ferret=str(get_param_func(params, "cp_enable_ferret", "False")) == "True",
            enable_pearson=str(get_param_func(params, "cp_enable_pearson", "False")) == "True",
            enable_manders=str(get_param_func(params, "cp_enable_manders", "False")) == "True",
            enable_costes=str(get_param_func(params, "cp_enable_costes", "False")) == "True",
            enable_rwc=str(get_param_func(params, "cp_enable_rwc", "False")) == "True",
            enable_coloc_overlap=str(get_param_func(params, "cp_enable_coloc_overlap", "False")) == "True",
            enable_overlap=str(get_param_func(params, "cp_enable_overlap", "False")) == "True",
            enable_neighbors=str(get_param_func(params, "cp_enable_neighbors", "False")) == "True",
            intensity_channel=primary_channel,
            second_channel=secondary_channel,
            primary_mask=primary_mask,
            secondary_mask=secondary_mask,
            texture_scales=str(get_param_func(params, "cp_texture_scales", "3")),
            texture_gray_levels=int(get_param_func(params, "cp_texture_gray_levels", 256)),
            granularity_subsample=float(get_param_func(params, "cp_granularity_subsample", 0.25)),
            granularity_image_sample=float(get_param_func(params, "cp_granularity_image_sample", 0.25)),
            granularity_element_size=int(get_param_func(params, "cp_granularity_element_size", 10)),
            granularity_spectrum_length=int(get_param_func(params, "cp_granularity_spectrum_length", 16)),
            radial_scaled=str(get_param_func(params, "cp_radial_scaled", "True")) == "True",
            radial_bin_count=int(get_param_func(params, "cp_radial_bin_count", 4)),
            radial_max_radius=int(get_param_func(params, "cp_radial_max_radius", 100)),
            zernike_degree=int(get_param_func(params, "cp_zernike_degree", 9)),
            zernike_3d_mode=str(get_param_func(params, "cp_zernike_3d_mode", "projections")),
            coloc_threshold=int(get_param_func(params, "cp_coloc_threshold", 15)),
            sizeshape_advanced=str(get_param_func(params, "cp_sizeshape_advanced", "True")) == "True",
            sizeshape_new_features=str(get_param_func(params, "cp_sizeshape_new_features", "True")) == "True",
            sizeshape_moments=str(get_param_func(params, "cp_enable_sizeshape_moments", "False")) == "True",
            spacing=(
                float(get_param_func(params, "voxel_z_um", None) or 0),
                float(get_param_func(params, "voxel_xy_um", None) or 0),
                float(get_param_func(params, "voxel_xy_um", None) or 0),
            ),
            use_gpu=use_gpu,
            timing_logs=str(get_param_func(params, "cp_timing_logs", "True")) == "True",
        )


def get_available_measurements() -> dict[str, dict[str, Any]]:
    """
    Get all available measurements with their metadata.

    Returns
    -------
    dict[str, dict[str, Any]]
        Dictionary of measurement definitions
    """
    all_measurements = {}
    all_measurements.update(CORE_MEASUREMENTS)
    all_measurements.update(COLOCALIZATION_MEASUREMENTS)
    all_measurements.update(MULTIMASK_MEASUREMENTS)
    return all_measurements


def check_cp_measure_available() -> bool:
    """Check if cp_measure package is installed."""
    return HAS_CP_MEASURE


def check_cp_measure_gpu_available() -> bool:
    """Check if GPU-accelerated cp_measure is available."""
    try:
        from .cp_measure_gpu import GPU_AVAILABLE

        return GPU_AVAILABLE
    except ImportError:
        return False


class GPUDataContext:
    """
    Context manager for sharing GPU data across multiple measurements.

    This optimization prevents redundant CPU→GPU transfers when running
    multiple measurement types on the same mask and image. The data is
    transferred once on entry and freed on exit.

    Usage
    -----
    >>> with GPUDataContext(mask, image) as ctx:
    ...     intensity = get_intensity(ctx.mask_gpu, ctx.image_gpu)
    ...     sizeshape = get_sizeshape(ctx.mask_gpu, ctx.image_gpu)
    ...     # All measurements share the same GPU arrays

    Parameters
    ----------
    mask : np.ndarray
        Label mask array
    image : np.ndarray
        Intensity image array
    second_image : np.ndarray, optional
        Second image for colocalization measurements
    use_gpu : bool, default True
        Whether to actually use GPU (False = pass-through mode)

    Attributes
    ----------
    mask_gpu : cupy.ndarray or np.ndarray
        Mask on GPU (or CPU if GPU unavailable)
    image_gpu : cupy.ndarray or np.ndarray
        Image on GPU (or CPU if GPU unavailable)
    second_image_gpu : cupy.ndarray or np.ndarray or None
        Second image on GPU if provided
    """

    def __init__(
        self,
        mask: np.ndarray,
        image: np.ndarray,
        second_image: np.ndarray | None = None,
        use_gpu: bool = True,
    ):
        self.mask_cpu = mask
        self.image_cpu = image
        self.second_image_cpu = second_image
        self.use_gpu = use_gpu and check_cp_measure_gpu_available()

        self.mask_gpu = None
        self.image_gpu = None
        self.second_image_gpu = None
        self._cp = None

    def __enter__(self):
        if self.use_gpu:
            try:
                import cupy as cp

                self._cp = cp

                # Single transfer to GPU
                self.mask_gpu = cp.asarray(self.mask_cpu)
                self.image_gpu = cp.asarray(self.image_cpu)
                if self.second_image_cpu is not None:
                    self.second_image_gpu = cp.asarray(self.second_image_cpu)
            except Exception:
                # Fallback to CPU on any GPU error
                self.use_gpu = False
                self.mask_gpu = self.mask_cpu
                self.image_gpu = self.image_cpu
                self.second_image_gpu = self.second_image_cpu
        else:
            # Pass-through mode (no GPU)
            self.mask_gpu = self.mask_cpu
            self.image_gpu = self.image_cpu
            self.second_image_gpu = self.second_image_cpu

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Free GPU memory
        if self.use_gpu and self._cp is not None:
            try:
                del self.mask_gpu
                del self.image_gpu
                if self.second_image_gpu is not None:
                    del self.second_image_gpu

                # Free GPU memory pool blocks
                mempool = self._cp.get_default_memory_pool()
                pinned_mempool = self._cp.get_default_pinned_memory_pool()
                mempool.free_all_blocks()
                pinned_mempool.free_all_blocks()
            except Exception:
                pass  # Ignore cleanup errors

        return False  # Don't suppress exceptions


@dataclass
class CPMaskPrep:
    """A mask relabelled once, for every CP measurement of one compartment at one timepoint.

    ``relabeled`` holds labels ``1..N`` in ascending original-label order (int32, what the
    measurement functions expect); ``inverse_map[i]`` is the original label of ``i``
    (``inverse_map[0] = 0``), int64 so ids at or above 2**31 survive; ``relabeled_gpu`` is
    the device copy when the GPU relabel ran.
    """

    relabeled: np.ndarray
    inverse_map: np.ndarray
    relabeled_gpu: Any = None


def prepare_cp_mask(mask: np.ndarray, use_gpu: bool) -> CPMaskPrep:
    """Relabel ``mask`` to sequential ids (GPU first when ``use_gpu``, CPU on failure).

    The mask is relabelled in its own dtype. It used to be cast to int32 first, which
    wrapped ids at or above 2**31 to negative values: the GPU relabel then treated those
    objects as background and they vanished from every CP column.
    """
    from skimage.segmentation import relabel_sequential

    if not np.issubdtype(mask.dtype, np.integer):
        mask = mask.astype(np.int32)
    if use_gpu:
        try:
            import cupy as _cp_relabel

            mask_gpu = _cp_relabel.asarray(mask)
            unique_labels = _cp_relabel.unique(mask_gpu)
            # Exclude background (0) so real labels start at sequential 1,
            # matching the CPU relabel_sequential contract used downstream.
            unique_labels = unique_labels[unique_labels > 0]
            unique_labels_cpu = unique_labels.get()
            # Compact relabel via searchsorted — avoids a dense forward_map of
            # size max(sparse_label_ids)+1 when track IDs are large but sparse.
            relabeled_gpu = _cp_relabel.zeros(mask_gpu.shape, dtype=_cp_relabel.int32)
            fg = mask_gpu > 0
            if bool(fg.any()):
                relabeled_gpu[fg] = _cp_relabel.searchsorted(unique_labels, mask_gpu[fg]) + 1
            del mask_gpu, unique_labels, fg  # pragma: no cover
            inverse_map = np.concatenate((np.zeros(1, dtype=np.int64), unique_labels_cpu.astype(np.int64)))
            return CPMaskPrep(relabeled_gpu.get(), inverse_map, relabeled_gpu)
        except Exception as e:
            _abort_if_fatal_cuda(e, context="relabel_mask")
            # Fall back to the CPU relabel below.
    relabeled, _forward_map, inverse_map_cpu = relabel_sequential(mask)
    return CPMaskPrep(relabeled.astype(np.int32, copy=False), np.asarray(inverse_map_cpu).astype(np.int64))


def normalize_cp_image(image: np.ndarray) -> np.ndarray:
    """The float32 image in ~[0, 1] that cp_measure expects (see ``_intensity_norm_scale``)."""
    return image.astype(np.float32) / _intensity_norm_scale(image)


def cp_intensity_scale(image: np.ndarray) -> int:
    """cp_measure's ``infer_scale``: 255 for 8-bit, 65535 for 16-bit, 1 for a float image."""
    from cp_measure.core.measurecolocalization import infer_scale

    return infer_scale(image)


def remap_neighbor_label_ids(id_strings: list[str], inverse_map: np.ndarray) -> list[str]:
    """Rewrite comma-joined sequential neighbour ids as original labels, dropping 0s.

    One parse of every id at once instead of a Python ``int()``/``str()`` per id per
    object; the order within each string (ascending sequential id, hence ascending
    original label) is kept.
    """
    n = len(id_strings)
    out = [""] * n
    lengths = np.fromiter((s.count(",") + 1 if s else 0 for s in id_strings), dtype=np.int64, count=n)
    if not lengths.any():
        return out
    ids = np.array(",".join(s for s in id_strings if s).split(","), dtype=np.int64)
    owner = np.repeat(np.arange(n, dtype=np.int64), lengths)
    keep = ids > 0
    text = np.asarray(inverse_map)[ids[keep]].astype(np.int64).astype(str)
    counts = np.bincount(owner[keep], minlength=n)
    bounds = np.concatenate(([0], np.cumsum(counts)))
    for i in np.flatnonzero(counts):
        out[i] = ",".join(text[bounds[i] : bounds[i + 1]])
    return out


def run_cp_measurements(
    mask: np.ndarray,
    image: np.ndarray,
    config: CPMeasureConfig,
    second_image: np.ndarray | None = None,
    second_mask: np.ndarray | None = None,
    timing_context: str | None = None,
    gpu_device: int | None = None,
    *,
    mask_prep: CPMaskPrep | None = None,
    second_mask_prep: CPMaskPrep | None = None,
    image_norm: np.ndarray | None = None,
    second_image_norm: np.ndarray | None = None,
    image_scale: int | None = None,
) -> dict[str, Any]:
    """
    Run CellProfiler measurements on a single timepoint.

    Parameters
    ----------
    mask : np.ndarray
        Primary labeled mask (2D or 3D)
    image : np.ndarray
        Primary intensity image
    config : CPMeasureConfig
        Measurement configuration
    second_image : np.ndarray | None
        Second channel for colocalization
    second_mask : np.ndarray | None
        Second mask for multi-mask measurements
    timing_context : str | None
        Optional context string (e.g., timepoint/channel/mask) for timing log labels.
    mask_prep, second_mask_prep : CPMaskPrep | None
        Relabelled masks from :func:`prepare_cp_mask`, so a caller measuring several
        channels of one compartment relabels it once instead of once per call.
    image_norm, second_image_norm : np.ndarray | None
        ``normalize_cp_image`` of ``image`` / ``second_image``, for the same reason.
    image_scale : int | None
        :func:`cp_intensity_scale` of the source of ``image`` (Costes searches in its
        steps). Defaults to the scale of ``image``, so pass it with ``image_norm``.

    Returns
    -------
    dict[str, Any]
        Dictionary mapping feature names to per-object arrays

    Notes
    -----
    cp_measure requires:
    - Image normalized to 0-1 range (float)
    - Mask with sequential integer labels (1,2,3...) - use relabel_sequential if needed
    """
    if not HAS_CP_MEASURE:
        raise ImportError("cp_measure package not installed. Install with: pip install cp_measure")

    # Pin CuPy to the assigned device before any GPU allocations
    if gpu_device is not None:
        from bfs2.utils.gpu_scheduler import set_gpu_device

        set_gpu_device(gpu_device)

    results: dict[str, Any] = {}

    timing_enabled = bool(getattr(config, "timing_logs", False))
    timing_prefix = f" [{timing_context}]" if timing_context else ""

    def _log_timing(stage: str, started_at: float) -> None:
        if timing_enabled:
            sys.stderr.write(f"[timing] CP{timing_prefix} {stage}: {time.perf_counter() - started_at:.4f}s\n")

    t_total = time.perf_counter()

    t0 = time.perf_counter()
    # Defensive check: ensure inputs are numpy arrays (not tuples/lists)
    # tifffile.imread can return lists for multi-series TIFFs
    if not isinstance(mask, np.ndarray):
        logger.warning(f"run_cp_measurements: mask is {type(mask).__name__}, converting to ndarray")
        mask = np.asarray(mask)
    if not isinstance(image, np.ndarray):
        logger.warning(f"run_cp_measurements: image is {type(image).__name__}, converting to ndarray")
        image = np.asarray(image)

    # Fix dtype=object arrays from heterogeneous list/tuple conversion
    if mask.dtype == object:
        mask = np.asarray(mask, dtype=np.int32)
    if image.dtype == object:
        image = np.asarray(image, dtype=np.float32)
    _log_timing("prepare_inputs", t0)

    t0 = time.perf_counter()
    # Auto-reduce texture gray levels for 3D volumes (GLCM cost is O(levels^2))
    config = config.optimize_for_3d(image.ndim)

    # Normalize image to 0-1 range as required by cp_measure.
    # Use a dtype/range-aware divisor instead of a fixed /65535: uint16 still
    # maps via 65535, but 8-bit (255), float [0,1] (1.0), and other float
    # ranges (finite max) are handled correctly so magnitude-dependent
    # features (texture/granularity/intensity) are not silently mis-scaled.
    if image_norm is None:
        image_norm = normalize_cp_image(image)

    # Normalize second image if provided (independent dtype/range-aware scale)
    if second_image is not None and second_image_norm is None:
        second_image_norm = normalize_cp_image(second_image)
    if image_scale is None:
        image_scale = cp_intensity_scale(image)
    _log_timing("normalize_images", t0)

    t0 = time.perf_counter()
    # Relabel mask to have sequential labels (required by cp_measure)
    # Use GPU relabeling when available for large masks, CPU fallback otherwise.
    if mask_prep is None:
        mask_prep = prepare_cp_mask(mask, use_gpu=config.use_gpu)
    mask_relabeled = mask_prep.relabeled
    mask_relabeled_gpu = mask_prep.relabeled_gpu
    inverse_map = mask_prep.inverse_map
    _use_gpu_relabel = mask_relabeled_gpu is not None

    # Store inverse_map in results so convert_cp_results_to_dataframe can use it
    results["__inverse_label_map__"] = inverse_map

    # Relabel second mask if provided
    second_inverse_map = None
    second_mask_relabeled = None
    second_mask_relabeled_gpu = None
    if second_mask is not None:
        if second_mask_prep is None:
            second_mask_prep = (
                mask_prep if second_mask is mask else prepare_cp_mask(second_mask, use_gpu=_use_gpu_relabel)
            )
        second_mask_relabeled = second_mask_prep.relabeled
        second_mask_relabeled_gpu = second_mask_prep.relabeled_gpu
        second_inverse_map = second_mask_prep.inverse_map
    _log_timing("relabel_masks", t0)

    t0 = time.perf_counter()
    # Get measurement functions (GPU or CPU based on config)
    if config.use_gpu:
        try:
            from .cp_measure_gpu.bulk import (
                get_core_measurements_gpu,
                get_correlation_measurements_gpu,
                get_multimask_measurements_gpu,
            )

            core_funcs = get_core_measurements_gpu(use_gpu=True)
            coloc_funcs = get_correlation_measurements_gpu(use_gpu=True)
            multi_funcs = get_multimask_measurements_gpu(use_gpu=True)
        except ImportError:
            # Fall back to CPU if GPU module not available
            core_funcs = get_core_measurements()
            coloc_funcs = get_correlation_measurements()
            multi_funcs = get_multimask_measurements()
    else:
        core_funcs = get_core_measurements()
        coloc_funcs = get_correlation_measurements()
        multi_funcs = get_multimask_measurements()
    if config.enable_coloc_overlap and "coloc_overlap" not in coloc_funcs:
        # cp_measure's bulk registry leaves its overlap coefficient out (and its
        # function raises on an object that is all zero in one channel).
        from functools import partial

        from .cp_measure_gpu.measurecolocalization import get_correlation_overlap_gpu

        coloc_funcs = {**coloc_funcs, "coloc_overlap": partial(get_correlation_overlap_gpu, use_gpu=False)}
    _log_timing("resolve_measurement_functions", t0)

    t0 = time.perf_counter()
    # Pre-transfer to GPU once (shared across all measurements)
    # Each GPU measurement function's internal to_gpu() call becomes a no-op
    # since the arrays already have __cuda_array_interface__
    second_image_gpu = second_image_norm
    second_mask_gpu = second_mask_relabeled
    _gpu_arrays_active = False
    if config.use_gpu and check_cp_measure_gpu_available():
        try:
            import cupy as _cp

            # Return cached free blocks to the driver before the large
            # per-timepoint transfer. CuPy free blocks are stream-bound, so a
            # block freed by a prior timepoint (or a different CP worker thread)
            # is not reusable here and would otherwise force a fresh device
            # allocation and OOM on large volumes.
            _cp.get_default_memory_pool().free_all_blocks()  # pragma: no cover
            if mask_relabeled_gpu is not None:
                mask_gpu = mask_relabeled_gpu
            else:
                mask_gpu = _cp.asarray(mask_relabeled)
            image_gpu = _cp.asarray(image_norm)
            if second_image_norm is not None:
                second_image_gpu = _cp.asarray(second_image_norm)
            if second_mask_relabeled_gpu is not None:
                second_mask_gpu = second_mask_relabeled_gpu
            elif second_mask_relabeled is not None:
                second_mask_gpu = _cp.asarray(second_mask_relabeled)
            _gpu_arrays_active = True
        except Exception as e:
            _abort_if_fatal_cuda(e, context="gpu_transfer")
            mask_gpu = mask_relabeled
            image_gpu = image_norm
            second_image_gpu = second_image_norm
            second_mask_gpu = second_mask_relabeled
    else:
        mask_gpu = mask_relabeled
        image_gpu = image_norm
    _log_timing("transfer_to_gpu", t0)

    # GPU memory debug helper
    def _log_gpu_mem(label: str):  # pragma: no cover
        try:
            import cupy as _cp_mem

            pool = _cp_mem.get_default_memory_pool()
            used_gb = pool.used_bytes() / (1024**3)
            total_gb = pool.total_bytes() / (1024**3)
            free_blocks = pool.n_free_blocks()
            sys.stderr.write(
                f"[gpu-mem] {label}: used={used_gb:.2f}GB, pool={total_gb:.2f}GB, free_blocks={free_blocks}\n"
            )
        except Exception:
            pass

    if config.use_gpu:  # pragma: no cover
        _log_gpu_mem("before_measurements")

    # Run core measurements (3D supported via our patched get_intensity)
    if config.enable_intensity and "intensity" in core_funcs:
        # Raises SystemExit outside the try: a missing 3D patch would otherwise
        # be swallowed by the broad handler below (and by the two `except
        # Exception` layers in batch_processor) and silently drop intensity from
        # every row.
        _check_intensity_patch_usable(core_funcs["intensity"], mask_gpu)
        t_stage = time.perf_counter()
        try:
            intensity_results = core_funcs["intensity"](mask_gpu, image_gpu)
            results.update(intensity_results)
        except Exception as e:
            _abort_if_fatal_cuda(e, context="intensity")
            raise CPMeasurementError("intensity", timing_context, e) from e
        finally:
            _log_timing("intensity", t_stage)
            if config.use_gpu:  # pragma: no cover
                _log_gpu_mem("after_intensity")

    if config.enable_sizeshape and "sizeshape" in core_funcs:
        t_stage = time.perf_counter()
        try:
            sizeshape_func = core_funcs["sizeshape"]
            if timing_enabled:
                try:
                    n_objects = int(mask_relabeled.max()) if mask_relabeled.size else 0
                    n_voxels = int(np.count_nonzero(mask_relabeled))
                except Exception:
                    n_objects = -1
                    n_voxels = -1

                impl_name = (
                    f"{getattr(sizeshape_func, '__module__', 'unknown')}."
                    f"{getattr(sizeshape_func, '__name__', 'sizeshape')}"
                )
                gpu_pref = bool(config.use_gpu)
                gpu_ready = bool(check_cp_measure_gpu_available())
                mode = "gpu" if (gpu_pref and gpu_ready) else "cpu"
                if "cp_measure_gpu.measureobjectsizeshape" in impl_name and mask_relabeled.ndim == 3:
                    mode = "gpu-native-3d"
                elif gpu_pref and not gpu_ready:
                    mode = "cpu-fallback(gpu-unavailable)"

                sys.stderr.write(
                    f"[timing] CP{timing_prefix} sizeshape_dispatch: mode={mode}, impl={impl_name}, "
                    f"ndim={mask_relabeled.ndim}, objects={n_objects}, voxels={n_voxels}\n"
                )

            sizeshape_kwargs = {
                "calculate_advanced": config.sizeshape_advanced,
                "new_features": config.sizeshape_new_features,
                "spacing": config.spacing,
            }
            try:
                sig = inspect.signature(sizeshape_func)
                if "timing_label" in sig.parameters:
                    sizeshape_kwargs["timing_label"] = timing_context
                if "timing_logs" in sig.parameters:
                    sizeshape_kwargs["timing_logs"] = timing_enabled
                # Only the GPU implementation takes this; cp_measure's CPU function
                # always returns the moment features and would reject the kwarg.
                if "include_moments" in sig.parameters:
                    sizeshape_kwargs["include_moments"] = config.sizeshape_moments
            except (TypeError, ValueError):
                pass

            sizeshape_results = sizeshape_func(mask_gpu, image_gpu, **sizeshape_kwargs)
            results.update(sizeshape_results)
        except Exception as e:
            _abort_if_fatal_cuda(e, context="sizeshape")
            raise CPMeasurementError("sizeshape", timing_context, e) from e
        finally:
            _log_timing("sizeshape", t_stage)
            if config.use_gpu:  # pragma: no cover
                _log_gpu_mem("after_sizeshape")

    if config.enable_texture:
        if "texture" not in core_funcs:
            raise CPMeasurementError(
                "texture",
                timing_context,
                KeyError(f"texture is not provided by this backend; available: {sorted(core_funcs)}"),
            )
        else:
            # Process each texture scale separately
            for scale in config.texture_scale_list:
                t_stage = time.perf_counter()
                try:
                    texture_results = core_funcs["texture"](
                        mask_gpu,
                        image_gpu,
                        scale=scale,
                        gray_levels=config.texture_gray_levels,
                    )
                    # Add scale suffix to feature names for multiple scales
                    if len(config.texture_scale_list) > 1:
                        texture_results = {f"{k}_scale{scale}": v for k, v in texture_results.items()}
                    results.update(texture_results)
                except Exception as e:
                    _abort_if_fatal_cuda(e, context=f"texture_scale_{scale}")
                    raise CPMeasurementError(f"texture (scale {scale})", timing_context, e) from e
                finally:
                    _log_timing(f"texture_scale_{scale}", t_stage)

    if config.enable_granularity and "granularity" in core_funcs:
        t_stage = time.perf_counter()
        try:
            granularity_results = core_funcs["granularity"](
                mask_gpu,
                image_gpu,
                subsample_size=config.granularity_subsample,
                image_sample_size=config.granularity_image_sample,
                element_size=config.granularity_element_size,
                granular_spectrum_length=config.granularity_spectrum_length,
            )
            results.update(granularity_results)
        except Exception as e:
            _abort_if_fatal_cuda(e, context="granularity")
            raise CPMeasurementError("granularity", timing_context, e) from e
        finally:
            _log_timing("granularity", t_stage)

    if config.enable_radial_distribution and "radial_distribution" in core_funcs:
        t_stage = time.perf_counter()
        try:
            radial_results = core_funcs["radial_distribution"](
                mask_gpu,
                image_gpu,
                scaled=config.radial_scaled,
                bin_count=config.radial_bin_count,
                maximum_radius=config.radial_max_radius,
            )
            results.update(radial_results)
        except NotImplementedError as e:
            # N08: an unsupported input shape is not a failure. Say "skipped",
            # so a 3D run stops looking like a broken measurement.
            logger.info(f"Radial distribution skipped (unsupported input): {e}")
        except Exception as e:
            _abort_if_fatal_cuda(e, context="radial_distribution")
            raise CPMeasurementError("radial_distribution", timing_context, e) from e
        finally:
            _log_timing("radial_distribution", t_stage)

    if config.enable_radial_zernikes and "radial_zernikes" in core_funcs:
        t_stage = time.perf_counter()
        try:
            zernike_func = core_funcs["radial_zernikes"]
            zernike_kwargs: dict[str, Any] = {"zernike_degree": config.zernike_degree}
            # 3D only, and only via the z:xy ratio, so the descriptors describe
            # the specimen and not the Z step. The 2D path ignores it -- in-plane
            # sampling is isotropic here and a global scale cancels. See
            # ``_radial_zernikes_3d``. Upstream ``cp_measure`` (the CPU fallback)
            # has no spacing parameter at all, hence the signature check, which
            # is the same guard ``sizeshape`` above uses.
            if config.spacing and "voxel_z_um" in inspect.signature(zernike_func).parameters:
                zernike_kwargs["voxel_z_um"] = config.spacing[0]
                zernike_kwargs["voxel_xy_um"] = config.spacing[1]
            radial_zern_results = zernike_func(mask_gpu, image_gpu, **zernike_kwargs)
            results.update(radial_zern_results)
        except NotImplementedError as e:
            # N07: 3D is measured now (as the Canterakis (n, l) invariants), so
            # this only fires for a 4D array, which is time or channels rather
            # than a fourth spatial axis. That is unsupported input, not a
            # failure, so it is reported as skipped.
            logger.info(f"Radial Zernikes skipped (unsupported input): {e}")
        except Exception as e:
            _abort_if_fatal_cuda(e, context="radial_zernikes")
            raise CPMeasurementError("radial_zernikes", timing_context, e) from e
        finally:
            _log_timing("radial_zernikes", t_stage)

    if config.enable_zernike and "zernike" in core_funcs:
        t_stage = time.perf_counter()
        if config.use_gpu:  # pragma: no cover
            _log_gpu_mem("before_zernike")
        try:
            zernike_results = core_funcs["zernike"](
                mask_gpu,
                image_gpu,
                zernike_numbers=config.zernike_degree,
                zernike_3d_mode=config.zernike_3d_mode,
            )
            results.update(zernike_results)
        except Exception as e:
            _abort_if_fatal_cuda(e, context="zernike")
            raise CPMeasurementError("zernike", timing_context, e) from e
        finally:
            _log_timing("zernike", t_stage)
            # Zernike (especially full3d) allocates many temp GPU arrays;
            # free them immediately to prevent OOM in subsequent measurements
            if config.use_gpu:  # pragma: no cover
                try:
                    import cupy as _cp_z

                    _cp_z.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
                _log_gpu_mem("after_zernike_cleanup")

    if config.enable_ferret and "ferret" in core_funcs:
        t_stage = time.perf_counter()
        try:
            ferret_results = core_funcs["ferret"](mask_gpu, image_gpu)
            results.update(ferret_results)
        except Exception as e:
            _abort_if_fatal_cuda(e, context="ferret")
            raise CPMeasurementError("ferret", timing_context, e) from e
        finally:
            _log_timing("ferret", t_stage)
            if config.use_gpu:  # pragma: no cover
                _log_gpu_mem("after_ferret")

    # Run colocalization measurements (require second image)
    if second_image_gpu is not None:
        if config.enable_pearson and "pearson" in coloc_funcs:
            t_stage = time.perf_counter()
            try:
                pearson_results = coloc_funcs["pearson"](image_gpu, second_image_gpu, mask_gpu)
                results.update(pearson_results)
            except Exception as e:
                _abort_if_fatal_cuda(e, context="coloc_pearson")
                raise CPMeasurementError("pearson", timing_context, e) from e
            finally:
                _log_timing("coloc_pearson", t_stage)

        if config.enable_manders and "manders_fold" in coloc_funcs:
            t_stage = time.perf_counter()
            try:
                manders_results = coloc_funcs["manders_fold"](
                    image_gpu,
                    second_image_gpu,
                    mask_gpu,
                    thr=config.coloc_threshold,
                )
                results.update(manders_results)
            except Exception as e:
                _abort_if_fatal_cuda(e, context="coloc_manders")
                raise CPMeasurementError("manders_fold", timing_context, e) from e
            finally:
                _log_timing("coloc_manders", t_stage)

        if config.enable_costes:
            t_stage = time.perf_counter()
            try:
                # Both paths: cp_measure's own Costes search, run on the host at the
                # SOURCE image's scale. cp_measure's entry point would infer the scale
                # from the 0-1 float image (1) and stop every search at threshold 0.
                from .cp_measure_gpu.measurecolocalization import get_correlation_costes_gpu

                costes_results = get_correlation_costes_gpu(
                    image_norm,
                    second_image_norm,
                    mask_relabeled,
                    scale=image_scale,
                )
                results.update(costes_results)
            except Exception as e:
                _abort_if_fatal_cuda(e, context="coloc_costes")
                raise CPMeasurementError("costes", timing_context, e) from e
            finally:
                _log_timing("coloc_costes", t_stage)

        if config.enable_rwc and "rwc" in coloc_funcs:
            t_stage = time.perf_counter()
            try:
                rwc_results = coloc_funcs["rwc"](
                    image_gpu,
                    second_image_gpu,
                    mask_gpu,
                    thr=config.coloc_threshold,
                )
                results.update(rwc_results)
            except Exception as e:
                _abort_if_fatal_cuda(e, context="coloc_rwc")
                raise CPMeasurementError("rwc", timing_context, e) from e
            finally:
                _log_timing("coloc_rwc", t_stage)

        if config.enable_coloc_overlap and "coloc_overlap" in coloc_funcs:
            t_stage = time.perf_counter()
            try:
                coloc_overlap_results = coloc_funcs["coloc_overlap"](
                    image_gpu,
                    second_image_gpu,
                    mask_gpu,
                    thr=config.coloc_threshold,
                )
                results.update(coloc_overlap_results)
            except Exception as e:
                _abort_if_fatal_cuda(e, context="coloc_overlap")
                raise CPMeasurementError("coloc_overlap", timing_context, e) from e
            finally:
                _log_timing("coloc_overlap", t_stage)

    # Run multi-mask measurements (require second mask)
    if second_mask_gpu is not None:
        if config.enable_overlap and "overlap" in multi_funcs:
            t_stage = time.perf_counter()
            try:
                overlap_results = multi_funcs["overlap"](mask_gpu, second_mask_gpu)
                results.update(overlap_results)
            except Exception as e:
                _abort_if_fatal_cuda(e, context="overlap")
                raise CPMeasurementError("overlap", timing_context, e) from e
            finally:
                _log_timing("overlap", t_stage)

        if config.enable_neighbors and "neighbors" in multi_funcs:
            t_stage = time.perf_counter()
            try:
                neighbors_results = multi_funcs["neighbors"](
                    mask_gpu,
                    second_mask_gpu,
                    distance_method=config.neighbor_distance_method,
                    distance=config.neighbor_expand_distance,
                )
                # Remap NeighborLabelIDs from sequential to original labels,
                # filtering out background (0) entries that can leak in from
                # GPU shift-based adjacency detection edge cases.
                if "NeighborLabelIDs" in neighbors_results and second_inverse_map is not None:
                    neighbors_results["NeighborLabelIDs"] = remap_neighbor_label_ids(
                        neighbors_results["NeighborLabelIDs"], second_inverse_map
                    )
                results.update(neighbors_results)
            except Exception as e:
                _abort_if_fatal_cuda(e, context="neighbors")
                raise CPMeasurementError("neighbors", timing_context, e) from e
            finally:
                _log_timing("neighbors", t_stage)

    _log_timing("total", t_total)

    # F1/F2: free full-volume GPU measurement arrays before returning so the
    # device memory pool can reclaim their VRAM (large-volume OOM safety).
    if _gpu_arrays_active:  # pragma: no cover
        try:
            import cupy as _cp_cleanup

            del mask_gpu, image_gpu
            if second_image_gpu is not None:
                del second_image_gpu
            if second_mask_gpu is not None:
                del second_mask_gpu
            if mask_relabeled_gpu is not None:
                del mask_relabeled_gpu
            if second_mask_relabeled_gpu is not None:
                del second_mask_relabeled_gpu
            _cp_cleanup.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    return results


# Result keys of the two-channel measurements (cp_measure's F_*_FORMAT names).
# Texture's Haralick "Correlation_<scale>_<angle>_<levels>" is a one-channel
# feature and is NOT in this set.
COLOC_RESULT_KEYS = frozenset(
    {
        "Correlation_Pearson",
        "Correlation_Slope",
        "Correlation_Manders_1",
        "Correlation_Manders_2",
        "Correlation_RWC_1",
        "Correlation_RWC_2",
        "Correlation_Costes_1",
        "Correlation_Costes_2",
        "Correlation_Overlap",
        "Correlation_K_1",
        "Correlation_K_2",
    }
)


def convert_cp_results_to_dataframe(
    results: dict[str, Any],
    labels: np.ndarray,
    timepoint: int = 0,
    channel: int | None = None,
    mask_type: str | None = None,
    scene_id: str | None = None,
    spacing: tuple[float, float, float] | None = None,
    coloc_channel: int | None = None,
):
    """
    Convert cp_measure results to a pandas DataFrame.

    Parameters
    ----------
    results : dict[str, Any]
        Results from run_cp_measurements (includes __inverse_label_map__)
    labels : np.ndarray
        Array of object labels (original, not relabeled)
    timepoint : int
        Timepoint index
    channel : int, optional
        Channel index used for intensity measurements
    mask_type : str, optional
        Mask type used (e.g., 'nuclei', 'cytoplasm') - added as metadata column
    scene_id : str, optional
        Scene identifier for merging with GPU features
    spacing : tuple[float, float, float], optional
        Physical voxel spacing as ``(z, y, x)`` in micrometers. When real
        calibration is available, additional physical-unit columns are emitted
        for geometric centroids and volume-like metrics.
    coloc_channel : int, optional
        The second channel of the colocalization pair. When given, the
        colocalization columns (:data:`COLOC_RESULT_KEYS`) name both channels:
        ``cp_Correlation_Pearson_C0xC1_nuclei``.

    Returns
    -------
    pd.DataFrame
        DataFrame with one row per object
    """
    import logging

    import pandas as pd

    logger = logging.getLogger(__name__)

    # Extract inverse label map if present (maps sequential index -> original label)
    inverse_map = results.pop("__inverse_label_map__", None)

    if inverse_map is not None:
        # Use inverse map to get original labels
        # inverse_map[0] = 0 (background), inverse_map[1] = first original label, etc.
        # Number of objects is len(inverse_map) - 1 (excluding background)
        n_objects = len(inverse_map) - 1
        original_labels = inverse_map[1:]  # Skip background (index 0)
        logger.info(
            f"[CP] Using inverse_map: n_objects={n_objects}, first 5 original_labels={list(original_labels[:5])}"
        )
    else:
        # Fallback: get unique labels from mask
        unique_labels = np.unique(labels)
        original_labels = unique_labels[unique_labels > 0]
        n_objects = len(original_labels)
        logger.warning(
            f"[CP] No inverse_map found, using mask labels: n_objects={n_objects}, first 5={list(original_labels[:5])}"
        )

    # Log the results we got from cp_measure
    result_keys = [k for k in results.keys() if not k.startswith("__")]
    logger.info(f"[CP] Results contain {len(result_keys)} feature keys: {result_keys[:5]}...")

    # Validate that all result arrays have expected length
    # cp_measure should return one value per object
    mismatched_keys = []
    for key, values in results.items():
        if isinstance(values, (list, np.ndarray)) and len(values) != n_objects:
            mismatched_keys.append((key, len(values)))

    if mismatched_keys:
        logger.warning(f"[CP] Mismatched result lengths: {mismatched_keys[:5]}...")

    # Build column suffix: _C{channel}_{compartment}
    # e.g., cp_Area_C0_nuclei
    suffix = ""
    if channel is not None:
        suffix += f"_C{channel}"
    pair_suffix = f"{suffix}xC{coloc_channel}" if coloc_channel is not None else suffix
    if mask_type is not None:
        suffix += f"_{mask_type}"
        pair_suffix += f"_{mask_type}"

    # Vectorized column-based construction (no per-object Python loop)
    data: dict[str, Any] = {
        "object_id": original_labels.astype(int),
        "timepoint": np.full(n_objects, timepoint, dtype=int),
    }
    if scene_id is not None:
        data["scene_id"] = np.full(n_objects, scene_id)
    if channel is not None:
        data["cp_channel"] = np.full(n_objects, channel, dtype=int)
    if mask_type is not None:
        data["cp_mask_type"] = np.full(n_objects, mask_type)

    # Tag column names with units so users know what they're looking at.
    _VOXEL_UNIT_FEATURES = {
        "Volume",
        "BoundingBoxVolume",
        "Area",
        "BoundingBoxArea",
        "Center_X",
        "Center_Y",
        "Center_Z",
        "BoundingBoxMinimum_X",
        "BoundingBoxMaximum_X",
        "BoundingBoxMinimum_Y",
        "BoundingBoxMaximum_Y",
        "BoundingBoxMinimum_Z",
        "BoundingBoxMaximum_Z",
    }
    _UM2_UNIT_FEATURES = {"SurfaceArea"}  # Uses voxel spacing → µm²
    _UNITLESS_FEATURES = {"Sphericity"}  # Dimensionless ratio (µm³/µm² derived)

    def _is_cupy(arr) -> bool:
        """Check if array is a CuPy array (not a dict or other object with .get)."""
        return hasattr(arr, "__cuda_array_interface__")

    def _to_numpy(arr):
        """Convert to numpy, handling CuPy arrays safely."""
        if _is_cupy(arr):
            return arr.get()
        return np.asarray(arr)

    def _unit_tag(name: str) -> str:
        if name in _VOXEL_UNIT_FEATURES:
            return "_voxel"
        if name in _UM2_UNIT_FEATURES:
            return "_um2"
        if name in _UNITLESS_FEATURES:
            return "_unitless"
        return ""

    for feature_name, values in results.items():
        col_suffix = pair_suffix if feature_name in COLOC_RESULT_KEYS else suffix
        if isinstance(values, (list, np.ndarray)) and len(values) == n_objects:
            tag = _unit_tag(feature_name)
            data[f"cp_{feature_name}{tag}{col_suffix}"] = _to_numpy(values)
        elif _is_cupy(values) and len(values) == n_objects:
            tag = _unit_tag(feature_name)
            data[f"cp_{feature_name}{tag}{col_suffix}"] = values.get()
        elif isinstance(values, dict):
            for sub_key, sub_values in values.items():
                if isinstance(sub_values, (list, np.ndarray)) and len(sub_values) == n_objects:
                    tag = _unit_tag(feature_name)
                    data[f"cp_{feature_name}_{sub_key}{tag}{suffix}"] = _to_numpy(sub_values)
                elif _is_cupy(sub_values) and len(sub_values) == n_objects:
                    tag = _unit_tag(feature_name)
                    data[f"cp_{feature_name}_{sub_key}{tag}{suffix}"] = sub_values.get()

    def _normalize_spacing_zyx(raw_spacing: tuple[float, float, float] | None) -> tuple[float, float, float]:
        if not raw_spacing or len(raw_spacing) != 3:
            return (1.0, 1.0, 1.0)
        try:
            z_um, y_um, x_um = (float(raw_spacing[0]), float(raw_spacing[1]), float(raw_spacing[2]))
        except Exception:
            return (1.0, 1.0, 1.0)
        if z_um <= 0 or y_um <= 0 or x_um <= 0:
            return (1.0, 1.0, 1.0)
        return (z_um, y_um, x_um)

    spacing_zyx = _normalize_spacing_zyx(spacing)
    has_calibration = spacing_zyx != (1.0, 1.0, 1.0)
    if has_calibration:
        z_um, y_um, x_um = spacing_zyx
        voxel_um3 = z_um * y_um * x_um

        # Add physical-unit geometric centroids even if the backend only emitted voxel centroids.
        for axis, scale in (("X", x_um), ("Y", y_um), ("Z", z_um)):
            voxel_col = f"cp_Center_{axis}_voxel{suffix}"
            um_col = f"cp_Center_{axis}_um{suffix}"
            if voxel_col in data and um_col not in data:
                data[um_col] = np.asarray(data[voxel_col], dtype=np.float64) * scale

        # Add physical volumes derived from voxel counts.
        for base_name in ("Volume", "BoundingBoxVolume"):
            voxel_col = f"cp_{base_name}_voxel{suffix}"
            um3_col = f"cp_{base_name}_um3{suffix}"
            if voxel_col in data and um3_col not in data:
                data[um3_col] = np.asarray(data[voxel_col], dtype=np.float64) * voxel_um3

    return pd.DataFrame(data)
