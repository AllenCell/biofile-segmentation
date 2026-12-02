"""
GPU-accelerated Region of Interest (ROI) detection for 3D segmentation.

This module implements both single-ROI and multi-ROI (multi-colony) detection with
GPU acceleration via CuPy and automatic CPU fallback.

Key Features:
- GPU Z-max projection → 2D connected components → Z-spanning
- Morphological opening for colony separation
- Adaptive threshold calculation (Otsu + percentile hybrid)
- ROI temporal smoothing for time-lapse stability
- Z-edge refinement to remove near-empty boundary slices

Original source: lines 899-1687
"""

import logging
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal, overload

import numpy as np

from bfs2.io.zslab_source import ZSlabSource, as_zslab_source
from bfs2.segmentation import roi_streaming
from bfs2.utils.exact_quantiles import WeightedValues
from bfs2.utils.xp import (
    get_array_module_from_array,
    xp_median,
    xp_percentile,
    xp_sum,
)

logger = logging.getLogger(__name__)

#: ``(z0, z1, y0, y1, x0, x1)`` bounds of a detected ROI.
RoiBounds = tuple[int, int, int, int, int, int]
#: What :func:`detect_roi_smart` returns. The shape is chosen by its
#: ``return_mask`` flag: the bounds alone, or the bounds paired with the mask.
RoiSmartResult = RoiBounds | None | tuple[RoiBounds | None, np.ndarray | None]

# Global rolling history for temporal smoothing
_roi_threshold_history: deque = deque(maxlen=5)

#: ``(start, seg_roi_timeout)`` of the ROI detection running in this context, while seg_skip_roi_if_slow is on.
#: A context variable rather than a parameter: the stages it gates sit under several layers of GPU/CPU fallbacks.
_ROI_TIME_BUDGET: ContextVar[tuple[float, float] | None] = ContextVar("roi_time_budget", default=None)


class RoiTimeBudgetExceeded(Exception):
    """ROI detection ran past ``seg_roi_timeout`` with ``seg_skip_roi_if_slow`` on: segment the whole volume.

    :func:`roi_time_budget` catches it. Every ``except Exception`` fallback on the ROI path re-raises it, or
    the fallback it would reach instead is the slow CPU detection the budget exists to skip.
    """


@contextmanager
def roi_time_budget(timeout_s: float, skip_if_slow: bool) -> Iterator[None]:
    """Bound the ROI detection inside the block by ``seg_roi_timeout`` seconds (0 disables it).

    A running stage cannot be interrupted, so :func:`check_roi_time_budget` runs before each expensive one.
    Once the budget is spent the block is abandoned there with a warning, leaving the caller's ROI unset,
    and the run segments the whole volume. With ``skip_if_slow`` off the detection runs to completion and
    only a warning says it overran.
    """
    if timeout_s <= 0:
        yield
        return
    t0 = time.perf_counter()
    if not skip_if_slow:
        yield
        elapsed = time.perf_counter() - t0
        if elapsed > timeout_s:
            logger.warning(
                f"ROI detection took {elapsed:.0f}s, past seg_roi_timeout={timeout_s:g}s; "
                "set seg_skip_roi_if_slow to segment the whole volume instead"
            )
        return
    token = _ROI_TIME_BUDGET.set((t0, float(timeout_s)))
    try:
        yield
    except RoiTimeBudgetExceeded as e:
        logger.warning(str(e))
    finally:
        _ROI_TIME_BUDGET.reset(token)


def check_roi_time_budget(stage: str) -> None:
    """Raise :class:`RoiTimeBudgetExceeded` when the ROI detection's budget is spent before *stage*."""
    budget = _ROI_TIME_BUDGET.get()
    if budget is None:
        return
    t0, timeout_s = budget
    elapsed = time.perf_counter() - t0
    if elapsed > timeout_s:
        raise RoiTimeBudgetExceeded(
            f"ROI detection took {elapsed:.0f}s, past seg_roi_timeout={timeout_s:g}s, before {stage}; "
            "seg_skip_roi_if_slow is on, so the whole volume is segmented"
        )


def _validate_roi_percentile_value(value: float) -> float:
    """Validate a user-supplied ROI percentile and return it as a float.

    The percentile flows in from the UI / CSV and must land in [0, 100] to be
    meaningful. Without a guard, NaN or an out-of-range value would silently
    bypass the MAD-too-small branch and fall through to the generic 95th
    percentile fallback, making a misconfiguration look accepted.

    Parameters
    ----------
    value : float
        Raw percentile value from the user.

    Returns
    -------
    float
        The validated percentile, as a Python float.

    Raises
    ------
    ValueError
        If ``value`` is not a finite number in the closed interval [0, 100].
    """
    try:
        pct = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"roi_percentile_value must be a finite percentile in [0, 100]; got {value!r}. "
            "Set a value between 0 and 100, or leave it unset to use the safety percentile sweep."
        ) from exc
    if not np.isfinite(pct) or not 0.0 <= pct <= 100.0:
        raise ValueError(
            f"roi_percentile_value must be a finite percentile in [0, 100]; got {value!r}. "
            "Set a value between 0 and 100, or leave it unset to use the safety percentile sweep."
        )
    return pct


def _threshold_method_priority(name: str) -> int:
    """Return preference order for equally good threshold candidates."""
    base = str(name).replace("_fallback", "")
    priorities = {
        "gap_detection": 0,
        "otsu": 1,
        "background_stats": 2,
        "percentile": 3,
        "low_contrast_percentile": 4,
    }
    return priorities.get(base, 99)


def _select_robust_threshold_candidate(
    candidates: list[tuple[str, float, float]],
    min_foreground_fraction: float,
    max_foreground_fraction: float,
    target_foreground_fraction: float,
) -> tuple[float, str, float]:
    """Choose the most balanced threshold candidate for colony-scale ROI detection."""

    def _score(candidate: tuple[str, float, float]) -> tuple[float, int, float]:
        name, thr, frac = candidate
        return (abs(float(frac) - target_foreground_fraction), _threshold_method_priority(name), float(thr))

    valid_candidates = [
        candidate
        for candidate in candidates
        if min_foreground_fraction <= float(candidate[2]) <= max_foreground_fraction
    ]
    if valid_candidates:
        best_name, best_threshold, best_fraction = min(valid_candidates, key=_score)
        return float(best_threshold), str(best_name), float(best_fraction)

    viable_candidates = [candidate for candidate in candidates if float(candidate[2]) >= 0.00001]
    pool = viable_candidates or candidates
    best_name, best_threshold, best_fraction = min(pool, key=_score)
    return float(best_threshold), f"{best_name}_fallback", float(best_fraction)


# =============================================================================
# Modal Contrast Stretch Helpers (CPU)
# =============================================================================


def _compute_modal_stretch_params(
    samp: "_ArraySample | _CountedSample", high_percentile: float = 99.9, n_bins: int = 256
) -> tuple[float, float, bool]:
    """
    Compute modal contrast stretch parameters from sample data.

    The mode (most common intensity) represents the camera noise floor/offset.
    Subtracting it removes the baseline and improves threshold detection.

    Parameters
    ----------
    samp : _ArraySample or _CountedSample
        The sampled pixel values (:func:`_threshold_sample`)
    high_percentile : float
        Upper percentile for stretch range validation (default: 99.9)
    n_bins : int
        Number of histogram bins for mode detection (default: 256)

    Returns
    -------
    mode_value : float
        Histogram mode (most common intensity = camera offset)
    high_value : float
        High percentile value for range validation
    valid : bool
        Whether stretch parameters are valid (mode < high_value with margin)
    """
    if len(samp) == 0:
        return 0.0, 0.0, False

    # Use percentile-based range to exclude outliers (dead pixels at 0, hot pixels)
    # This focuses histogram on the main data distribution - GPU-accelerated
    p1 = float(samp.percentile(1))
    p999 = float(samp.percentile(99.9))

    if p999 <= p1:
        return p1, p1, False

    # Compute histogram with bins focused on main data range (exclude outliers)
    hist, bin_edges = samp.histogram(n_bins, range=(p1, p999))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Mode = bin center with highest count (most common intensity)
    mode_idx = int(np.argmax(hist))
    mode_value = float(bin_centers[mode_idx])

    # High percentile for validation - GPU-accelerated
    high_value = float(samp.percentile(high_percentile))

    # Validate: mode should be < high_value with reasonable margin (>5% of range)
    valid = (high_value - mode_value) > (p999 - p1) * 0.05

    return mode_value, high_value, valid


def _apply_modal_stretch(
    samp: np.ndarray,
    mode_value: float,
) -> np.ndarray:
    """
    Apply modal contrast stretch to sample data (CPU version).

    Subtracts mode (camera offset/noise floor) and clips negatives to 0.
    This removes the baseline offset and compresses background noise.

    Parameters
    ----------
    samp : np.ndarray
        1D array of sampled pixel values
    mode_value : float
        Mode value to subtract (camera offset)

    Returns
    -------
    stretched : np.ndarray
        Stretched sample array (float64, values >= 0)
    """
    xp = get_array_module_from_array(samp)
    stretched = samp.astype(xp.float64) - mode_value
    return xp.maximum(stretched, 0)


class _ArraySample:
    """The threshold sample of an in-RAM volume, with its statistics computed exactly as NumPy does.

    The robust/legacy thresholds call these methods instead of NumPy directly, so
    the same code also runs on a :class:`_CountedSample` of a volume read in slabs.
    """

    def __init__(self, samp: np.ndarray) -> None:
        self.samp = samp

    def __len__(self) -> int:
        return len(self.samp)

    def astype(self, dtype) -> "_ArraySample":
        return _ArraySample(self.samp.astype(dtype))

    def percentile(self, q) -> Any:
        return xp_percentile(self.samp, q)

    def median(self) -> Any:
        return xp_median(self.samp)

    def at_most(self, t: float) -> "_ArraySample":
        return _ArraySample(self.samp[self.samp <= t])

    def abs_dev(self, m: float) -> "_ArraySample":
        xp = get_array_module_from_array(self.samp)
        return _ArraySample(xp.abs(self.samp - m))

    def frac_above(self, t) -> float:
        return float((self.samp > t).mean())

    def min(self) -> Any:
        return self.samp.min()

    def max(self) -> Any:
        return self.samp.max()

    def histogram(self, bins: int, range=None) -> tuple[Any, Any]:
        xp = get_array_module_from_array(self.samp)
        return xp.histogram(self.samp, bins=bins, range=range)

    def otsu(self) -> Any:
        from skimage.filters import threshold_otsu

        return threshold_otsu(self.samp)

    def stretched(self, mode_value: float) -> "_ArraySample":
        return _ArraySample(_apply_modal_stretch(self.samp, mode_value))


class _CountedSample:
    """The same sample held as value counts: identical statistics, in memory independent of the volume.

    Every statistic the thresholds use is order-invariant -- order statistics,
    histogram counts, ``(sample > t).mean()`` -- so the counts reproduce it bit for
    bit; a transform (``astype``, the modal stretch, ``|v - m|``) is applied once
    per distinct value with the same NumPy expression the array path uses.
    """

    def __init__(self, values: WeightedValues) -> None:
        self.values = values

    def __len__(self) -> int:
        return self.values.n

    def _mapped(self, values: np.ndarray) -> "_CountedSample":
        return _CountedSample(WeightedValues.merged(values, self.values.counts))

    def astype(self, dtype) -> "_CountedSample":
        return self._mapped(self.values.values.astype(dtype))

    def percentile(self, q) -> Any:
        return self.values.percentile(q)

    def median(self) -> Any:
        return self.values.median()

    def at_most(self, t: float) -> "_CountedSample":
        return _CountedSample(self.values.where(self.values.values <= t))

    def abs_dev(self, m: float) -> "_CountedSample":
        return self._mapped(np.abs(self.values.values - m))

    def frac_above(self, t) -> float:
        # (samp > t).mean() sums the booleans in float64 -- exactly, below 2**53 -- and divides by n.
        return self.values.count_above(t) / self.values.n

    def min(self) -> Any:
        return self.values.min()

    def max(self) -> Any:
        return self.values.max()

    def histogram(self, bins: int, range=None) -> tuple[Any, Any]:
        return self.values.histogram(bins, range)

    def otsu(self) -> Any:
        return roi_streaming.otsu_of_counts(self.values)

    def stretched(self, mode_value: float) -> "_CountedSample":
        return self._mapped(_apply_modal_stretch(self.values.values, mode_value))


def _threshold_sample(volume) -> "_ArraySample | _CountedSample":
    """``volume[::3, ::4, ::4].ravel()``, in the volume's dtype: the sample the robust and legacy thresholds use."""
    if isinstance(volume, ZSlabSource):
        sample = roi_streaming.strided_sample(volume)
        return _CountedSample(sample) if isinstance(sample, WeightedValues) else _ArraySample(sample)
    return _ArraySample(volume[::3, ::4, ::4].ravel())


def _volume_percentile(volume, q) -> Any:
    """``xp_percentile(volume, q)`` of the whole volume, in RAM or read in slabs."""
    if isinstance(volume, ZSlabSource):
        return roi_streaming.volume_percentile(volume, q)
    return xp_percentile(volume, q)


def calculate_optimal_threshold(
    volume: np.ndarray, method: str = "robust", roi_percentile_value: float = 95.0
) -> float | None:
    """
    Calculate optimal threshold using vectorized, sample-based approach.

    Algorithm:
    1. Sample ~2% of voxels (strided view)
    2. Compute 50 candidate thresholds between 50th and 99th percentiles
    3. For each candidate, calculate foreground fraction
    4. Return LOWEST threshold with foreground fraction in 1-8% range
    5. Fallback to percentile if bimodal test fails

    Parameters
    ----------
    volume : np.ndarray
        Input 3D volume
    method : str, optional
        Threshold method: "robust", "otsu", or "percentile" (default: "robust")
        "robust" is recommended for sparse foreground volumes (<10% foreground)
    roi_percentile_value : float, optional
        Percentile value when method="percentile" (default: 95.0)

    Returns
    -------
    threshold : float or None
        Calculated threshold value, or None if calculation fails

    Notes
    -----
    Original implementation: lines 899-925

    The Otsu method here is optimized for nuclei/background contrast with
    a target foreground fraction of 1-8%.

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> thr = calculate_optimal_threshold(vol, method="robust")
    >>> isinstance(thr, (int, float))
    True
    """
    try:
        if method == "robust":
            # Use robust threshold detection for sparse foreground. Forward
            # the user's percentile so it is honored in the MAD-too-small
            # fallback path (otherwise it would be silently ignored).
            threshold, method_used, debug_info = calculate_robust_threshold(
                volume,
                verbose=True,
                roi_percentile_value=roi_percentile_value,
            )
            return threshold

        elif method == "otsu":
            # ~2% systematic sample via striding
            samp = _threshold_sample(volume)

            # 50 candidate percentiles between 50-99%
            cand = samp.percentile(np.linspace(50, 99, 50))
            fracs = np.array([samp.frac_above(c) for c in cand])

            # Target 1-8% foreground window
            good = np.where((fracs >= 0.01) & (fracs <= 0.08))[0]
            k = good[0] if good.size else int(np.argmin(np.abs(fracs - 0.045)))

            return float(cand[k])

        elif method == "percentile":
            # Use configured ROI_PERCENTILE_VALUE when available
            return float(_volume_percentile(volume, roi_percentile_value))

        else:
            return None

    except Exception:
        return float(_volume_percentile(volume, 95))


def calculate_robust_threshold(
    volume: np.ndarray,
    min_foreground_fraction: float = 0.0001,
    max_foreground_fraction: float = 0.20,
    target_foreground_fraction: float = 0.12,
    mad_multiplier: float = 5.0,
    verbose: bool = True,
    modal_stretch_enable: bool = True,
    modal_stretch_high_percentile: float = 99.9,
    br_subtracted: bool = False,
    roi_percentile_value: float | None = None,
    low_contrast_percentiles: bool = True,
) -> tuple[float | None, str, dict]:
    """
    Calculate robust threshold for sparse foreground volumes using multiple strategies.

    This function is designed for cases where foreground objects occupy a small
    fraction (<8%) of the volume, which causes simple percentile methods to fail.

    Strategies (in order of preference):
    1. Gap Detection: Find valley between background and foreground histogram peaks
    2. Percentile-based: Use 97th-99th percentile when MAD is too small
    3. Background Statistics: background_median + k*MAD (median absolute deviation)
    4. True Otsu: skimage.filters.threshold_otsu on sampled data

    Parameters
    ----------
    volume : np.ndarray
        Input 3D volume
    min_foreground_fraction : float, optional
        Minimum acceptable foreground fraction (default: 0.0001 = 0.01%)
    max_foreground_fraction : float, optional
        Maximum acceptable foreground fraction (default: 0.20 = 20%)
    target_foreground_fraction : float, optional
        Preferred foreground fraction for candidate selection (default: 0.12 = 12%)
    mad_multiplier : float, optional
        Multiplier for MAD in background statistics method (default: 5.0)
    verbose : bool, optional
        Whether to log detailed threshold detection info (default: True)
    modal_stretch_enable : bool, optional
        Enable modal-based contrast stretching to remove camera offset (default: True).
        Subtracts histogram mode (most common intensity = camera noise floor) from
        sample before threshold calculation.
    modal_stretch_high_percentile : float, optional
        High percentile for modal stretch validation (default: 99.9)
    br_subtracted : bool, optional
        Whether the volume has been black-reference subtracted (default: False).
        When True, skips modal stretch (background already ~0) and uses tighter
        foreground fraction / higher percentiles.
    low_contrast_percentiles : bool, optional
        Offer the aggressive 85/80/75/70th-percentile candidates when the modal-stretched
        signal range is under 100 (default: True). They keep 15-30% of voxels as
        foreground, which suits the XY footprint but makes a per-slice object count
        nonzero everywhere; :func:`_object_count_threshold` sets this False.

    Returns
    -------
    threshold : float or None
        Calculated threshold value
    method_used : str
        Name of the method that produced the threshold
    debug_info : dict
        Dictionary containing all computed statistics for debugging

    Notes
    -----
    For typical microscopy data with:
    - Background: 1200-1300 intensity
    - Foreground: 10000-30000 intensity

    The gap detection should find the valley around 2000-5000, while
    background+MAD should give ~1500-1700.

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> thr, method, info = calculate_robust_threshold(vol)
    >>> print(f"Threshold: {thr} via {method}")
    """
    debug_info: dict[str, Any] = {}

    # Validate the user-supplied percentile *before* entering the try/except
    # block below. The except clause is a generic safety net for numerical /
    # skimage failures; we don't want it to silently swallow a bad config
    # value and fall back to the 95th percentile.
    if roi_percentile_value is not None:
        _validate_roi_percentile_value(roi_percentile_value)

    try:
        # Sample ~2% of voxels for efficiency
        samp = _threshold_sample(volume).astype(np.float64)
        n_samples = len(samp)

        if n_samples == 0:
            return None, "failed", debug_info

        # =====================================================================
        # BR-subtracted overrides: background≈0, skip modal stretch, tighter selection
        # =====================================================================
        if br_subtracted:
            modal_stretch_enable = False
            max_foreground_fraction = max(max_foreground_fraction, 0.20)

        # =====================================================================
        # Optional Modal Contrast Stretching (removes camera offset)
        # =====================================================================
        mode_value = 0.0  # Track for threshold conversion at end
        if modal_stretch_enable:
            mode_value, stretch_high, stretch_valid = _compute_modal_stretch_params(
                samp, high_percentile=modal_stretch_high_percentile
            )
            debug_info["modal_stretch_mode"] = mode_value
            debug_info["modal_stretch_high"] = stretch_high
            debug_info["modal_stretch_valid"] = stretch_valid

            if stretch_valid:
                samp = samp.stretched(mode_value)
                if verbose:
                    logger.info(
                        f"Modal contrast stretch: mode={mode_value:.1f} (camera offset), "
                        f"p{modal_stretch_high_percentile}={stretch_high:.1f}"
                    )

                # Detect low-contrast condition after modal stretch
                # If the signal range above mode is very small (<100 intensity units),
                # standard threshold methods may fail
                signal_range = float(samp.percentile(99.9))
                low_contrast = signal_range < 100

                if low_contrast:
                    debug_info["low_contrast_detected"] = True
                    debug_info["signal_range_after_stretch"] = signal_range
                    if verbose:
                        logger.warning(
                            f"Low contrast detected: signal range only {signal_range:.1f} after modal stretch. "
                            f"Will use adaptive low-contrast threshold algorithm."
                        )
            else:
                mode_value = 0.0  # Reset so we don't convert threshold back
                if verbose:
                    logger.warning(
                        f"Modal stretch skipped (invalid params): mode={mode_value:.1f}, high={stretch_high:.1f}"
                    )

        # =====================================================================
        # Strategy B: Background Statistics (compute first, used as baseline)
        # =====================================================================
        # Estimate background from lower 50% of intensities
        p50 = float(samp.percentile(50))
        background_values = samp.at_most(p50)

        if len(background_values) > 0:
            bg_median = float(background_values.median())
            # MAD = median absolute deviation (robust std estimate)
            bg_mad = float(background_values.abs_dev(bg_median).median())
            # Threshold = median + k*MAD
            bg_stats_threshold = bg_median + mad_multiplier * bg_mad
        else:
            bg_median = p50
            bg_mad = 0.0
            bg_stats_threshold = p50

        debug_info["background_median"] = bg_median
        debug_info["background_mad"] = bg_mad
        debug_info["background_stats_threshold"] = bg_stats_threshold

        # =====================================================================
        # Check if MAD is too small (uniform background) - use percentile instead
        # =====================================================================
        # If MAD < 1% of median, the background is very uniform and MAD-based
        # threshold will be too low. Use percentile-based approach instead.
        mad_too_small = bg_mad < (bg_median * 0.01) if bg_median > 0 else bg_mad < 5
        percentile_threshold = None

        if mad_too_small:
            # BR-subtracted data has background near zero, so a lower starting
            # percentile captures more real signal (important for Z-extent at
            # high laser powers where dim tissue tails are still meaningful).
            if br_subtracted:
                safety_pcts = [95.0, 97.0, 98.0, 99.0, 99.5]
            else:
                safety_pcts = [97.0, 98.0, 99.0, 99.5]

            # Honor the user's roi_percentile_value (from the UI / CSV) when
            # provided. If it yields fg_frac above the cap, relax the cap
            # locally so the user's explicit setting wins; otherwise fall
            # through to the safety percentiles.
            if roi_percentile_value is not None:
                user_pct = _validate_roi_percentile_value(roi_percentile_value)
                user_thr = float(samp.percentile(user_pct))
                user_fg_frac = samp.frac_above(user_thr)
                if user_fg_frac > max_foreground_fraction:
                    relaxed_cap = min(0.6, user_fg_frac + 0.01)
                    if verbose:
                        logger.info(
                            f"  User roi_percentile_value={user_pct} yields fg={user_fg_frac * 100:.2f}% "
                            f"(> {max_foreground_fraction * 100:.0f}% cap); relaxing cap to "
                            f"{relaxed_cap * 100:.1f}% to honor user setting"
                        )
                    max_foreground_fraction = relaxed_cap
                percentile_threshold = user_thr
                debug_info["percentile_used"] = user_pct
            else:
                for pct in safety_pcts:
                    pct_thr = float(samp.percentile(pct))
                    pct_fg_frac = samp.frac_above(pct_thr)
                    if pct_fg_frac <= max_foreground_fraction:
                        percentile_threshold = pct_thr
                        debug_info["percentile_used"] = pct
                        break
                if percentile_threshold is None:
                    percentile_threshold = float(samp.percentile(99.5))
                    debug_info["percentile_used"] = 99.5

        debug_info["mad_too_small"] = mad_too_small
        debug_info["percentile_threshold"] = percentile_threshold

        # =====================================================================
        # Strategy C: True Otsu threshold
        # =====================================================================
        try:
            otsu_threshold = float(samp.otsu())
        except Exception:
            otsu_threshold = float(samp.percentile(95))

        debug_info["otsu_threshold"] = otsu_threshold

        # =====================================================================
        # Strategy A: Gap Detection (histogram valley between peaks)
        # =====================================================================
        gap_threshold = None
        try:
            # Create histogram with ~256 bins spanning the data range
            data_min, data_max = float(samp.min()), float(samp.max())
            if data_max > data_min:
                n_bins = min(256, max(64, int((data_max - data_min) / 100)))
                hist, bin_edges = samp.histogram(n_bins)
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

                # Smooth histogram to reduce noise
                from scipy.ndimage import gaussian_filter1d

                hist_smooth = gaussian_filter1d(hist.astype(float), sigma=2)

                # Find peaks (local maxima)
                from scipy.signal import find_peaks

                peaks, peak_props = find_peaks(hist_smooth, height=n_samples * 0.001)

                debug_info["histogram_peaks"] = [float(bin_centers[p]) for p in peaks] if len(peaks) > 0 else []

                if len(peaks) >= 2:
                    # Find the two most prominent peaks
                    peak_heights = hist_smooth[peaks]
                    sorted_peak_indices = np.argsort(peak_heights)[::-1]
                    top_two_peaks = sorted(peaks[sorted_peak_indices[:2]])

                    # Find minimum (valley) between the two peaks
                    valley_region = hist_smooth[top_two_peaks[0] : top_two_peaks[1] + 1]
                    if len(valley_region) > 0:
                        valley_idx = top_two_peaks[0] + np.argmin(valley_region)
                        gap_threshold = float(bin_centers[valley_idx])
                        debug_info["histogram_valley_idx"] = int(valley_idx)
                        debug_info["peak_positions"] = [float(bin_centers[p]) for p in top_two_peaks]
        except Exception as e:
            debug_info["gap_detection_error"] = str(e)

        debug_info["gap_threshold"] = gap_threshold

        # =====================================================================
        # Select best threshold based on foreground fraction validation
        # =====================================================================
        candidates = []

        # For low-contrast data, add aggressive percentile thresholds first
        # This ensures we find SOME foreground even when signal is weak
        if low_contrast_percentiles and debug_info.get("low_contrast_detected", False):
            for pct in [85.0, 80.0, 75.0, 70.0]:
                pct_thr = float(samp.percentile(pct))
                pct_fg = samp.frac_above(pct_thr)
                if min_foreground_fraction <= pct_fg <= max_foreground_fraction:
                    candidates.append(("low_contrast_percentile", pct_thr, pct_fg))
                    debug_info["low_contrast_percentile"] = pct
                    if verbose:
                        logger.info(f"Low-contrast: using {pct}th percentile = {pct_thr:.1f} (fg={pct_fg * 100:.2f}%)")
                    break

        # Add gap threshold if valid (skip for BR-subtracted: contrast stretch
        # creates artificial bimodal noise structure, gap finds noise valley not signal)
        if gap_threshold is not None and gap_threshold > bg_stats_threshold and not br_subtracted:
            fg_frac = samp.frac_above(gap_threshold)
            candidates.append(("gap_detection", gap_threshold, fg_frac))

        # Add percentile threshold if MAD was too small (prioritize over Otsu)
        if percentile_threshold is not None:
            fg_frac_pct = samp.frac_above(percentile_threshold)
            candidates.append(("percentile", percentile_threshold, fg_frac_pct))

        # Add Otsu threshold
        fg_frac_otsu = samp.frac_above(otsu_threshold)
        candidates.append(("otsu", otsu_threshold, fg_frac_otsu))

        # Add background stats threshold (only if MAD was reasonable)
        if not mad_too_small:
            fg_frac_bg = samp.frac_above(bg_stats_threshold)
            candidates.append(("background_stats", bg_stats_threshold, fg_frac_bg))

        debug_info["candidates"] = [(name, thr, frac) for name, thr, frac in candidates]

        # Select: prefer threshold with foreground fraction in valid range
        # Prioritize gap > percentile > otsu > background_stats
        selected_threshold, selected_method, selected_frac = _select_robust_threshold_candidate(
            candidates=candidates,
            min_foreground_fraction=min_foreground_fraction,
            max_foreground_fraction=max_foreground_fraction,
            target_foreground_fraction=target_foreground_fraction,
        )

        debug_info["selected_threshold"] = selected_threshold
        debug_info["selected_method"] = selected_method
        debug_info["selected_foreground_fraction"] = selected_frac

        # =====================================================================
        # Verbose logging
        # =====================================================================
        if verbose:
            logger.info("=" * 60)
            logger.info("ROI Threshold Detection (Robust Method):")
            if br_subtracted:
                logger.info("  Mode: BR-subtracted (modal stretch skipped, higher percentiles)")
            logger.info(f"  Sample size: {n_samples:,} voxels")
            logger.info(f"  Background estimate: median={bg_median:.1f}, MAD={bg_mad:.1f}")
            if mad_too_small:
                logger.info(f"  MAD too small ({bg_mad:.1f} < {bg_median * 0.01:.1f}), using percentile method")
                if percentile_threshold is not None:
                    logger.info(
                        f"  Percentile threshold ({debug_info.get('percentile_used', 97)}th): {percentile_threshold:.1f}"
                    )
            else:
                logger.info(f"  Background+{mad_multiplier}*MAD threshold: {bg_stats_threshold:.1f}")
            logger.info(f"  True Otsu threshold: {otsu_threshold:.1f}")
            if gap_threshold is not None:
                logger.info(f"  Gap (valley) threshold: {float(gap_threshold):.1f}")
                if "peak_positions" in debug_info:
                    peaks = [int(p) for p in debug_info["peak_positions"]]
                    logger.info(f"  Histogram peaks at: {peaks}")
            else:
                logger.info("  Gap detection: no clear bimodal peaks found")
            logger.info("-" * 40)
            logger.info("  Candidates (method, threshold, fg_frac):")
            for name, thr, frac in candidates:
                marker = (
                    " <-- SELECTED" if (float(thr) == float(selected_threshold) and name in selected_method) else ""
                )
                logger.info(f"    {name}: {float(thr):.1f} (fg={float(frac) * 100:.2f}%){marker}")
            logger.info("-" * 40)
            logger.info(
                f"  SELECTED: {selected_method} = {float(selected_threshold):.1f} "
                f"(foreground fraction: {float(selected_frac) * 100:.2f}%)"
            )

        # =====================================================================
        # Convert threshold back to original scale if modal stretch was applied
        # =====================================================================
        if mode_value > 0:
            original_threshold = selected_threshold + mode_value
            debug_info["threshold_before_mode_add"] = selected_threshold
            debug_info["threshold_after_mode_add"] = original_threshold
            if verbose:
                logger.info(
                    f"  Threshold converted: {selected_threshold:.1f} + mode({mode_value:.1f}) = {original_threshold:.1f}"
                )
            selected_threshold = original_threshold

        if verbose:
            logger.info("=" * 60)

        return selected_threshold, selected_method, debug_info

    except Exception as e:
        logger.error(f"Robust threshold calculation failed: {e}")
        debug_info["error"] = str(e)
        # Ultimate fallback
        fallback = float(_volume_percentile(volume, 95))
        debug_info["fallback_percentile_95"] = fallback
        return fallback, "percentile_fallback", debug_info


def _compute_target_threshold_cp(vol_gpu, target_mask_frac: tuple[float, float] = (0.01, 0.08)) -> tuple[float, float]:
    """
    GPU version of optimal threshold calculation (CuPy).

    Returns the LOWEST threshold whose foreground fraction falls inside
    the given window (default 1-8%). Samples ~2% of voxels.

    Parameters
    ----------
    vol_gpu : cupy.ndarray
        Volume on GPU
    target_mask_frac : tuple of float, optional
        (low, high) target foreground fraction range (default: (0.01, 0.08))

    Returns
    -------
    threshold : float
        Calculated threshold
    fraction : float
        Foreground fraction at this threshold

    Notes
    -----
    Original implementation: lines 1117-1130
    """
    import cupy as cp

    if isinstance(vol_gpu, ZSlabSource):
        return roi_streaming.target_threshold_streamed(vol_gpu, cp, target_mask_frac)

    samp = vol_gpu[::3, ::4, ::4].ravel()
    cand = cp.percentile(samp, cp.linspace(50, 99, 50))

    # Vectorized fraction computation
    fracs = (samp[:, None] > cand[None, :]).mean(axis=0)

    low, high = target_mask_frac
    good = cp.where((fracs >= low) & (fracs <= high))[0]
    k = int(good[0]) if good.size else int(cp.argmin(cp.abs(fracs - (low + high) / 2)))

    return float(cand[k]), float(fracs[k])


# =============================================================================
# Modal Contrast Stretch Helpers (GPU/CuPy)
# =============================================================================


def _compute_modal_stretch_params_cp(
    samp_gpu, high_percentile: float = 99.9, n_bins: int = 256
) -> tuple[float, float, bool]:
    """
    GPU version of modal stretch parameter computation.

    Uses CuPy histogram + argmax for efficient GPU mode calculation.

    Parameters
    ----------
    samp_gpu : cupy.ndarray
        1D array of sampled pixel values on GPU
    high_percentile : float
        Upper percentile for stretch range validation (default: 99.9)
    n_bins : int
        Number of histogram bins for mode detection (default: 256)

    Returns
    -------
    mode_value : float
        Histogram mode (most common intensity = camera offset)
    high_value : float
        High percentile value for range validation
    valid : bool
        Whether stretch parameters are valid
    """
    import cupy as cp

    if samp_gpu.size == 0:
        return 0.0, 0.0, False

    # Use percentile-based range to exclude outliers (dead pixels at 0, hot pixels)
    p1 = float(cp.percentile(samp_gpu, 1))
    p999 = float(cp.percentile(samp_gpu, 99.9))

    if p999 <= p1:
        return p1, p1, False

    # GPU histogram focused on main data range
    hist, bin_edges = cp.histogram(samp_gpu, bins=n_bins, range=(p1, p999))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Mode on GPU (argmax is very fast)
    mode_idx = int(cp.argmax(hist))
    mode_value = float(bin_centers[mode_idx])

    # High percentile
    high_value = float(cp.percentile(samp_gpu, high_percentile))

    # Validate: mode should be < high_value with reasonable margin (>5% of range)
    valid = (high_value - mode_value) > (p999 - p1) * 0.05

    return mode_value, high_value, valid


def _apply_modal_stretch_cp(
    samp_gpu,
    mode_value: float,
):
    """
    GPU version of modal contrast stretch.

    Subtracts mode (camera offset) and clips negatives to 0.

    Parameters
    ----------
    samp_gpu : cupy.ndarray
        1D array of sampled pixel values on GPU
    mode_value : float
        Mode value to subtract (camera offset)

    Returns
    -------
    stretched : cupy.ndarray
        Stretched sample array on GPU (float64, values >= 0)
    """
    import cupy as cp

    stretched = samp_gpu.astype(cp.float64) - mode_value
    return cp.maximum(stretched, 0)


def _compute_robust_threshold_cp(
    vol_gpu,
    min_foreground_fraction: float = 0.0001,
    max_foreground_fraction: float = 0.20,
    target_foreground_fraction: float = 0.12,
    mad_multiplier: float = 5.0,
    verbose: bool = True,
    modal_stretch_enable: bool = True,
    modal_stretch_high_percentile: float = 99.9,
    br_subtracted: bool = False,
    roi_percentile_value: float | None = None,
) -> tuple[float, str, dict]:
    """
    GPU version of robust threshold calculation for sparse foreground volumes.

    Implements the same strategies as calculate_robust_threshold() but using CuPy:
    1. Gap Detection: Find valley between background and foreground histogram peaks
    2. Percentile-based: Use 97th-99th percentile when MAD is too small
    3. Background Statistics: background_median + k*MAD
    4. True Otsu: threshold_otsu on CPU (pulled from GPU sample)

    Parameters
    ----------
    vol_gpu : cupy.ndarray
        Volume on GPU
    min_foreground_fraction : float, optional
        Minimum acceptable foreground fraction (default: 0.0001 = 0.01%)
    max_foreground_fraction : float, optional
        Maximum acceptable foreground fraction (default: 0.20 = 20%)
    target_foreground_fraction : float, optional
        Preferred foreground fraction for candidate selection (default: 0.12 = 12%)
    mad_multiplier : float, optional
        Multiplier for MAD in background statistics method (default: 5.0)
    verbose : bool, optional
        Whether to log detailed threshold detection info (default: True)

    Returns
    -------
    threshold : float
        Calculated threshold value
    method_used : str
        Name of the method that produced the threshold
    debug_info : dict
        Dictionary containing all computed statistics for debugging
    """
    # Validate user percentile up-front — see calculate_robust_threshold() for
    # rationale. We don't want the generic outer except below to convert a
    # misconfiguration into a silent 95th-percentile fallback. Runs before the
    # cupy import so callers see the validation error even when CuPy is absent.
    if roi_percentile_value is not None:
        _validate_roi_percentile_value(roi_percentile_value)

    import cupy as cp

    debug_info: dict[str, Any] = {}

    try:
        samp: _ArraySample | _CountedSample
        if isinstance(vol_gpu, ZSlabSource):
            # Read in slabs: the same sample, counted on the host.
            samp = _threshold_sample(vol_gpu).astype(np.float64)
            n_samples = len(samp)
            if n_samples == 0:
                return 0.0, "failed", debug_info
        else:
            # Sample ~2% of voxels for efficiency (on GPU)
            samp_gpu = vol_gpu[::3, ::4, ::4].ravel()
            n_samples = int(samp_gpu.size)

            if n_samples == 0:
                return 0.0, "failed", debug_info

            # Transfer sample to CPU for complex operations
            samp = _ArraySample(cp.asnumpy(samp_gpu).astype(np.float64))

        # =====================================================================
        # BR-subtracted overrides: background≈0, skip modal stretch, tighter selection
        # =====================================================================
        if br_subtracted:
            modal_stretch_enable = False
            max_foreground_fraction = max(max_foreground_fraction, 0.20)

        # =====================================================================
        # Optional Modal Contrast Stretching (removes camera offset)
        # =====================================================================
        mode_value = 0.0  # Track for threshold conversion at end
        if modal_stretch_enable:
            mode_value, stretch_high, stretch_valid = _compute_modal_stretch_params(
                samp, high_percentile=modal_stretch_high_percentile
            )
            debug_info["modal_stretch_mode"] = mode_value
            debug_info["modal_stretch_high"] = stretch_high
            debug_info["modal_stretch_valid"] = stretch_valid

            if stretch_valid:
                samp = samp.stretched(mode_value)
                if verbose:
                    logger.info(
                        f"Modal contrast stretch (GPU): mode={mode_value:.1f} (camera offset), "
                        f"p{modal_stretch_high_percentile}={stretch_high:.1f}"
                    )
            else:
                mode_value = 0.0  # Reset so we don't convert threshold back
                if verbose:
                    logger.warning(
                        f"Modal stretch skipped (invalid params): mode={mode_value:.1f}, high={stretch_high:.1f}"
                    )

        # =====================================================================
        # Strategy B: Background Statistics
        # =====================================================================
        p50 = float(samp.percentile(50))
        background_values = samp.at_most(p50)

        if len(background_values) > 0:
            bg_median = float(background_values.median())
            bg_mad = float(background_values.abs_dev(bg_median).median())
            bg_stats_threshold = bg_median + mad_multiplier * bg_mad
        else:
            bg_median = p50
            bg_mad = 0.0
            bg_stats_threshold = p50

        debug_info["background_median"] = bg_median
        debug_info["background_mad"] = bg_mad
        debug_info["background_stats_threshold"] = bg_stats_threshold

        # =====================================================================
        # Check if MAD is too small (uniform background) - use percentile instead
        # =====================================================================
        mad_too_small = bg_mad < (bg_median * 0.01) if bg_median > 0 else bg_mad < 5
        percentile_threshold = None

        if mad_too_small:
            # BR-subtracted data has background near zero, so a lower starting
            # percentile captures more real signal (important for Z-extent at
            # high laser powers where dim tissue tails are still meaningful).
            if br_subtracted:
                safety_pcts = [95.0, 97.0, 98.0, 99.0, 99.5]
            else:
                safety_pcts = [97.0, 98.0, 99.0, 99.5]

            # Honor the user's roi_percentile_value (from the UI / CSV) when
            # provided. If it yields fg_frac above the cap, relax the cap
            # locally so the user's explicit setting wins; otherwise fall
            # through to the safety percentiles.
            if roi_percentile_value is not None:
                user_pct = _validate_roi_percentile_value(roi_percentile_value)
                user_thr = float(samp.percentile(user_pct))
                user_fg_frac = samp.frac_above(user_thr)
                if user_fg_frac > max_foreground_fraction:
                    relaxed_cap = min(0.6, user_fg_frac + 0.01)
                    if verbose:
                        logger.info(
                            f"  User roi_percentile_value={user_pct} yields fg={user_fg_frac * 100:.2f}% "
                            f"(> {max_foreground_fraction * 100:.0f}% cap); relaxing cap to "
                            f"{relaxed_cap * 100:.1f}% to honor user setting"
                        )
                    max_foreground_fraction = relaxed_cap
                percentile_threshold = user_thr
                debug_info["percentile_used"] = user_pct
            else:
                for pct in safety_pcts:
                    pct_thr = float(samp.percentile(pct))
                    pct_fg_frac = samp.frac_above(pct_thr)
                    if pct_fg_frac <= max_foreground_fraction:
                        percentile_threshold = pct_thr
                        debug_info["percentile_used"] = pct
                        break
                if percentile_threshold is None:
                    percentile_threshold = float(samp.percentile(99.5))
                    debug_info["percentile_used"] = 99.5

        debug_info["mad_too_small"] = mad_too_small
        debug_info["percentile_threshold"] = percentile_threshold

        # =====================================================================
        # Strategy C: True Otsu threshold
        # =====================================================================
        try:
            otsu_threshold = float(samp.otsu())
        except Exception:
            otsu_threshold = float(samp.percentile(95))

        debug_info["otsu_threshold"] = otsu_threshold

        # =====================================================================
        # Strategy A: Gap Detection (histogram valley between peaks)
        # =====================================================================
        gap_threshold = None
        try:
            from scipy.ndimage import gaussian_filter1d
            from scipy.signal import find_peaks

            data_min, data_max = float(samp.min()), float(samp.max())
            if data_max > data_min:
                n_bins = min(256, max(64, int((data_max - data_min) / 100)))
                hist, bin_edges = samp.histogram(n_bins)
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

                hist_smooth = gaussian_filter1d(hist.astype(float), sigma=2)
                peaks, _ = find_peaks(hist_smooth, height=n_samples * 0.001)

                debug_info["histogram_peaks"] = [float(bin_centers[p]) for p in peaks] if len(peaks) > 0 else []

                if len(peaks) >= 2:
                    peak_heights = hist_smooth[peaks]
                    sorted_peak_indices = np.argsort(peak_heights)[::-1]
                    top_two_peaks = sorted(peaks[sorted_peak_indices[:2]])

                    valley_region = hist_smooth[top_two_peaks[0] : top_two_peaks[1] + 1]
                    if len(valley_region) > 0:
                        valley_idx = top_two_peaks[0] + np.argmin(valley_region)
                        gap_threshold = float(bin_centers[valley_idx])
                        debug_info["peak_positions"] = [float(bin_centers[p]) for p in top_two_peaks]
        except Exception as e:
            debug_info["gap_detection_error"] = str(e)

        debug_info["gap_threshold"] = gap_threshold

        # =====================================================================
        # Select best threshold
        # =====================================================================
        candidates = []

        # Skip gap detection for BR-subtracted data: contrast stretch creates
        # artificial bimodal noise structure, gap finds noise valley not signal
        if gap_threshold is not None and gap_threshold > bg_stats_threshold and not br_subtracted:
            fg_frac = samp.frac_above(gap_threshold)
            candidates.append(("gap_detection", gap_threshold, fg_frac))

        # Add percentile threshold if MAD was too small (prioritize over Otsu)
        if percentile_threshold is not None:
            fg_frac_pct = samp.frac_above(percentile_threshold)
            candidates.append(("percentile", percentile_threshold, fg_frac_pct))

        fg_frac_otsu = samp.frac_above(otsu_threshold)
        candidates.append(("otsu", otsu_threshold, fg_frac_otsu))

        # Add background stats threshold (only if MAD was reasonable)
        if not mad_too_small:
            fg_frac_bg = samp.frac_above(bg_stats_threshold)
            candidates.append(("background_stats", bg_stats_threshold, fg_frac_bg))

        debug_info["candidates"] = candidates

        selected_threshold, selected_method, selected_frac = _select_robust_threshold_candidate(
            candidates=candidates,
            min_foreground_fraction=min_foreground_fraction,
            max_foreground_fraction=max_foreground_fraction,
            target_foreground_fraction=target_foreground_fraction,
        )

        debug_info["selected_threshold"] = selected_threshold
        debug_info["selected_method"] = selected_method
        debug_info["selected_foreground_fraction"] = selected_frac

        # =====================================================================
        # Verbose logging
        # =====================================================================
        if verbose:
            logger.info("=" * 60)
            logger.info("ROI Threshold Detection (GPU Robust Method):")
            if br_subtracted:
                logger.info("  Mode: BR-subtracted (modal stretch skipped, higher percentiles)")
            logger.info(f"  Sample size: {n_samples:,} voxels")
            logger.info(f"  Background estimate: median={bg_median:.1f}, MAD={bg_mad:.1f}")
            if mad_too_small:
                logger.info(f"  MAD too small ({bg_mad:.1f} < {bg_median * 0.01:.1f}), using percentile method")
                if percentile_threshold is not None:
                    logger.info(
                        f"  Percentile threshold ({debug_info.get('percentile_used', 97)}th): {percentile_threshold:.1f}"
                    )
            else:
                logger.info(f"  Background+{mad_multiplier}*MAD threshold: {bg_stats_threshold:.1f}")
            logger.info(f"  True Otsu threshold: {otsu_threshold:.1f}")
            if gap_threshold is not None:
                logger.info(f"  Gap (valley) threshold: {float(gap_threshold):.1f}")
                if "peak_positions" in debug_info:
                    peaks = [int(p) for p in debug_info["peak_positions"]]
                    logger.info(f"  Histogram peaks at: {peaks}")
            else:
                logger.info("  Gap detection: no clear bimodal peaks found")
            logger.info("-" * 40)
            logger.info("  Candidates (method, threshold, fg_frac):")
            for name, thr, frac in candidates:
                marker = (
                    " <-- SELECTED" if (float(thr) == float(selected_threshold) and name in selected_method) else ""
                )
                logger.info(f"    {name}: {float(thr):.1f} (fg={float(frac) * 100:.2f}%){marker}")
            logger.info("-" * 40)
            logger.info(
                f"  SELECTED: {selected_method} = {float(selected_threshold):.1f} "
                f"(foreground fraction: {float(selected_frac) * 100:.2f}%)"
            )

        # =====================================================================
        # Convert threshold back to original scale if modal stretch was applied
        # =====================================================================
        if mode_value > 0:
            original_threshold = selected_threshold + mode_value
            debug_info["threshold_before_mode_add"] = selected_threshold
            debug_info["threshold_after_mode_add"] = original_threshold
            if verbose:
                logger.info(
                    f"  Threshold converted: {selected_threshold:.1f} + mode({mode_value:.1f}) = {original_threshold:.1f}"
                )
            selected_threshold = original_threshold

        if verbose:
            logger.info("=" * 60)

        return selected_threshold, selected_method, debug_info

    except Exception as e:
        logger.error(f"GPU robust threshold calculation failed: {e}")
        debug_info["error"] = str(e)
        # Fallback to percentile
        try:
            import cupy as cp

            if isinstance(vol_gpu, ZSlabSource):
                counts = roi_streaming.volume_counts(vol_gpu)
                fallback = float(
                    roi_streaming.cupy_percentile_of_order_statistics(counts.n, 95, counts.kth, vol_gpu.dtype, cp)
                )
            else:
                fallback = float(cp.percentile(vol_gpu, 95))
        except Exception:
            fallback = 0.0
        debug_info["fallback_percentile_95"] = fallback
        return fallback, "percentile_fallback", debug_info


def _slicewise_threshold_cp(vol_gpu) -> float:
    """
    Guard against out-of-focus / dim Z-planes.

    Computes Otsu threshold on every 8th slice, returns the MINIMUM.
    This ensures threshold is never below the best in-focus plane.

    Parameters
    ----------
    vol_gpu : cupy.ndarray
        Volume on GPU

    Returns
    -------
    min_threshold : float
        Minimum slice-wise threshold

    Notes
    -----
    Original implementation: lines 1132-1145
    """
    import cupy as cp
    from skimage.filters import threshold_otsu

    idx = range(0, vol_gpu.shape[0], max(1, vol_gpu.shape[0] // 8))
    thresholds = []

    for z in idx:
        sl = cp.asnumpy(vol_gpu[z])
        if sl.max() > sl.min():
            thresholds.append(threshold_otsu(sl))

    return min(thresholds) if thresholds else 0.0


# =============================================================================
# Adaptive Z-Extent Threshold
# =============================================================================


def _compute_adaptive_z_threshold(nz_fracs: np.ndarray) -> float:
    """Compute adaptive Z-extent threshold from per-slice signal fractions.

    Uses 75th percentile of nonzero fractions as reference tissue signal,
    then sets threshold at 10% of that reference. Clamped to [0.5%, 5%].

    For BR-subtracted data with true signal ~8.5%: threshold = 0.85%.
    For high-signal data with tissue ~20%: threshold = 2% (same as before).
    """
    nonzero = nz_fracs[nz_fracs > 0]
    if len(nonzero) == 0:
        return 0.02
    reference = float(np.percentile(nonzero, 75))
    adaptive = 0.10 * reference
    return max(0.005, min(0.05, adaptive))


# Above this share of passing slices the flat Z cutoff has discriminated nothing, so it sits
# below the background floor rather than on the tissue edge. Matches the same 0.95 test
# _find_z_bounds_from_signal_profile applies to its own phase 1.
_FLAT_Z_CUTOFF_INDISCRIMINATE = 0.95


def _flat_threshold_z_bounds(nz_fracs: np.ndarray, label: str = "ROI") -> tuple[int, int] | None:
    """Z bounds from the per-slice signal profile for NOT-BR-subtracted volumes.

    Normally the flat adaptive cutoff (:func:`_compute_adaptive_z_threshold`, 10% of the p75
    tissue signal) plus the highest-signal contiguous run. That cutoff is anchored to the
    TISSUE level and never measures the background floor, so on a hazy stack — where every
    plane carries a few percent of above-threshold pixels — it passes every slice and the
    extent is the whole stack by construction. Seen on a 153-plane acquisition: cutoff 2.65%,
    153/153 passing, ``Z[0:153]``, no crop, while the object in fact ended near plane 70.

    When the cutoff discriminates nothing, hand off to the profile detector the BR-subtracted
    path already uses: its phase 2 subtracts a per-edge baseline before looking for the tissue
    edge, which is exactly the nonzero-floor case, and its ``preserve_edge`` guards keep the
    full range when the stack boundary really does carry tissue-level signal.

    Returns ``None`` when no slice passes at all, so the caller can fall back as it did before.
    """
    adaptive = _compute_adaptive_z_threshold(nz_fracs)
    passing = nz_fracs > adaptive
    n_pass, n = int(passing.sum()), len(nz_fracs)
    logger.info(f"{label}: Adaptive Z threshold={adaptive:.2%}, passing={n_pass}/{n} slices")
    if not passing.any():
        return None
    if n_pass >= _FLAT_Z_CUTOFF_INDISCRIMINATE * n:
        logger.info(
            f"{label}: flat Z cutoff passes {n_pass}/{n} slices, so it is below the background "
            f"floor rather than at the tissue edge; switching to baseline-aware profile detection"
        )
        return _find_z_bounds_from_signal_profile(nz_fracs, dropoff_fraction=0.05)
    # The highest-signal run plus every comparable one, so a detached bright-debris slice near
    # the stack top cannot inflate z1 while a second cell layer is not dropped.
    return _dominant_signal_run(passing, nz_fracs, max_gap=max(2, n // 40), label=label)


# A z-run is kept, together with the strongest one, when its integrated signal is at least
# this share of the strongest run's. On the 100 published Fig 2/3 stacks the specimen runs
# that the single-run rule discarded carried 24.5%, 39.9% and 86.8% of the kept run's signal
# (F2-H-S21, F2-H-S12, F3-L-S24, each losing to a haze slab at the stack end), while edge
# slivers and debris carried <= 1.2%.
_Z_RUN_KEEP_FRACTION = 0.20
# A discarded run carrying at least this share is large enough to hold cells, so dropping it
# is a warning rather than an info line.
_Z_RUN_WARN_FRACTION = 0.05
# Signal share cannot tell a specimen from out-of-focus glow: on those stacks the glow runs
# carried 3.8-91.8% of the strongest run's signal. All 14 of them shared one shape the specimen
# runs never had: the run touches the last (or first) plane, its occupancy peaks there, and it
# rises toward that end (edge slice 7.6-91x the run's inner end). Such a run only enters the
# bounds when it is the strongest; a layer that merely touches the stack end, without that
# rise, is kept like any other.
_Z_RUN_EDGE_PEAK_FRACTION = 0.9
_Z_RUN_EDGE_RISE = 3.0
# Largest share of the baseline-corrected phase-1 signal the edge-aware phase may cut off the
# side opposite a preserved edge that holds the profile's peak (see
# _find_z_bounds_from_signal_profile): floor trims measured <= 7.2%, specimen losses 25-41%.
_Z_EDGE_CUT_MAX_SHARE = 0.15


def _dominant_signal_run(
    above: np.ndarray, weights: np.ndarray, max_gap: int = 0, label: str = "ROI"
) -> tuple[int, int]:
    """Return the Z bounds of the highest-signal above-cutoff run and every comparable run.

    Splits the boolean per-slice ``above`` mask into runs, bridging gaps of at
    most ``max_gap`` consecutive False slices (a debounce for dim interphase
    slices so they do not fragment a real object), and scores each run by its
    integrated ``weights`` (object content, e.g. occupancy fraction).

    The bounds span the strongest run and every run carrying at least
    ``_Z_RUN_KEEP_FRACTION`` of its signal, except a run that rises to a stack
    end (out-of-focus glow, see ``_Z_RUN_EDGE_RISE``). Scoring by
    integrated signal rather than peak amplitude excludes bright debris: a
    narrow speck near the top of the stack can out-peak a dim interphase object
    yet carries little total signal, so a detached debris run separated by a real
    empty gap is dropped and cannot inflate the detected Z extent. Keeping only
    the single strongest run dropped whole cell layers instead: two specimens (or
    tiled copies) separated by more than ``max_gap`` empty planes, or a colony
    below a brighter full-frame haze slab, lost everything but one run, with no
    log line. Discarding a run of at least ``_Z_RUN_KEEP_FRACTION`` (glow), or
    of at least ``_Z_RUN_WARN_FRACTION`` that is not glow, is a warning.

    Parameters
    ----------
    above : np.ndarray
        Boolean per-slice above-cutoff (object-content) mask, in Z-order.
    weights : np.ndarray
        Per-slice signal used to score runs (same length as ``above``), e.g. the
        smoothed occupancy profile.
    max_gap : int
        Maximum number of consecutive below-cutoff slices to bridge before a run
        is considered ended.
    label : str
        Prefix for the log lines.

    Returns
    -------
    z0, z1 : int
        Bounds (z1 exclusive). Returns (0, len(above)) if no slice is above.
    """
    nz = len(above)
    if nz == 0:
        return 0, 0

    runs: list[tuple[int, int, float]] = []  # (start, stop-exclusive, integrated weight)
    run_start: int | None = None
    run_end = 0
    gap = 0
    for z in range(nz):
        if above[z]:
            if run_start is None:
                run_start = z
            run_end = z
            gap = 0
        elif run_start is not None:
            gap += 1
            if gap > max_gap:
                runs.append((run_start, run_end + 1, float(np.sum(weights[run_start : run_end + 1]))))
                run_start = None
                gap = 0
    if run_start is not None:
        runs.append((run_start, run_end + 1, float(np.sum(weights[run_start : run_end + 1]))))

    if not runs:
        return 0, nz

    best = max(runs, key=lambda r: r[2])  # first of equals, as before

    def _edge_glow(a: int, b: int) -> bool:
        """The run touches a stack end, peaks there and rises toward it (out-of-focus glow)."""
        peak = float(np.max(weights[a:b]))
        for edge, inner, touches in ((weights[b - 1], weights[a], b == nz), (weights[a], weights[b - 1], a == 0)):
            if touches and edge >= _Z_RUN_EDGE_PEAK_FRACTION * peak and edge >= _Z_RUN_EDGE_RISE * inner:
                return True
        return False

    kept = [r for r in runs if r is best or (r[2] >= _Z_RUN_KEEP_FRACTION * best[2] and not _edge_glow(r[0], r[1]))]
    z0, z1 = min(r[0] for r in kept), max(r[1] for r in kept)
    if len(kept) > 1:
        logger.info(
            f"{label}: keeping {len(kept)} z-runs separated by more than {max_gap} empty slices, "
            f"each >= {_Z_RUN_KEEP_FRACTION:.0%} of the strongest run's signal: "
            + ", ".join(f"Z[{a}:{b}] ({w / best[2]:.0%})" for a, b, w in kept)
            + f" -> Z[{z0}:{z1}]"
        )
    for a, b, w in runs:
        if a >= z0 and b <= z1:
            continue
        share = w / best[2] if best[2] > 0 else 0.0
        glow = _edge_glow(a, b)
        if share >= _Z_RUN_KEEP_FRACTION or (share >= _Z_RUN_WARN_FRACTION and not glow):
            reason = (
                "its occupancy rises to the stack end like out-of-focus glow"
                if glow
                else f"that is below the {_Z_RUN_KEEP_FRACTION:.0%} keep share"
            )
            logger.warning(
                f"{label}: discarding z-run Z[{a}:{b}] ({b - a} slices) outside Z[{z0}:{z1}]: it carries "
                f"{share:.1%} of the strongest run's signal and {reason}. If it holds cells they are "
                f"outside the ROI; check the volume, or disable the ROI for this stack."
            )
        else:
            kind = "edge glow" if glow else "debris"
            logger.info(f"{label}: discarding z-run Z[{a}:{b}] ({share:.1%} of the strongest run's signal, {kind})")
    return z0, z1


def _find_z_bounds_from_signal_profile(nz_fracs: np.ndarray, dropoff_fraction: float = 0.05) -> tuple[int, int]:
    """Find Z bounds from per-slice signal profile using relative dropoff detection.

    Two-phase algorithm:
    Phase 1: Simple cutoff at dropoff_fraction of peak signal (existing method).
    Phase 2: If Phase 1 selects >=95% of slices, use an edge-aware baseline
             method to remove a nonzero top/bottom floor before detecting the
             tissue edge.
    Phase 3: If needed, use gradient-based knee detection on the baseline-
             corrected profile to find where signal transitions from tissue
             core to scattering tail.

    Parameters
    ----------
    nz_fracs : np.ndarray
        Per-slice signal fractions (shape: (nz,)), in Z-order.
    dropoff_fraction : float
        Fraction of peak signal to use as cutoff (default: 0.05 = 5%).
        Lower values capture more of gradual signal tails (e.g. spheroid tops).

    Returns
    -------
    z0, z1 : int
        Z bounds (z1 exclusive). Returns (0, len(nz_fracs)) if detection fails.
    """
    nz = len(nz_fracs)
    if nz == 0:
        return 0, 0

    from scipy.ndimage import gaussian_filter1d

    smoothed = gaussian_filter1d(nz_fracs.astype(float), sigma=2)

    # --- Phase 1: Existing cutoff method ---
    n_peak = max(3, nz // 10)
    peak_indices = np.argsort(smoothed)[-n_peak:]
    reference = float(np.median(smoothed[peak_indices]))

    if reference <= 0:
        return 0, nz

    cutoff = dropoff_fraction * reference
    above = smoothed >= cutoff

    if not np.any(above):
        return 0, nz

    # Restrict to the strongest above-cutoff run and every comparable one (see
    # _dominant_signal_run), instead of the global first/last above-cutoff slice.
    # A short below-cutoff dropout (dim interphase slices) is bridged via a
    # debounce, but a small detached debris blob separated from the object by a
    # real empty gap is dropped so it cannot push z1 tens of slices past the top.
    max_gap = max(2, nz // 40)
    z0, z1 = _dominant_signal_run(above, smoothed, max_gap=max_gap, label="GPU ROI")

    logger.info(
        f"GPU ROI: Z-profile dropoff detection: reference={reference:.2%}, "
        f"cutoff={cutoff:.2%} ({dropoff_fraction:.0%} of peak), "
        f"Z=[{z0}:{z1}] ({z1 - z0} slices, dominant run, gap<={max_gap})"
    )

    # If the top boundary is a smooth, slowly decaying tail rather than an
    # abrupt cutoff, recover a modest number of slices beyond the raw cutoff.
    # This handles BR-subtracted spheroids whose upper boundary tapers just
    # below the phase-1 threshold.
    if 0 < z1 < nz:
        tail_floor = max(0.5 * cutoff, 0.50 * float(smoothed[z1 - 1]))
        max_tail_extend = min(24, max(8, nz // 12))
        z1_tail = z1
        for z in range(z1, min(nz, z1 + max_tail_extend)):
            if float(smoothed[z]) < tail_floor:
                break
            z1_tail = z + 1
        if z1_tail > z1:
            logger.info(
                f"GPU ROI: Extending Z tail beyond cutoff: "
                f"boundary={float(smoothed[z1 - 1]):.2%}, floor={tail_floor:.2%}, "
                f"Z=[{z0}:{z1_tail}] (+{z1_tail - z1} slices)"
            )
            z1 = z1_tail

    # If Phase 1 produced a meaningful crop (<95% of slices), use it
    if (z1 - z0) < nz * 0.95:
        return z0, z1

    # --- Phase 2: Edge-aware baseline detection ---
    logger.info(
        f"GPU ROI: Z-profile cutoff selects {z1 - z0}/{nz} slices "
        f"(floor signal > {cutoff:.2%}), switching to edge-aware detection"
    )

    peak_center = int(np.argmax(smoothed))
    edge_window = max(5, nz // 20)
    left_edge_fraction = max(0.15, dropoff_fraction * 3.0)
    right_edge_fraction = max(0.10, dropoff_fraction * 2.0)
    min_valid_width = max(10, int(nz * 0.15))
    preserve_edge_fraction = 0.60

    left_baseline = float(np.median(smoothed[:edge_window]))
    right_baseline = float(np.median(smoothed[-edge_window:]))
    left_edge_ratio = left_baseline / reference if reference > 0 else 0.0
    right_edge_ratio = right_baseline / reference if reference > 0 else 0.0
    left_delta = np.maximum(smoothed[: peak_center + 1] - left_baseline, 0.0)
    right_delta = np.maximum(smoothed[peak_center:] - right_baseline, 0.0)

    z0_edge = 0
    z1_edge = nz
    left_dynamic = float(left_delta.max()) if left_delta.size else 0.0
    right_dynamic = float(right_delta.max()) if right_delta.size else 0.0

    if left_dynamic > 1e-10:
        left_thresh = left_edge_fraction * left_dynamic
        left_above = np.where(left_delta >= left_thresh)[0]
        if len(left_above) > 0:
            z0_edge = int(left_above[0])

    if right_dynamic > 1e-10:
        right_thresh = right_edge_fraction * right_dynamic
        right_above = np.where(right_delta >= right_thresh)[0]
        if len(right_above) > 0:
            z1_edge = peak_center + int(right_above[-1]) + 1

    # If the stack boundary itself still carries substantial signal relative
    # to the tissue core, preserve that edge instead of trimming it.
    preserve_left = left_edge_ratio >= preserve_edge_fraction
    preserve_right = right_edge_ratio >= preserve_edge_fraction

    # When the profile's peak sits inside a preserved edge (out-of-focus glow rising to the
    # stack end), that edge sets the dynamic range and the opposite edge's 15%-of-dynamic
    # threshold can land inside it: F2-H-S11, F2-H-S15 and F3-L-S14 kept only the top glow slab
    # and dropped the specimen below it, cutting 25-41% of the baseline-corrected signal of the
    # phase-1 run. Where a peak in a preserved edge is just tissue reaching the stack end, the
    # same cut trims floor slices (<= 7.2% of that signal on the published Fig 2/3 stacks). So
    # when the cut would discard at least _Z_EDGE_CUT_MAX_SHARE, keep phase 1's bound on that
    # side; the gradient phase would chase the same peak, so stop here.
    peak_in_right_edge = preserve_right and not preserve_left and peak_center >= nz - edge_window
    peak_in_left_edge = preserve_left and not preserve_right and peak_center < edge_window
    if peak_in_right_edge or peak_in_left_edge:
        if peak_in_right_edge:
            corrected = np.maximum(smoothed[z0:z1] - left_baseline, 0.0)
            cut = corrected[: max(0, z0_edge - z0)]
            z0_keep, z1_keep = z0, nz
        else:
            corrected = np.maximum(smoothed[z0:z1] - right_baseline, 0.0)
            cut = corrected[max(0, z1_edge - z0) :]
            z0_keep, z1_keep = 0, z1
        total = float(corrected.sum())
        cut_share = float(cut.sum()) / total if total > 0 else 0.0
        if cut_share >= _Z_EDGE_CUT_MAX_SHARE:
            logger.warning(
                f"GPU ROI: Z-profile peak lies in the preserved {'top' if peak_in_right_edge else 'bottom'} edge "
                f"(peak at z={peak_center}), and the edge-aware cut Z=[{z0_edge}:{z1_edge}] would discard "
                f"{cut_share:.0%} of the signal; keeping the cutoff bound instead: Z=[{z0_keep}:{z1_keep}]"
            )
            return z0_keep, z1_keep

    if preserve_left:
        z0_edge = 0
    if preserve_right:
        z1_edge = nz

    z0_edge = max(0, z0_edge)
    z1_edge = min(nz, z1_edge)
    edge_width = z1_edge - z0_edge

    logger.info(
        "GPU ROI: Z-profile edge-aware detection: "
        f"left_baseline={left_baseline:.2%} ({left_edge_ratio:.0%} of ref), "
        f"right_baseline={right_baseline:.2%} ({right_edge_ratio:.0%} of ref), "
        f"left_thresh={left_edge_fraction:.0%}dyn, right_thresh={right_edge_fraction:.0%}dyn, "
        f"Z=[{z0_edge}:{z1_edge}] ({edge_width} slices)"
    )

    if preserve_left or preserve_right:
        preserved = []
        if preserve_left:
            preserved.append("bottom")
        if preserve_right:
            preserved.append("top")
        logger.info("GPU ROI: Preserving stack edge(s) due to strong boundary signal: " + ", ".join(preserved))

    if preserve_left and preserve_right:
        logger.info("GPU ROI: Both stack edges retain strong signal; using full Z range")
        return 0, nz

    if min_valid_width <= edge_width < nz * 0.98:
        return z0_edge, z1_edge

    if edge_width < min_valid_width:
        logger.warning(
            f"GPU ROI: Edge-aware method produced narrow Z-range "
            f"[{z0_edge}:{z1_edge}] ({edge_width} slices), trying gradient detection"
        )
    else:
        logger.info(f"GPU ROI: Edge-aware method still selects {edge_width}/{nz} slices, trying gradient detection")

    # --- Phase 3: Gradient-based knee detection ---
    corrected = np.maximum(smoothed - min(left_baseline, right_baseline), 0.0)
    smax = float(corrected.max())
    if smax < 1e-10:
        # Truly flat profile — no boundary to detect
        logger.info("GPU ROI: Z-profile is flat, using full Z range")
        return 0, nz

    normalized = corrected / smax

    # First derivative of the normalized profile, smoothed to remove noise
    grad = np.gradient(normalized)
    grad_smooth = gaussian_filter1d(grad, sigma=2)

    # --- Left side (z0): find where signal starts rising significantly ---
    z0_grad = 0
    left_region = grad_smooth[: peak_center + 1]
    if len(left_region) > 2:
        max_left_grad = float(np.max(left_region))
        if max_left_grad > 0:
            grad_thresh = 0.2 * max_left_grad  # 20% of peak gradient
            left_above = np.where(left_region >= grad_thresh)[0]
            if len(left_above) > 0:
                z0_grad = int(left_above[0])

    # --- Right side (z1): find where signal stops falling significantly ---
    z1_grad = nz
    right_region = grad_smooth[peak_center:]
    if len(right_region) > 2:
        min_right_grad = float(np.min(right_region))
        if min_right_grad < 0:
            grad_thresh = 0.2 * min_right_grad  # 20% of peak negative gradient
            right_below = np.where(right_region <= grad_thresh)[0]
            if len(right_below) > 0:
                z1_grad = peak_center + int(right_below[-1]) + 1

    z0_grad = max(0, z0_grad)
    z1_grad = min(nz, z1_grad)

    if preserve_left:
        z0_grad = 0
    if preserve_right:
        z1_grad = nz

    grad_width = z1_grad - z0_grad

    # Safety: if gradient produces a very narrow range, prefer the edge-aware result
    if grad_width < min_valid_width:
        logger.warning(f"GPU ROI: Gradient method produced narrow Z-range [{z0_grad}:{z1_grad}] ({grad_width} slices)")
        if min_valid_width <= edge_width < nz:
            logger.info("GPU ROI: Falling back to edge-aware Z-range")
            return z0_edge, z1_edge
        return 0, nz

    # Safety: if still nearly full stack, prefer the edge-aware result if it is tighter
    if grad_width > nz * 0.95:
        logger.info(f"GPU ROI: Gradient method still selects {grad_width}/{nz} slices")
        if min_valid_width <= edge_width < grad_width:
            logger.info("GPU ROI: Using tighter edge-aware Z-range instead of full stack")
            return z0_edge, z1_edge
        return 0, nz

    logger.info(
        f"GPU ROI: Z-profile gradient detection: "
        f"Z=[{z0_grad}:{z1_grad}] ({grad_width} slices), "
        f"peak_center={peak_center}"
    )
    return z0_grad, z1_grad


def _select_br_subtracted_z_bounds(
    primary_nz_fracs: np.ndarray,
    combined_nz_fracs: np.ndarray | None = None,
    dropoff_fraction: float = 0.05,
    max_extra_extension_slices: int = 20,
    suspicious_extra_gap_slices: int = 30,
) -> tuple[int, int]:
    """Resolve BR-subtracted Z bounds while limiting extra-channel dominance.

    The primary channel should drive the main colony extent. Extra Z channels are
    helpful for recovering dim boundary slices, but in some scenes they create a
    broad haze floor that pushes the combined Z-profile far above the visually
    meaningful top boundary. When the combined profile exceeds the primary-only
    extent by a large margin, cap the extra-channel contribution to a modest
    extension instead of letting it dominate the crop.
    """
    primary_z0, primary_z1 = _find_z_bounds_from_signal_profile(primary_nz_fracs, dropoff_fraction=dropoff_fraction)

    if combined_nz_fracs is None:
        return primary_z0, primary_z1

    combined_z0, combined_z1 = _find_z_bounds_from_signal_profile(combined_nz_fracs, dropoff_fraction=dropoff_fraction)

    extra_gain = combined_z1 - primary_z1
    if extra_gain > suspicious_extra_gap_slices:
        capped_z1 = min(combined_z1, primary_z1 + max_extra_extension_slices)
        logger.info(
            "GPU ROI: Combined-channel Z extent exceeds primary by "
            f"{extra_gain} slices (primary={primary_z1}, combined={combined_z1}); "
            f"capping to {capped_z1}"
        )
        combined_z1 = capped_z1

    return min(primary_z0, combined_z0), combined_z1


# =============================================================================
# Z-Edge Extension for Dim Boundary Slices
# =============================================================================


def _extend_z_bounds_for_dim_slices(
    volume,
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    max_extend_slices: int = 10,
    low_threshold_mad_multiplier: float = 2.0,
) -> tuple[int, int]:
    """Extend Z bounds to include dim-but-real boundary slices.

    After ROI detection finds z0/z1 using a global threshold, dim slices
    at the boundaries may be excluded. This checks slices just beyond the
    detected boundary using a much lower threshold (background median + 2*MAD)
    to capture dim-but-real data.

    Works with both numpy and cupy arrays via xp abstraction.

    Parameters
    ----------
    volume : ndarray
        Full 3D volume (Z, Y, X) — numpy or cupy.
    z0, z1 : int
        Current detected Z bounds (z1 is exclusive).
    y0, y1, x0, x1 : int
        Current detected XY bounds (used to focus signal check).
    max_extend_slices : int
        Maximum slices to extend in each direction (default: 10).
    low_threshold_mad_multiplier : float
        Multiplier for MAD to compute low threshold (default: 2.0).

    Returns
    -------
    new_z0, new_z1 : int
        Extended Z bounds.
    """
    xp = get_array_module_from_array(volume)

    # VRAM-safe background stats: subsample with strides on GPU (no ravel/copy).
    # Samples ~5 Z slices with 8x XY stride → tiny array (~60KB vs ~1GB).
    n_sample_slices = min(5, z1 - z0)
    if n_sample_slices == 0:
        return z0, z1

    z_step = max(1, (z1 - z0) // n_sample_slices)
    sample = volume[z0:z1:z_step, y0:y1:8, x0:x1:8].ravel()
    if sample.size == 0:
        return z0, z1

    bg_median = float(xp_median(sample))
    mad = float(xp_median(xp.abs(sample.astype(xp.float64) - bg_median)))

    if mad < 1.0:
        # Very uniform background — use a small absolute offset
        low_threshold = bg_median + 10.0
    else:
        low_threshold = bg_median + low_threshold_mad_multiplier * mad

    # A slice must have at least this fraction of pixels above threshold
    min_signal_fraction = 0.001  # 0.1% of the XY ROI area
    xy_area = (y1 - y0) * (x1 - x0)
    if xy_area <= 0:
        return z0, z1

    # Extend z1 upward (toward top of stack)
    # Per-slice comparison + sum is VRAM-safe (~15MB temporary per slice)
    new_z1 = z1
    for z in range(z1, min(volume.shape[0], z1 + max_extend_slices)):
        slice_roi = volume[z, y0:y1, x0:x1]
        signal_frac = float(xp_sum(slice_roi > low_threshold)) / xy_area
        if signal_frac >= min_signal_fraction:
            new_z1 = z + 1
        else:
            break  # stop at first truly empty slice

    # Extend z0 downward (toward bottom of stack)
    new_z0 = z0
    for z in range(z0 - 1, max(-1, z0 - max_extend_slices - 1), -1):
        slice_roi = volume[z, y0:y1, x0:x1]
        signal_frac = float(xp_sum(slice_roi > low_threshold)) / xy_area
        if signal_frac >= min_signal_fraction:
            new_z0 = z
        else:
            break

    if new_z0 != z0 or new_z1 != z1:
        logger.info(
            f"Z-edge extension: Z[{z0}:{z1}] -> Z[{new_z0}:{new_z1}] "
            f"(low_threshold={low_threshold:.1f}, min_signal_frac={min_signal_fraction})"
        )

    return new_z0, new_z1


# The XY corners outside the box measure the background: a specimen seldom fills them. A corner
# rectangle needs at least this many pixels per plane to count.
_EDGE_MIN_CORNER_PIXELS = 64
# A plane beyond the box is tissue when its share of pixels above the low threshold is at least
# this fraction of the box's own share ...
_EDGE_REL_OCCUPANCY = 0.10
# ... and at least this many times the corners' share (the background's rate) ...
_EDGE_NOISE_MULT = 4.0
# ... and never below this share.
_EDGE_ABS_FLOOR = 0.001
# When the corners clear the low threshold at this share of the box's rate or more, background
# and tissue cannot be told apart at that threshold, and the box is left as detected.
_EDGE_MAX_NOISE_SHARE = 0.25


def _extend_bounds_for_dim_edges(
    volume, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int
) -> tuple[int, int, int, int, int, int]:
    """Grow every face of the box through dim but real tissue.

    The box comes from a threshold set by the brightest structures (Otsu over a sparse
    membrane label lands far above dim tissue), so dim edges of a specimen fall outside it.
    On a CAAX spheroid the box stopped at Z 130 of 153 and 40-85 px short of the tissue in
    X while every plane down to the last still had 48% of its area in dim tissue: the
    Z-only extension stopped after its 10-slice cap and never looked at X or Y. A box that
    is too large costs time; one that is too small silently drops cells.

    Each face moves outward one plane at a time while that plane's share of pixels above
    the low threshold (background median + 2 MAD, as in the Z-only extension) stays at
    least ``_EDGE_REL_OCCUPANCY`` of the box's share and ``_EDGE_NOISE_MULT`` times the
    background's share, measured in the XY corners. That needs a background that clears
    the threshold far less often than tissue does; when the corners are inside the box or
    too busy (``_EDGE_MAX_NOISE_SHARE``), the box is returned unchanged. Faces only move
    outward, so the result is never smaller than the detector's own box.
    """

    def _unchanged() -> tuple[int, int, int, int, int, int]:
        return z0, z1, y0, y1, x0, x1

    if isinstance(volume, roi_streaming.DeviceView) or z1 <= z0 or y1 <= y0 or x1 <= x0:
        return _unchanged()
    xp = get_array_module_from_array(volume)
    Z, Y, X = (int(n) for n in volume.shape)
    zs = max(1, (z1 - z0) // 16)
    sample = volume[z0:z1:zs, y0:y1:8, x0:x1:8].ravel()
    if sample.size == 0:
        return _unchanged()
    bg_median = float(xp_median(sample))
    mad = float(xp_median(xp.abs(sample.astype(xp.float64) - bg_median)))
    low = bg_median + 10.0 if mad < 1.0 else bg_median + 2.0 * mad

    def share(key) -> float:
        part = volume[key]
        return float(xp_sum(part > low)) / max(1, int(part.size))

    box_share = share((slice(z0, z1, zs), slice(y0, y1, 4), slice(x0, x1, 4)))
    # The four rectangles between the frame's corners and the box's: outside the box by construction,
    # and empty of a rounded specimen. Each must hold a usable sample.
    corners = [
        (ys, xsl)
        for ys in (slice(0, y0), slice(y1, Y))
        for xsl in (slice(0, x0), slice(x1, X))
        if (ys.stop - ys.start) * (xsl.stop - xsl.start) >= _EDGE_MIN_CORNER_PIXELS
    ]
    if not corners or box_share <= 0:
        logger.info("Dim-edge extension: no background corner outside the box to measure; box unchanged")
        return _unchanged()
    # Over the box's own Z range and at its XY stride: a bright plane elsewhere in the stack says nothing
    # about this box, and a full-stack corner of a large streamed volume would not fit in memory.
    noise = float(
        np.median(
            [
                share((slice(z0, z1, zs), slice(ys.start, ys.stop, 4), slice(xsl.start, xsl.stop, 4)))
                for ys, xsl in corners
            ]
        )
    )
    if noise >= _EDGE_MAX_NOISE_SHARE * box_share:
        logger.info(
            f"Dim-edge extension: background clears the low threshold ({noise:.2%}) too often next to "
            f"the box ({box_share:.2%}) to tell tissue from it; box unchanged"
        )
        return _unchanged()
    floor = max(_EDGE_ABS_FLOOR, _EDGE_NOISE_MULT * noise, _EDGE_REL_OCCUPANCY * box_share)

    b = [z0, z1, y0, y1, x0, x1]
    for _ in range(8):  # a moved face changes the extent the others are measured over
        before = list(b)
        while b[1] < Z and share((b[1], slice(b[2], b[3]), slice(b[4], b[5]))) >= floor:
            b[1] += 1
        while b[0] > 0 and share((b[0] - 1, slice(b[2], b[3]), slice(b[4], b[5]))) >= floor:
            b[0] -= 1
        while b[3] < Y and share((slice(b[0], b[1]), b[3], slice(b[4], b[5]))) >= floor:
            b[3] += 1
        while b[2] > 0 and share((slice(b[0], b[1]), b[2] - 1, slice(b[4], b[5]))) >= floor:
            b[2] -= 1
        while b[5] < X and share((slice(b[0], b[1]), slice(b[2], b[3]), b[5])) >= floor:
            b[5] += 1
        while b[4] > 0 and share((slice(b[0], b[1]), slice(b[2], b[3]), b[4] - 1)) >= floor:
            b[4] -= 1
        if b == before:
            break
    if b != [z0, z1, y0, y1, x0, x1]:
        logger.info(
            f"Dim-edge extension: Z[{z0}:{z1}] Y[{y0}:{y1}] X[{x0}:{x1}] -> "
            f"Z[{b[0]}:{b[1]}] Y[{b[2]}:{b[3]}] X[{b[4]}:{b[5]}] (low_threshold={low:.1f}, "
            f"plane share >= {floor:.2%}; box {box_share:.1%}, background {noise:.3%})"
        )
    return b[0], b[1], b[2], b[3], b[4], b[5]


# =============================================================================
# Object-count Z-extent (robust to autofluorescence / out-of-focus haze)
# =============================================================================


def _object_count_threshold(vol) -> tuple[float | None, str]:
    """Threshold for the per-slice object count, and the method that produced it.

    NOT ``calculate_optimal_threshold(method="robust")``. That accepts
    :func:`calculate_robust_threshold`'s adaptive low-contrast branch, which on a
    low-contrast stack appends the 85th percentile — 15% of every voxel called
    foreground — and that candidate then wins selection for being nearest the 12%
    target. At 15% foreground, 30-4000 px components form on essentially every slice,
    so :func:`_object_count_per_slice`'s count never falls to zero and the Z extent is
    always the full stack. Reasonable for the XY footprint, wrong by construction here,
    where the count falling to zero IS the boundary signal.

    So this suppresses that ONE branch (``low_contrast_percentiles=False``) and changes
    nothing else. An earlier attempt tightened ``max_foreground_fraction`` to 0.08
    instead, on the reasoning that all four adaptive percentiles yield >= 15%
    foreground. It excluded them, but it also excluded ``gap_detection`` — the true
    background/foreground valley — on any volume whose real foreground exceeds ~8%,
    i.e. the ordinary colony case the 0.12 default exists for. The fixed p97 safety
    percentile then won and landed inside the object's bright core, collapsing the Z
    extent to a plane or two; ``crop_min_roi_z`` re-expanded that to a centred 10-plane
    crop, so it discarded real object slices silently. Same defect class, opposite sign.

    Do NOT pass ``br_subtracted=True`` through here without re-checking this: it forces
    ``max_foreground_fraction`` to at least 0.20 (see :func:`calculate_robust_threshold`),
    which would readmit the adaptive percentiles by another route.
    """
    thr, method, _debug = calculate_robust_threshold(vol, verbose=False, low_contrast_percentiles=False)
    return thr, method


def _object_count_per_slice(vol, thr, min_area: int, max_area: int, use_gpu: bool, z_chunk: int = 64):
    """Per-slice count of *compact* bright connected components (area in
    ``[min_area, max_area]``). Diffuse autofluorescence/scatter forms no such compact
    objects, so — unlike a pixel-fraction — this count falls to zero at the true object
    boundary. ``thr`` is either a scalar or a per-slice (Z,) threshold array. Returns (Z,) int32.

    Computed on the CPU (scipy) even when ``use_gpu`` is set: the cupyx.scipy.ndimage
    connected-components path (``label`` with a custom 3D structure + its labeled
    reductions/indexing) triggers a data-dependent ``cudaErrorIllegalAddress`` on
    Blackwell sm_120 + cupy-cuda13x that poisons the whole process CUDA context, so
    every subsequent crop position then fails. The illegal access is unrecoverable
    without a process restart, so a per-volume try/except cannot rescue it — the only
    fix is to not issue the fragile kernels. scipy per-slice 2D labeling is reliable and
    the volume here is small relative to the raw ND2 read. ``use_gpu``/``z_chunk`` are
    accepted for call-site compatibility; set ``crop_z_obj_count=false`` to skip entirely.
    A :class:`~bfs2.io.zslab_source.ZSlabSource` is read a slab at a time.
    """
    from scipy import ndimage as ndi

    Z = int(vol.shape[0])
    thr_z = np.asarray(thr, np.float32)
    if thr_z.ndim == 0:
        thr_z = np.full(Z, float(thr_z), np.float32)
    counts = np.zeros(Z, np.int32)
    if isinstance(vol, ZSlabSource):
        slabs = vol.iter_slabs(roi_streaming.roi_slab_planes(vol))
    else:
        slabs = iter([(0, Z, vol.get() if hasattr(vol, "get") else np.asarray(vol))])
    for z0, _, planes in slabs:
        for i, plane in enumerate(planes):
            z = z0 + i
            lab, n = ndi.label(plane > float(thr_z[z]))
            if n:
                sizes = np.bincount(lab.ravel())[1:]
                counts[z] = int(np.sum((sizes >= min_area) & (sizes <= max_area)))
    return counts


def _object_count_z_bounds(
    volumes,
    min_area: int,
    max_area: int,
    min_count: int,
    use_gpu: bool,
    pad: int = 0,
    diag_tag: str | None = None,
    diag_dir: str | None = None,
    min_count_frac: float = 0.0,
    out_stats: dict | None = None,
) -> tuple[int, int] | None:
    """(z0, z1) Z-extent from the per-slice compact-object count, combined (max) across
    ``volumes`` (each thresholded at its own global robust threshold). ``z1`` is stop-exclusive.
    Returns ``None`` if no slice clears the count floor. ``pad`` extends both bounds (clamped).

    A slice is inside the extent when its count reaches
    ``max(min_count, ceil(min_count_frac * peak_count))``. The absolute ``min_count`` alone is
    not enough: on a real 153-plane stack the object occupied Z 0-70 with 8-78 objects per
    slice, while the 82 empty planes past it still produced a stray 1-4 objects on 23 of them.
    With ``min_count=1`` the single object on plane 152 set the far bound and the extent became
    the whole stack — no Z crop at all. The relative floor scales with how dense the sample is,
    which a fixed count cannot: the same absolute floor that removes this noise would erase a
    sparse field entirely. It degrades safely, since a low peak drives the floor back to
    ``min_count``. On that stack the resulting bound is flat for any floor from 5 to 8 objects
    (fractions 0.08-0.15), so the extent is not sensitive to the exact value.

    The ``volumes`` are the black-reference-subtracted Z-detect channels (ROI + nuclei etc.) — a
    single channel alone misses objects the other resolves, so passing all configured channels is
    what makes the deep Z-extent match. When ``diag_dir`` is set and ``diag_tag`` given, saves the
    per-slice thresholds/counts to ``<dir>/<diag_tag>.npz`` so the Z-extent detection can be
    replayed and tuned offline on real volumes.

    When ``out_stats`` is given it receives ``counts`` (the combined per-slice count) and
    ``level`` (the in-extent floor), which the granular-scatter fallback in
    :func:`_bandpass_blob_z_bounds` needs to recognise the scatter signature."""
    counts = None
    # Only the volumes that produced a threshold, so the diagnostic dump can zip them
    # against per_vol_thr positionally. Zipping the ORIGINAL volumes would pair vol{i}
    # with another channel's threshold once any volume is skipped, and silently drop the
    # last one — and the dump exists to replay the Z extent offline, so a mismatched
    # threshold there is worse than no dump at all.
    kept_volumes = []
    per_vol_thr = []
    methods = []
    for vol in volumes:
        thr, method = _object_count_threshold(vol)
        if thr is None:
            continue
        methods.append(f"{round(float(thr), 1)} via {method}")
        kept_volumes.append(vol)
        per_vol_thr.append(np.full(int(vol.shape[0]), float(thr), np.float32))
        c = _object_count_per_slice(vol, float(thr), min_area, max_area, use_gpu)
        counts = c if counts is None else np.maximum(counts, c)
    if counts is None:
        return None
    peak = int(counts.max())
    level = max(int(min_count), int(np.ceil(max(0.0, float(min_count_frac)) * peak)))
    if out_stats is not None:
        out_stats["counts"] = counts
        out_stats["level"] = level
    idx = np.nonzero(counts >= level)[0]
    if len(idx) == 0:
        return None
    Z = len(counts)
    z0, z1 = max(0, int(idx[0]) - int(pad)), min(Z, int(idx[-1]) + 1 + int(pad))
    detail = (
        f"{len(idx)} of {Z} slices with >= {level} object(s) of {min_area}-{max_area} px "
        f"(floor: min_count={min_count}, {min_count_frac:.0%} of peak={peak}); "
        f"first={int(idx[0])} last={int(idx[-1])}, pad={pad}, thresholds=[{', '.join(methods)}]"
    )
    if z0 == 0 and z1 == Z:
        # Test the RETURNED bounds, not `idx`: with the shipped pad=4 the extent still
        # covers the stack whenever the count only zeroes out on the outermost few
        # slices, and keying on idx would stay silent for exactly that case. Report what
        # was observed rather than asserting "every slice" — two isolated detections at
        # the stack ends produce this too, and that is edge debris, not a bad threshold.
        logger.warning(
            f"Object-count Z-extent covers the FULL stack Z[0:{Z}] — no Z crop. Objects were "
            f"found within {pad} slice(s) of both ends, so no boundary was detected: either the "
            f"threshold sits in the background or the object fills the acquired range ({detail}). "
            f"Set BFS_CROP_DIAG_DIR to dump the per-slice counts for tuning."
        )
    else:
        logger.info(f"Object-count Z-extent: Z[{z0}:{z1}] of {Z} ({detail})")
    _dump_object_count_diag(diag_tag, kept_volumes, per_vol_thr, counts, z0, z1, min_area, max_area, diag_dir)
    return z0, z1


_BANDPASS_MIN_NOISE_SIGMA = 0.5  # half an intensity step; see _bandpass_blob_count_per_slice


def _bandpass_blob_count_per_slice(
    vol,
    use_gpu: bool,
    sigma_fine: float = 2.0,
    sigma_coarse: float = 8.0,
    k_sigma: float = 4.0,
    min_area: int = 80,
) -> np.ndarray:
    """Per-slice count of nucleus-scale blobs in a band-passed slice, normalized to that slice's noise.

    The tissue-vs-scatter discriminator for :func:`_object_count_z_bounds` (issue #540). On a
    granular-scatter plate (3500008806) the tissue's far side is an out-of-focus glow whose shot
    noise, thresholded globally, breaks into ~1000-1900 components of 30-100 px on EVERY slice —
    as many as the in-focus slices produce, with the same size and intensity distribution, so no
    per-component criterion separates them. What separates them is spatial scale: a difference of
    Gaussians (``sigma_fine`` - ``sigma_coarse`` px) keeps nucleus/membrane-sized structure and
    removes both the pixel-scale noise and the smooth glow, and each slice's DoG is then
    thresholded at ``k_sigma`` robust standard deviations (MAD) of ITSELF — so the threshold
    follows the glow down the stack instead of being one global value. Blobs of at least
    ``min_area`` px are counted. In a pure-noise slice this is ~0; in resolvable tissue it is tens
    to hundreds.

    Gaussian filtering runs on the GPU when ``use_gpu`` (CPU fallback); connected-component
    labelling always runs on the CPU, for the cudaErrorIllegalAddress reason documented on
    :func:`_object_count_per_slice`.
    """
    from scipy import ndimage as ndi

    xp, filt = np, ndi.gaussian_filter
    if use_gpu:  # pragma: no cover — CI has no CuPy/GPU
        try:
            import cupy as cp
            from cupyx.scipy import ndimage as cnd

            xp, filt = cp, cnd.gaussian_filter
        except Exception as exc:  # noqa: BLE001 — any GPU import/init failure falls back to CPU
            logger.warning(f"GPU band-pass blob count unavailable ({exc}); using CPU")
    Z = int(vol.shape[0])
    counts = np.zeros(Z, np.int32)
    for z in range(Z):
        plane = xp.asarray(vol[z], dtype=xp.float32)
        dog = filt(plane, sigma_fine) - filt(plane, sigma_coarse)
        # Floor the noise estimate at half an intensity step. A black-reference-subtracted plane
        # that is 0 except for a few nuclei has a DoG that is exactly 0 on most pixels, so its MAD
        # is 0 (or float ripple ~1e-10) -- skipping it dropped real nuclei, and a ~0 threshold
        # would count that ripple. Sub-step DoG responses cannot be signal in integer data.
        sigma = max(1.4826 * float(xp.median(xp.abs(dog - xp.median(dog)))), _BANDPASS_MIN_NOISE_SIGMA)
        mask = dog > k_sigma * sigma
        mask_cpu = mask.get() if hasattr(mask, "get") else np.asarray(mask)
        lab, n = ndi.label(mask_cpu)
        if n:
            sizes = np.bincount(lab.ravel())[1:]
            counts[z] = int(np.sum(sizes >= min_area))
    return counts


def _bandpass_blob_z_bounds(
    volumes,
    use_gpu: bool,
    object_counts,
    object_level: int,
    pad: int = 0,
    min_trim: int = 10,
    persist: int = 3,
) -> tuple[int, int] | None:
    """(z0, z1) Z-extent that trims ONLY decisive granular-scatter runs off the stack ends, or
    ``None`` when nothing qualifies (the caller then keeps the object-count extent). ``z1`` is
    stop-exclusive; ``pad`` extends the kept range (clamped).

    Called when the compact-object count spans the whole stack. A slice is *scatter* when BOTH:

    - it has no persistent nucleus-scale blob: the per-slice count of
      :func:`_bandpass_blob_count_per_slice` (max across ``volumes``) is 0 after a
      ``persist``-slice binary opening along Z. A real nucleus spans many slices at these Z steps,
      so its blobs persist; an isolated noise blob in the glow does not, and must not block the
      trim. A slice holding even one persistent blob is kept.
    - the object count still calls it occupied (``object_counts >= object_level``): the glow's
      noise grains are what put it in the object-count extent. A sparse real edge slice has few
      objects AND few blobs, so it fails this test and is kept.

    Only a contiguous run of scatter slices touching a stack end is trimmed, and only when it is
    at least ``min_trim`` slices long, so this never shaves a few sparse slices off the tissue.
    Sub-threshold data is not rescued either way: cropping into tissue is worse than keeping
    empty planes, so every ambiguity resolves to keeping the slice.
    """
    from scipy import ndimage as ndi

    counts = None
    for vol in volumes:
        c = _bandpass_blob_count_per_slice(vol, use_gpu)
        counts = c if counts is None else np.maximum(counts, c)
    if counts is None:
        return None
    Z = len(counts)
    occupied = counts >= 1
    if persist > 1:
        occupied = ndi.binary_opening(occupied, structure=np.ones(int(persist), bool))
    if not occupied.any():
        return None
    scatter = ~occupied & (np.asarray(object_counts)[:Z] >= int(object_level))

    def _run_from_start(mask) -> int:
        stops = np.nonzero(~mask)[0]
        return int(stops[0]) if len(stops) else len(mask)

    head = _run_from_start(scatter)
    tail = _run_from_start(scatter[::-1])
    z0 = head if head >= int(min_trim) else 0
    z1 = Z - tail if tail >= int(min_trim) else Z
    if (z0, z1) == (0, Z):
        logger.info(
            f"Band-pass blob fallback: no scatter run of >= {min_trim} slices at either end "
            f"(head={head}, tail={tail}); keeping the object-count extent"
        )
        return None
    z0, z1 = max(0, z0 - int(pad)), min(Z, z1 + int(pad))
    logger.info(
        f"Band-pass blob Z-extent: Z[{z0}:{z1}] of {Z} (trimmed scatter runs head={head if head >= min_trim else 0}, "
        f"tail={tail if tail >= min_trim else 0} slices with no persistent blob and >= {object_level} objects; "
        f"blob peak={int(counts.max())}, pad={pad})"
    )
    return z0, z1


def _dump_object_count_diag(diag_tag, volumes, per_vol_thr, counts, z0, z1, min_area, max_area, diag_dir=None) -> None:
    """Save the object-count detector's stats so the Z extent can be replayed and
    ``min_area``/threshold tuned offline. No-op unless both a tag and a directory are given.

    ``diag_dir`` comes from :func:`bfs2.preprocessing.crop.crop_diag_dir`, which resolves
    ``BFS_CROP_DIAG_DIR`` against the project root; the direct env read here is the
    fallback for callers that pass no directory of their own.

    Stats only by default — a few KB, which is the part worth sending to someone. Set
    ``BFS_CROP_DIAG_VOLUMES=1`` to also embed the input volumes for full offline replay;
    that is ~1.2 GB per channel on a 153 x 1952 x 1952 stack (so ~2.3 GB per scene, before
    compression), slow to write and awkward to move, hence opt-in rather than default.
    """
    import os

    diag_dir = diag_dir or os.environ.get("BFS_CROP_DIAG_DIR")
    if not (diag_dir and diag_tag):
        return
    try:
        from pathlib import Path as _P

        out = _P(diag_dir)
        out.mkdir(parents=True, exist_ok=True)
        payload: dict = {
            "counts": counts,
            "z0": np.int32(z0),
            "z1": np.int32(z1),
            "min_area": np.int32(min_area),
            "max_area": np.int32(max_area),
        }
        with_volumes = str(os.environ.get("BFS_CROP_DIAG_VOLUMES", "")).lower() in ("1", "true", "yes")
        for i, (vol, thr) in enumerate(zip(volumes, per_vol_thr, strict=False)):
            payload[f"thr{i}"] = np.asarray(thr, np.float32)
            if with_volumes and isinstance(vol, ZSlabSource):
                logger.warning(f"[crop-diag] {diag_tag}: volume {i} {vol.shape} is read in slabs; not embedding it")
            elif with_volumes:
                v = vol.get() if hasattr(vol, "get") else np.asarray(vol)
                payload[f"vol{i}"] = v.astype(np.uint16, copy=False)
        np.savez_compressed(out / f"{diag_tag}.npz", **payload)
        logger.warning(
            f"[crop-diag] saved object-count {'inputs + ' if with_volumes else ''}stats for "
            f"{diag_tag} -> {out / f'{diag_tag}.npz'}"
            f"{'' if with_volumes else ' (set BFS_CROP_DIAG_VOLUMES=1 to embed the volumes too)'}"
        )
    except Exception as exc:  # noqa: BLE001 — diagnostic is best-effort
        logger.warning(f"[crop-diag] could not save {diag_tag}: {exc}")


def _otsu_threshold_stretched(s: "np.ndarray", xp) -> float:
    """Otsu threshold (0..255 scale) of an already 0..255-stretched 2D image, GPU/CPU-agnostic."""
    hist, _ = xp.histogram(s, bins=256, range=(0.0, 256.0))
    hist = hist.astype(xp.float64)
    total = xp.maximum(hist.sum(), 1.0)
    p = hist / total
    w = xp.cumsum(p)  # class-0 weight up to each bin
    mu = xp.cumsum(p * xp.arange(256))
    mu_t = mu[-1]
    denom = w * (1.0 - w)
    sigma_b = xp.where(denom > 0, (mu_t * w - mu) ** 2 / xp.maximum(denom, 1e-12), 0.0)
    return float(xp.argmax(sigma_b))


def detect_xy_bbox_mip_otsu(
    volume: np.ndarray,
    stretch_hi_pct: float = 98.5,
    close_iter: int = 10,
    open_iter: int = 3,
    min_area: int = 4096,
    use_gpu: bool = True,
) -> tuple[int, int, int, int] | None:
    """XY bounding box from the contrast-stretched Z-MIP of the ROI (membrane) channel.

    Primary XY-crop detector (issue #540). A raw percentile/robust threshold blows the XY box up
    to the full frame on plates with granular out-of-focus scatter (bright compact specks spread
    across the whole frame at every Z). This instead:

    1. Z-max-projects the ROI channel (the membrane MIP shows the full tissue footprint).
    2. Contrast-stretches to ``[p1, p{stretch_hi_pct}]`` — a LOW high-percentile so the DIM tissue
       edge survives (blowing out the brightest ``100 - stretch_hi_pct`` % of pixels is harmless).
    3. Takes a LOW Otsu threshold (catches the dim membrane edge the detector's high threshold
       misses).
    4. ``binary_closing`` consolidates the fragmented membrane network, ``binary_opening`` drops
       isolated scatter specks, then the LARGEST connected component's bbox is the tissue extent.

    GPU-vectorized (CuPy + ``cupyx.scipy.ndimage``) with a NumPy/``scipy.ndimage`` CPU fallback.
    Returns ``(y0, y1, x0, x1)`` (half-open) or ``None`` if nothing passes.
    """

    def _run(xp, ndi) -> tuple[int, int, int, int] | None:
        if isinstance(volume, ZSlabSource):
            # max commutes with the (monotone) cast to float32: the same MIP, slab by slab.
            mip = xp.asarray(roi_streaming.slab_max(volume), dtype=xp.float32)
        else:
            v = xp.asarray(volume, dtype=xp.float32)
            mip = v.max(axis=0) if v.ndim == 3 else v.astype(xp.float32)
        lo = float(xp.percentile(mip, 1.0))
        hi = float(xp.percentile(mip, stretch_hi_pct))
        if hi <= lo:
            return None
        s = xp.clip((mip - lo) / (hi - lo) * 255.0, 0.0, 255.0)
        thr = _otsu_threshold_stretched(s, xp)
        mask = s > thr
        if not bool(mask.any()):
            return None
        # brute_force=True is REQUIRED on the GPU for iterations > 1: cupyx's
        # _binary_erosion raises NotImplementedError("only brute_force iteration has been
        # implemented") for a center-true structure otherwise, which sent every call to
        # the CPU fallback — scipy morphology over a full-frame MIP, per scene. scipy
        # accepts the same flag and its brute-force result is bit-identical to its
        # optimized border-propagation path, so passing it on both keeps one code path.
        if close_iter > 0:
            mask = ndi.binary_closing(mask, iterations=int(close_iter), brute_force=True)
        if open_iter > 0:
            mask = ndi.binary_opening(mask, iterations=int(open_iter), brute_force=True)
        lbl, n = ndi.label(mask)
        if n == 0:
            return None
        counts = xp.bincount(lbl.ravel())
        counts[0] = 0  # background
        big = int(xp.argmax(counts))
        if int(counts[big]) < min_area:
            return None
        ys, xs = xp.where(lbl == big)
        return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1

    if use_gpu:
        try:
            import cupy as cp
            import cupyx.scipy.ndimage as cp_nd

            return _run(cp, cp_nd)
        except Exception as exc:  # noqa: BLE001 — fall back to CPU on any GPU error
            logger.warning(f"GPU XY MIP-Otsu detection failed ({exc}); falling back to CPU")
    import scipy.ndimage as sp_nd

    return _run(np, sp_nd)


# Same return_mask contract as detect_roi_smart -- overloaded for the same
# reason: its caller unpacks the result two ways.
@overload
def detect_roi_gpu(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 5000,
    method: str = "robust",
    roi_top_z_include_margin: int = 2,
    roi_min_component_size: int = 5000,
    min_component_pct: float = 0.5,
    z_extra_volumes: list[np.ndarray] | None = None,
    br_subtracted: bool = False,
    roi_percentile_value: float | None = None,
    return_mask: Literal[False] = False,
) -> RoiBounds | None: ...


@overload
def detect_roi_gpu(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 5000,
    method: str = "robust",
    roi_top_z_include_margin: int = 2,
    roi_min_component_size: int = 5000,
    min_component_pct: float = 0.5,
    z_extra_volumes: list[np.ndarray] | None = None,
    br_subtracted: bool = False,
    roi_percentile_value: float | None = None,
    *,
    return_mask: Literal[True],
) -> tuple[RoiBounds | None, np.ndarray | None]: ...


def detect_roi_gpu(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 5000,
    method: str = "robust",
    roi_top_z_include_margin: int = 2,
    roi_min_component_size: int = 5000,
    min_component_pct: float = 0.5,
    z_extra_volumes: list[np.ndarray] | None = None,
    br_subtracted: bool = False,
    roi_percentile_value: float | None = None,
    return_mask: bool = False,
) -> RoiSmartResult:
    """
    GPU-accelerated ROI detection using CuPy with 3D connected components.

    Algorithm:
    1. Threshold volume to create binary foreground mask
    2. Find 3D connected components using cupyx.scipy.ndimage.label
    3. Filter components by size (voxels), keep those above threshold
    4. Compute 3D bounding box from union of valid components
    5. Return tight bounding box + padding

    Parameters
    ----------
    volume : np.ndarray or ZSlabSource
        Input 3D volume (Z,Y,X). A :class:`~bfs2.io.zslab_source.ZSlabSource` (too
        large to hold) is read in z-slabs and gives the same result.
    threshold : float or None, optional
        Manual threshold (None = auto-calculate)
    padding : tuple of int, optional
        Padding around objects (z,y,x) (default: (5,8,8))
    min_size : int, optional
        Minimum component size (default: 5000)
    method : str, optional
        Threshold method: "robust", "otsu", or "percentile" (default: "robust")
        "robust" is recommended for sparse foreground volumes (<10% foreground)
    roi_top_z_include_margin : int, optional
        Extend to top if within N slices (default: 2)
    roi_min_component_size : int, optional
        Minimum 2D component size (in pixels) to include in ROI (default: 5000).
        Components smaller than this are excluded. This allows multiple spatially
        separated nuclei/objects to be included in the ROI if each exceeds the threshold.
    z_extra_volumes : list of np.ndarray, optional
        Additional 3D volumes (Z,Y,X) from other channels to combine for Z-extent
        detection only. XY bounds are determined from the primary volume; Z bounds
        use the max per-slice signal across all channels. Useful when signal decays
        differently across Z in different channels (e.g., 488 vs 640/H2B).

    return_mask : bool, optional
        If True, return ``(roi, mask2d)`` where ``mask2d`` is the 2D foreground
        mask (full-volume Y,X coords) used for mask-aware percentile
        computation, or None when the CPU fallback path is taken. Returning the
        mask explicitly avoids a module-level global that concurrent batch
        workers would otherwise clobber (default: False).

    Returns
    -------
    roi : tuple of int or None
        (z_min, z_max, y_min, y_max, x_min, x_max) or None if detection fails.
        When ``return_mask=True`` this is instead ``(roi, mask2d)``.

    Notes
    -----
    Original implementation: lines 1147-1245

    Falls back to CPU if:
    - CuPy unavailable
    - Coverage >85% (likely background contamination)
    - Any GPU error occurs

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> roi = detect_roi_gpu(vol, padding=(1,10,10))
    >>> if roi is not None:
    ...     z0, z1, y0, y1, x0, x1 = roi
    ...     print(f"ROI: Z[{z0}:{z1}], Y[{y0}:{y1}], X[{x0}:{x1}]")
    """
    # 2D foreground mask (full-volume Y,X coords) computed on the GPU path.
    # Returned explicitly via ``return_mask`` instead of a module-level global
    # so concurrent batch workers can't clobber each other's masks (S4).
    roi_mask_2d: np.ndarray | None = None

    def _ret(roi):
        """Format the return value honoring ``return_mask``."""
        return (roi, roi_mask_2d) if return_mask else roi

    try:
        import cupy as cp
        import cupyx.scipy.ndimage as cp_nd

        # A volume too large to hold is read in slabs; every pass below then runs
        # per slab on the GPU (roi_streaming) and yields the same counts.
        streamed = isinstance(volume, ZSlabSource)
        vol: Any
        if isinstance(volume, ZSlabSource):
            vol = volume if volume.dtype == np.uint16 else volume.map(lambda s: s.astype(np.uint16), np.uint16)
        else:
            # Overlap H2D copy with later ops using non-blocking stream
            stream_h2d = cp.cuda.Stream(non_blocking=True)
            with stream_h2d:
                vol = cp.asarray(volume, dtype=cp.uint16)

            # While copy still in flight, host can compute small things
            stream_h2d.synchronize()  # Ensure data ready

        # Pick threshold based on method
        if threshold is None:
            if method == "robust":
                # Use robust threshold detection for sparse foreground.
                # Forward roi_percentile_value so the user's UI setting is
                # honored in the MAD-too-small fallback (instead of the
                # previous hardcoded 97th-percentile start).
                thr, method_used, debug_info = _compute_robust_threshold_cp(
                    vol,
                    verbose=True,
                    br_subtracted=br_subtracted,
                    roi_percentile_value=roi_percentile_value,
                )
                logger.info(f"GPU ROI using robust threshold: {thr:.1f} (via {method_used})")
            else:
                # Legacy method: min of coverage-based and slicewise Otsu
                thr_cov, _ = _compute_target_threshold_cp(vol)  # 1-8% window
                thr_slc = _slicewise_threshold_cp(vol)
                thr = min(thr_cov, thr_slc)
                logger.info(f"GPU ROI threshold: {thr:.1f} (coverage={thr_cov:.1f}, slicewise={thr_slc:.1f})")
        else:
            thr = float(threshold)
            logger.info(f"GPU ROI using manual threshold: {thr:.1f}")

        check_roi_time_budget("the foreground z-projection")
        if streamed:
            n_fg, z_count = roi_streaming.fg_projection(vol, thr, cp)
            fg = None
            fg_fraction = float(n_fg) / float(vol.size)
        else:
            with cp.cuda.Stream(non_blocking=True) as s1:
                fg = vol > thr  # Async kernel launch
            s1.synchronize()

            # Check foreground fraction - warn if too low
            fg_fraction = float(cp.sum(fg)) / float(vol.size)
        if fg_fraction < 0.0001:  # Less than 0.01% foreground
            logger.warning(
                f"ROI detection found very little foreground (fg_fraction={fg_fraction * 100:.4f}%). "
                f"Consider: (1) Select a different ROI channel, (2) Lower the threshold percentile, "
                f"(3) Use manual threshold based on histogram."
            )

        if (n_fg == 0) if streamed else not cp.any(fg):
            # Fallback: CPU ROI — forward the resolved threshold and user's
            # percentile so the retry doesn't silently recompute a different
            # threshold or drop the user's UI/CSV setting.
            return _ret(
                detect_roi_connected_components(
                    volume,
                    thr,
                    padding,
                    min_size,
                    method,
                    roi_percentile_value=roi_percentile_value if roi_percentile_value is not None else 95.0,
                    roi_top_z_include_margin=roi_top_z_include_margin,
                    min_component_pct=min_component_pct,
                    z_extra_volumes=z_extra_volumes,
                    br_subtracted=br_subtracted,
                )
            )

        # Free GPU memory pool before labeling to reduce VRAM pressure
        cp.get_default_memory_pool().free_all_blocks()

        # Z-frequency filtering → 2D labeling (milliseconds vs minutes for 3D)
        # Count how many Z-slices each (Y,X) pixel is foreground.
        # Noise pixels appear in 1-2 slices; real tissue appears in many.
        if not streamed:
            z_count = fg.sum(axis=0)  # Shape: (Y, X), dtype=int, values 0..Z

        # Require pixel to be foreground in at least 3 Z-slices (or 5% of Z depth)
        n_z = vol.shape[0]
        min_z_slices = max(3, int(n_z * 0.05))
        zmax = z_count >= min_z_slices

        logger.info(
            f"GPU ROI: Z-frequency filter: min_z_slices={min_z_slices} "
            f"(of {n_z} total), pixels passing: {int(cp.sum(zmax)):,}"
        )

        del z_count  # Free immediately

        # Morphological opening to clean up remaining noise in 2D
        try:
            zmax = cp_nd.binary_opening(zmax, iterations=1)
        except Exception:
            pass

        # 2D connected components (e.g. 1952×1952 = 3.8M pixels, milliseconds)
        lbl2, n2 = cp_nd.label(zmax)

        if n2 == 0:
            del fg, zmax
            cp.get_default_memory_pool().free_all_blocks()
            return _ret(
                detect_roi_connected_components(
                    volume,
                    thr,
                    padding,
                    min_size,
                    method,
                    roi_percentile_value=roi_percentile_value if roi_percentile_value is not None else 95.0,
                    roi_top_z_include_margin=roi_top_z_include_margin,
                    min_component_pct=min_component_pct,
                    z_extra_volumes=z_extra_volumes,
                    br_subtracted=br_subtracted,
                )
            )

        # Compute 2D component sizes
        sizes2 = cp.bincount(lbl2.ravel().astype(cp.int64))[1:]
        sizes2_cpu = sizes2.get()
        n_components = len(sizes2_cpu)
        sorted_sizes = sorted(enumerate(sizes2_cpu), key=lambda x: x[1], reverse=True)
        top_10 = sorted_sizes[: min(10, n_components)]

        # Log top 10 component sizes
        logger.info(f"GPU ROI: Found {n_components} 2D components (via Z-max projection)")
        for rank, (idx, size) in enumerate(top_10):
            label = idx + 1
            pct_of_largest = (size / top_10[0][1] * 100) if top_10[0][1] > 0 else 0
            logger.info(f"  #{rank + 1}: label={label}, size={size:,} pixels ({pct_of_largest:.1f}% of largest)")

        # Filter components using min_component_pct (relative to largest).
        # Keeps significant colony pieces while filtering noise debris.
        largest_size = sorted_sizes[0][1]
        min_relative_size = largest_size * (min_component_pct / 100.0)
        min_absolute_size = 1000  # At least 1000 pixels in 2D
        min_valid_size = max(min_relative_size, min_absolute_size)

        valid_labels = []
        for idx, size in sorted_sizes:
            if size >= min_valid_size:
                valid_labels.append(idx + 1)  # label = index + 1

        if not valid_labels:
            # Fallback to largest only
            valid_labels = [sorted_sizes[0][0] + 1]

        if len(valid_labels) > 1:
            logger.info(
                f"GPU ROI: Using {len(valid_labels)} components above "
                f"{min_component_pct}% threshold ({min_valid_size:.0f} pixels)"
            )
        else:
            logger.info(f"GPU ROI: Using largest component ({largest_size:,} pixels)")

        # Build union mask of all valid components
        mask2 = cp.zeros_like(lbl2, dtype=cp.bool_)
        for label_val in valid_labels:
            mask2 |= lbl2 == label_val

        # Save 2D mask for mask-aware percentile computation in orchestrator
        roi_mask_2d = cp.asnumpy(mask2)

        y2, x2 = cp.where(mask2)
        y0, y1 = int(y2.min()), int(y2.max()) + 1
        x0, x1 = int(x2.min()), int(x2.max()) + 1

        # Find Z extent: count foreground per slice within this component's XY footprint
        # Use the same threshold as XY detection so dim Z-boundary slices that
        # contain real signal are not missed by an overly aggressive Otsu.
        check_roi_time_budget("the per-slice foreground counts")
        if streamed:
            nz_per_slice = roi_streaming.box_slice_counts(vol, thr, (y0, y1, x0, x1), cp, uint16=False)
            xy_pixels = (y1 - y0) * (x1 - x0)
            if br_subtracted:
                primary_nz_np = cp.asnumpy(nz_per_slice).astype(float)
                logger.info(
                    f"GPU ROI: Z-profile using XY threshold: {thr:.1f} "
                    f"(consistent with XY detection for BR-subtracted data)"
                )
        elif br_subtracted:
            vol_small = vol[:, y0:y1, x0:x1]
            z_fg_profile = vol_small > thr
            nz_per_slice = cp.sum(z_fg_profile, axis=(1, 2))
            primary_nz_np = cp.asnumpy(nz_per_slice).astype(float)
            xy_pixels = z_fg_profile[0].size
            logger.info(
                f"GPU ROI: Z-profile using XY threshold: {thr:.1f} "
                f"(consistent with XY detection for BR-subtracted data)"
            )
            del vol_small, z_fg_profile
        else:
            fg_small = fg[:, y0:y1, x0:x1]
            nz_per_slice = cp.sum(fg_small, axis=(1, 2))
            xy_pixels = fg_small[0].size

        # Combine additional channels for Z-extent detection (e.g., 640/H2B)
        if z_extra_volumes:
            for z_vol in z_extra_volumes:
                if streamed or isinstance(z_vol, ZSlabSource):
                    z_src = as_zslab_source(z_vol)
                    if z_src.dtype != np.uint16:
                        z_src = z_src.map(lambda s: s.astype(np.uint16), np.uint16)
                    z_thr, z_method, _ = _compute_robust_threshold_cp(z_src, verbose=False, br_subtracted=br_subtracted)
                    logger.info(f"GPU ROI: Extra Z-channel threshold: {z_thr:.1f} (via {z_method})")
                    z_counts = roi_streaming.box_slice_counts(z_src, z_thr, (y0, y1, x0, x1), cp, uint16=False)
                    nz_per_slice = cp.maximum(nz_per_slice, z_counts)
                    continue
                z_vol_gpu = cp.asarray(z_vol, dtype=cp.uint16)
                # Each channel has different intensity — compute its own threshold
                z_thr, z_method, _ = _compute_robust_threshold_cp(z_vol_gpu, verbose=False, br_subtracted=br_subtracted)
                logger.info(f"GPU ROI: Extra Z-channel threshold: {z_thr:.1f} (via {z_method})")
                z_fg = z_vol_gpu > z_thr
                z_fg_small = z_fg[:, y0:y1, x0:x1]
                # Take max of per-slice signal counts across channels
                nz_per_slice = cp.maximum(nz_per_slice, cp.sum(z_fg_small, axis=(1, 2)))
                del z_vol_gpu, z_fg, z_fg_small
            cp.get_default_memory_pool().free_all_blocks()
            logger.info(f"GPU ROI: Combined {1 + len(z_extra_volumes)} channels for Z-extent detection")

        # Compute per-slice signal fractions for diagnostics and Z-bound detection
        nz_np = cp.asnumpy(nz_per_slice).astype(float)
        nz_fracs = nz_np / xy_pixels

        # Log per-slice signal distribution
        nonzero_fracs = nz_fracs[nz_fracs > 0]
        median_nonzero = float(np.median(nonzero_fracs)) if len(nonzero_fracs) > 0 else 0.0
        logger.info(
            f"GPU ROI: Z per-slice signal: "
            f"max={nz_fracs.max():.1%}, median(nonzero)={median_nonzero:.2%}, "
            f"nonzero={len(nonzero_fracs)}/{len(nz_fracs)} slices"
        )

        if br_subtracted:
            # After BR subtraction, background≈0 so even dim autofluorescence passes
            # any flat threshold. Use signal profile dropoff to find real tissue boundary.
            primary_nz_fracs = primary_nz_np / xy_pixels
            if z_extra_volumes:
                z0, z1 = _select_br_subtracted_z_bounds(
                    primary_nz_fracs,
                    combined_nz_fracs=nz_fracs,
                    dropoff_fraction=0.05,
                )
            else:
                z0, z1 = _find_z_bounds_from_signal_profile(primary_nz_fracs, dropoff_fraction=0.05)
        else:
            bounds = _flat_threshold_z_bounds(nz_fracs, label="GPU ROI")
            if bounds is None:
                del fg, zmax, lbl2, sizes2
                cp.get_default_memory_pool().free_all_blocks()
                return _ret(
                    detect_roi_connected_components(
                        volume,
                        thr,
                        padding,
                        min_size,
                        method,
                        roi_percentile_value=roi_percentile_value if roi_percentile_value is not None else 95.0,
                        roi_top_z_include_margin=roi_top_z_include_margin,
                        min_component_pct=min_component_pct,
                        z_extra_volumes=z_extra_volumes,
                        br_subtracted=br_subtracted,
                    )
                )
            z0, z1 = bounds

        # Free heavy GPU arrays — only vol and scalar coords needed from here
        del fg, zmax, lbl2, sizes2
        cp.get_default_memory_pool().free_all_blocks()

        # Log raw detected ROI before padding
        logger.info(f"GPU ROI raw detected bounds: Z[{z0}:{z1}], Y[{y0}:{y1}], X[{x0}:{x1}]")

        # Extend Z bounds to include dim boundary slices (skip for BR-subtracted data
        # where background is near zero and low-threshold extension is meaningless)
        if br_subtracted:
            logger.info("GPU ROI: Skipping Z-edge extension (BR-subtracted: low thresholds invalid)")
        else:
            z0, z1 = _extend_z_bounds_for_dim_slices(
                roi_streaming.DeviceView(vol, cp) if streamed else vol, z0, z1, y0, y1, x0, x1
            )

        logger.info(f"Applying ROI padding: (z={padding[0]}, y={padding[1]}, x={padding[2]})")

        # Padding + safety clip
        z0 = max(0, z0 - padding[0])

        # Include top-of-stack if within safety margin AND detected Z covers >70% of volume
        # (prevents extending small Z-ranges to the full stack due to safety margin alone)
        detected_z_frac = (z1 - z0) / volume.shape[0]
        if (
            roi_top_z_include_margin > 0
            and (volume.shape[0] - z1) <= roi_top_z_include_margin
            and detected_z_frac > 0.7
        ):
            z1 = volume.shape[0]
            logger.info(
                f"GPU ROI z1 extended to top due to safety margin "
                f"(margin={roi_top_z_include_margin}, detected_z_frac={detected_z_frac:.1%})"
            )

        z1 = min(volume.shape[0], z1 + padding[0])
        y0 = max(0, y0 - padding[1])
        y1 = min(volume.shape[1], y1 + padding[1])
        x0 = max(0, x0 - padding[2])
        x1 = min(volume.shape[2], x1 + padding[2])

        cov = ((z1 - z0) * (y1 - y0) * (x1 - x0)) / volume.size
        if cov > 0.95:
            # Near-full coverage (beads, uniform signal) — CPU connected
            # components would find millions of tiny components and still
            # return ~100% of the volume.  Skip the expensive fallback.
            logger.info(
                f"GPU ROI covers {cov:.1%} of volume (>95%), "
                "using GPU ROI directly (CPU fallback skipped — "
                "unlikely to crop further)"
            )
        elif cov > 0.85:
            # Moderate coverage — CPU 3D connected components may find
            # a tighter crop.
            logger.info(
                f"GPU ROI covers {cov:.1%} of volume (>85% threshold), "
                "falling back to CPU 3D connected components for tighter crop"
            )
            return _ret(
                detect_roi_connected_components(
                    volume,
                    thr,
                    padding,
                    min_size,
                    method,
                    roi_percentile_value=roi_percentile_value if roi_percentile_value is not None else 95.0,
                    roi_top_z_include_margin=roi_top_z_include_margin,
                    min_component_pct=min_component_pct,
                    z_extra_volumes=z_extra_volumes,
                    br_subtracted=br_subtracted,
                )
            )

        logger.info(f"GPU ROI with padding -> {(z0, z1, y0, y1, x0, x1)}  (covers {cov:.1%})")
        return _ret((z0, z1, y0, y1, x0, x1))

    except RoiTimeBudgetExceeded:
        raise
    except Exception as e:
        logger.warning(f"GPU ROI failed: {e}; falling back to CPU ROI detection")
        # Preserve the caller's configuration on exceptional retry so the
        # user's UI/CSV percentile and chosen method aren't silently dropped.
        # ``threshold`` stays None here because the exception may have fired
        # before `thr` was computed.
        return _ret(
            detect_roi_connected_components(
                volume,
                threshold,
                padding,
                min_size,
                method,
                roi_percentile_value=roi_percentile_value if roi_percentile_value is not None else 95.0,
                roi_top_z_include_margin=roi_top_z_include_margin,
                min_component_pct=min_component_pct,
                z_extra_volumes=z_extra_volumes,
                br_subtracted=br_subtracted,
            )
        )

    finally:
        # CuPy pool cleanup – avoids VRAM creep
        try:
            import cupy as cp

            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


def detect_multi_roi_gpu(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 5000,
    method: str = "robust",
    max_components: int = 4,
    multi_roi_open_radius: int = 1,
    roi_percentile_value: float = 95.0,
    roi_top_z_include_margin: int = 2,
) -> list[tuple[int, int, int, int, int, int]]:
    """
    GPU-accelerated multi-ROI (multi-colony) detection.

    Algorithm:
    1. Compute foreground mask with threshold
    2. Optional morphological opening on Z-max to break thin bridges
    3. Label 2D components in Z-max projection
    4. Sort by size, keep top N components
    5. For each component, span Z where foreground exists

    Parameters
    ----------
    volume : np.ndarray
        Input 3D volume (Z,Y,X)
    threshold : float or None, optional
        Manual threshold (None = auto-calculate)
    padding : tuple of int, optional
        Padding around objects (z,y,x) (default: (5,8,8))
    min_size : int, optional
        Minimum component size (default: 5000)
    method : str, optional
        Threshold method: "robust", "otsu", or "percentile" (default: "robust")
        "robust" is recommended for sparse foreground volumes (<10% foreground)
    max_components : int, optional
        Maximum colonies to keep (default: 4)
    multi_roi_open_radius : int, optional
        Morphological opening iterations (default: 1)
    roi_percentile_value : float, optional
        Percentile value when method="percentile" (default: 95.0)
    roi_top_z_include_margin : int, optional
        Extend to top if within N slices (default: 2)

    Returns
    -------
    rois : list of tuple
        List of (z_min, z_max, y_min, y_max, x_min, x_max) tuples

    Notes
    -----
    Original implementation: lines 1247-1320

    Falls back to CPU if GPU unavailable or errors occur.

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> rois = detect_multi_roi_gpu(vol, max_components=6)
    >>> len(rois)  # Number of detected colonies
    """
    try:
        import cupy as cp
        import cupyx.scipy.ndimage as cp_nd

        vol = cp.asarray(volume, dtype=cp.uint16)

        # Pick threshold based on method
        if threshold is None:
            if method == "robust":
                thr, method_used, _ = _compute_robust_threshold_cp(vol, verbose=True)
                logger.info(f"Multi-ROI GPU using robust threshold: {thr:.1f} (via {method_used})")
            elif method == "percentile":
                thr = float(cp.percentile(vol, float(roi_percentile_value)))
                logger.info(f"Multi-ROI GPU using percentile threshold: {thr:.1f}")
            else:
                thr = min(_compute_target_threshold_cp(vol)[0], _slicewise_threshold_cp(vol))
                logger.info(f"Multi-ROI GPU using otsu threshold: {thr:.1f}")
        else:
            thr = float(threshold)
            logger.info(f"Multi-ROI GPU using manual threshold: {thr:.1f}")

        check_roi_time_budget("the multi-ROI foreground z-projection")
        fg = vol > thr
        if not cp.any(fg):
            return detect_multi_roi_connected_components(volume, thr, padding, min_size, method, max_components)

        # Optionally break thin bridges between colonies with light morphology
        zmax = fg.max(axis=0)
        if multi_roi_open_radius and multi_roi_open_radius > 0:
            try:
                zmax = cp_nd.binary_opening(zmax, iterations=int(multi_roi_open_radius))
            except Exception:
                pass

        lbl2, n2 = cp_nd.label(zmax)
        if n2 == 0:
            return detect_multi_roi_connected_components(volume, thr, padding, min_size, method, max_components)

        sizes2 = cp.bincount(lbl2.ravel().astype(cp.int64))[1:]
        order = cp.argsort(sizes2)[::-1]

        rois = []
        for k in order[:max_components]:
            label_id = int(k) + 1
            mask2 = lbl2 == label_id
            if int(mask2.sum()) < min_size:
                continue

            y2, x2 = cp.where(mask2)
            y0, y1 = int(y2.min()), int(y2.max()) + 1
            x0, x1 = int(x2.min()), int(x2.max()) + 1

            fg_small = fg[:, y0:y1, x0:x1]
            nz_per_slice = cp.sum(fg_small, axis=(1, 2))
            nz_threshold = 0.005 * fg_small[0].size
            z_idx = cp.where(nz_per_slice > nz_threshold)[0]

            if z_idx.size == 0:
                continue

            z0, z1 = int(z_idx.min()), int(z_idx.max()) + 1

            z0 = max(0, z0 - padding[0])
            if roi_top_z_include_margin > 0 and (volume.shape[0] - z1) <= roi_top_z_include_margin:
                z1 = volume.shape[0]

            z1 = min(volume.shape[0], z1 + padding[0])
            y0 = max(0, y0 - padding[1])
            y1 = min(volume.shape[1], y1 + padding[1])
            x0 = max(0, x0 - padding[2])
            x1 = min(volume.shape[2], x1 + padding[2])

            rois.append((z0, z1, y0, y1, x0, x1))

        return rois

    except RoiTimeBudgetExceeded:
        raise
    except Exception:
        return detect_multi_roi_connected_components(volume, threshold, padding, min_size, method, max_components)


def _box_slice_counts(volume, thr, box: tuple[int, int, int, int]) -> np.ndarray:
    """``np.sum(volume[:, y0:y1, x0:x1] > thr, axis=(1, 2))``, in RAM or read in slabs."""
    y0, y1, x0, x1 = box
    if isinstance(volume, ZSlabSource):
        return roi_streaming.box_slice_counts(volume, thr, box, np, uint16=False)
    return np.sum(volume[:, y0:y1, x0:x1] > thr, axis=(1, 2))


def detect_roi_connected_components(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 100,
    method: str = "robust",
    roi_percentile_value: float = 95.0,
    roi_top_z_include_margin: int = 2,
    min_component_pct: float = 0.5,
    z_extra_volumes: list[np.ndarray] | None = None,
    br_subtracted: bool = False,
) -> tuple[int, int, int, int, int, int] | None:
    """
    CPU-based single ROI detection using connected components analysis.

    Parameters
    ----------
    volume : np.ndarray or ZSlabSource
        Input 3D volume (Z,Y,X). A :class:`~bfs2.io.zslab_source.ZSlabSource` (too
        large to hold) is read in z-slabs and gives the same result.
    threshold : float or None, optional
        Manual threshold value (None = auto-calculate)
    padding : tuple of int, optional
        Padding around detected objects (z, y, x) (default: (5,8,8))
    min_size : int, optional
        Minimum component size to consider (default: 100)
    method : str, optional
        Threshold method: "robust", "otsu", "percentile", or "manual" (default: "robust")
        "robust" is recommended for sparse foreground volumes (<10% foreground)
    roi_percentile_value : float, optional
        Percentile value when method="percentile" (default: 95.0)
    roi_top_z_include_margin : int, optional
        Extend to top if within N slices of stack top (default: 2)
    min_component_pct : float, optional
        Minimum component size as % of image (filters debris) (default: 0.5)

    Returns
    -------
    roi : tuple of int or None
        (z_min, z_max, y_min, y_max, x_min, x_max) or None if detection fails

    Notes
    -----
    Original implementation: lines 927-1063

    This is the CPU fallback for GPU ROI detection.

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> roi = detect_roi_connected_components(vol, method="robust")
    >>> if roi is not None:
    ...     print(f"ROI shape: {roi[1]-roi[0]}×{roi[3]-roi[2]}×{roi[5]-roi[4]}")
    """
    check_roi_time_budget("the CPU 3D connected components")
    try:
        logger.debug(f"Starting ROI detection: volume shape={volume.shape}, method={method}")

        # Calculate threshold if not provided with fallback validation
        if threshold is None:
            logger.debug("Calculating threshold...")
            threshold = calculate_optimal_threshold(volume, method, roi_percentile_value)

            # Validate threshold by testing if it gives reasonable component count
            if threshold is not None:
                if isinstance(volume, ZSlabSource):
                    # skimage.measure.label's default: full (26-) connectivity.
                    test_num_features = roi_streaming.components(
                        volume, threshold, full_connectivity=True, stats=False
                    ).n
                else:
                    test_binary = volume > threshold
                    from skimage.measure import label

                    test_labeled = label(test_binary)
                    test_num_features = test_labeled.max()

                if test_num_features > 100:  # Too many small components
                    logger.warning(
                        f"Primary threshold gives {test_num_features} components (too many), trying 95th percentile"
                    )
                    threshold = _volume_percentile(volume, 95)
                elif test_num_features == 0:  # No components
                    logger.warning("Primary threshold gives no components, trying 90th percentile")
                    threshold = _volume_percentile(volume, 90)

        if threshold is None:
            logger.error("Could not calculate threshold")
            return None

        logger.debug(f"Using threshold: {threshold}")

        # Create binary mask (a volume read in slabs is counted instead, slab by slab)
        logger.debug("Creating binary mask...")
        source = volume if isinstance(volume, ZSlabSource) else None
        streamed = source is not None
        if streamed:
            n_fg = roi_streaming.foreground_count(source, threshold)
        else:
            binary_mask = volume > threshold
        logger.info(
            f"ROI threshold method={method}, "
            f"percentile={roi_percentile_value if method == 'percentile' else 'n/a'}, "
            f"value={float(threshold):.2f}"
        )

        # Quick check if we have any signal
        if (n_fg == 0) if streamed else not np.any(binary_mask):
            logger.warning("No pixels above threshold, trying lower threshold")
            threshold = _volume_percentile(volume, 75)
            if streamed:
                n_fg = roi_streaming.foreground_count(source, threshold)
            else:
                binary_mask = volume > threshold
            if (n_fg == 0) if streamed else not np.any(binary_mask):
                logger.warning("Still no signal with lower threshold")
                return None

        # Check foreground fraction - warn if too low
        fg_fraction = float(n_fg if streamed else xp_sum(binary_mask)) / float(volume.size)
        if fg_fraction < 0.0001:  # Less than 0.01% foreground
            logger.warning(
                f"ROI detection found very little foreground (fg_fraction={fg_fraction * 100:.4f}%). "
                f"Consider: (1) Select a different ROI channel, (2) Lower the threshold percentile, "
                f"(3) Use manual threshold based on histogram."
            )

        logger.debug(f"Binary mask created: {n_fg if streamed else xp_sum(binary_mask)} pixels above threshold")

        # Connected components via scipy.ndimage; extract sizes and slices
        logger.debug("Finding connected components via scipy.ndimage...")
        from scipy import ndimage as ndi

        if streamed:
            comps = roi_streaming.components(source, threshold, full_connectivity=False, stats=True)
            num_features = comps.n
        else:
            labeled_mask, num_features = ndi.label(binary_mask)

        if num_features == 0:
            logger.warning("No connected components found")
            return None

        if streamed:
            sizes = comps.sizes
            slices = comps.slices()
        else:
            sizes = np.bincount(labeled_mask.ravel())
            sizes = sizes[1:]  # drop background
            slices = ndi.find_objects(labeled_mask)

        # Log component statistics for debugging
        n_components = len(sizes)
        sorted_sizes = sorted(enumerate(sizes), key=lambda x: x[1], reverse=True)
        top_10 = sorted_sizes[: min(10, n_components)]

        # Log top 10 component sizes with their labels
        logger.info(f"CPU ROI: Found {n_components} 3D components")
        for rank, (idx, size) in enumerate(top_10):
            pct_of_largest = (size / top_10[0][1] * 100) if top_10[0][1] > 0 else 0
            logger.info(f"  #{rank + 1}: idx={idx}, size={size:,} voxels ({pct_of_largest:.1f}% of largest)")

        # Filter components using RELATIVE threshold (% of largest component)
        # This is more robust than % of total volume size
        largest_size = top_10[0][1] if top_10 else 0
        min_relative_size = largest_size * (min_component_pct / 100.0)

        # Also enforce minimum absolute size to filter tiny debris
        min_absolute_size = 1000  # At least 1000 voxels
        min_valid_size = max(min_relative_size, min_absolute_size)

        logger.info(
            f"CPU ROI: Filter threshold = {min_valid_size:.0f} voxels "
            f"({min_component_pct:.1f}% of largest={largest_size:,})"
        )

        # Find valid components (above minimum size)
        valid_components = []
        for idx, size in enumerate(sizes):
            if slices[idx] is not None and size >= min_valid_size:
                valid_components.append((idx, size, slices[idx]))

        # Sort by size descending
        valid_components.sort(key=lambda x: x[1], reverse=True)
        n_valid = len(valid_components)
        n_filtered = n_components - n_valid

        if n_valid > 0:
            logger.info(f"CPU ROI: Keeping {n_valid} components, filtered out {n_filtered} small ones")
            for idx, size, _ in valid_components[:5]:
                logger.info(f"  Keeping: idx={idx}, size={size:,} voxels")

            # Get union bounding box of ALL valid components
            z_coords = []
            y_coords = []
            x_coords = []
            total_valid_voxels = 0

            for _idx, size, slc in valid_components:
                z_coords.extend([slc[0].start, slc[0].stop])
                y_coords.extend([slc[1].start, slc[1].stop])
                x_coords.extend([slc[2].start, slc[2].stop])
                total_valid_voxels += size

            logger.info(f"CPU ROI: Union of {n_valid} components = {total_valid_voxels:,} voxels")
        else:
            # Fallback: use largest
            biggest_idx, biggest_size = top_10[0] if top_10 else (0, 0)
            biggest_slc = slices[biggest_idx]
            logger.warning(
                f"CPU ROI: No components above min size {min_valid_size:.0f}. "
                f"Using largest: {biggest_size:,} voxels. Consider lowering threshold."
            )

            if biggest_slc is None:
                logger.warning("Selected component has no valid slice")
                return None

            z_coords = [biggest_slc[0].start, biggest_slc[0].stop]
            y_coords = [biggest_slc[1].start, biggest_slc[1].stop]
            x_coords = [biggest_slc[2].start, biggest_slc[2].stop]

        # Log raw detected bounds before padding
        raw_z_min, raw_z_max = min(z_coords), max(z_coords)
        raw_y_min, raw_y_max = min(y_coords), max(y_coords)
        raw_x_min, raw_x_max = min(x_coords), max(x_coords)
        logger.info(
            f"CPU ROI raw detected bounds: Z[{raw_z_min}:{raw_z_max}], Y[{raw_y_min}:{raw_y_max}], X[{raw_x_min}:{raw_x_max}]"
        )

        # Refine Z bounds with extra channels (mirrors GPU approach lines 1477-1530)
        if z_extra_volumes:
            xy_pixels = max((raw_y_max - raw_y_min) * (raw_x_max - raw_x_min), 1)

            # Count primary channel signal per Z-slice within XY ROI
            box = (raw_y_min, raw_y_max, raw_x_min, raw_x_max)
            nz_per_slice = _box_slice_counts(volume, threshold, box).astype(float)
            primary_nz_fracs = nz_per_slice / xy_pixels

            # Combine with extra channels
            for z_vol in z_extra_volumes:
                z_thr = calculate_optimal_threshold(z_vol, method="robust")
                if z_thr is not None:
                    nz_per_slice = np.maximum(nz_per_slice, _box_slice_counts(z_vol, z_thr, box).astype(float))
                    logger.info(f"CPU ROI: Extra Z-channel threshold: {z_thr:.1f}")
            logger.info(f"CPU ROI: Combined {1 + len(z_extra_volumes)} channels for Z-extent")

            # Recompute Z bounds from combined signal profile
            nz_fracs = nz_per_slice / xy_pixels
            if br_subtracted:
                raw_z_min, raw_z_max = _select_br_subtracted_z_bounds(
                    primary_nz_fracs,
                    combined_nz_fracs=nz_fracs,
                    dropoff_fraction=0.05,
                )
            else:
                bounds = _flat_threshold_z_bounds(nz_fracs, label="CPU ROI")
                if bounds is not None:
                    raw_z_min, raw_z_max = bounds
            logger.info(f"CPU ROI Z-bounds after extra channels: Z[{raw_z_min}:{raw_z_max}]")

        # Extend Z bounds to include dim boundary slices (skip for BR-subtracted)
        if br_subtracted:
            logger.info("CPU ROI: Skipping Z-edge extension (BR-subtracted: low thresholds invalid)")
        else:
            raw_z_min, raw_z_max = _extend_z_bounds_for_dim_slices(
                volume, raw_z_min, raw_z_max, raw_y_min, raw_y_max, raw_x_min, raw_x_max
            )

        logger.info(f"Applying ROI padding: (z={padding[0]}, y={padding[1]}, x={padding[2]})")

        # Calculate bounding box with padding (using extended z bounds)
        z_min = max(0, raw_z_min - padding[0])
        z_max = min(volume.shape[0], raw_z_max + padding[0])
        y_min = max(0, min(y_coords) - padding[1])
        y_max = min(volume.shape[1], max(y_coords) + padding[1])
        x_min = max(0, min(x_coords) - padding[2])
        x_max = min(volume.shape[2], max(x_coords) + padding[2])

        # Include top-of-stack if within safety margin
        if roi_top_z_include_margin > 0 and (volume.shape[0] - z_max) <= roi_top_z_include_margin:
            z_max = volume.shape[0]
            logger.info(f"ROI z_max extended to top due to safety margin (margin={roi_top_z_include_margin})")

        roi = (z_min, z_max, y_min, y_max, x_min, x_max)
        roi_shape = (z_max - z_min, y_max - y_min, x_max - x_min)

        # Validate ROI quality - ensure it's not covering the entire volume
        volume_coverage = (roi_shape[0] * roi_shape[1] * roi_shape[2]) / (
            volume.shape[0] * volume.shape[1] * volume.shape[2]
        )

        logger.info(f"ROI detected: {roi}")
        logger.info(f"ROI shape: {roi_shape} (covers {volume_coverage:.1%} of volume)")

        if volume_coverage > 0.8:
            logger.warning(
                f"CPU ROI covers {volume_coverage:.1%} of volume - may be too large for effective optimization"
            )

        return roi

    except Exception as e:
        logger.error(f"Error in ROI detection: {e}")
        import traceback

        logger.debug(f"ROI detection traceback: {traceback.format_exc()}")
        return None


def detect_multi_roi_connected_components(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 100,
    method: str = "robust",
    max_components: int = 4,
    roi_percentile_value: float = 95.0,
    roi_top_z_include_margin: int = 2,
) -> list[tuple[int, int, int, int, int, int]]:
    """
    CPU-based multi-ROI detection.

    Returns a list of ROIs (z0,z1,y0,y1,x0,x1) for the largest components.

    Parameters
    ----------
    volume : np.ndarray
        Input 3D volume (Z,Y,X)
    threshold : float or None, optional
        Manual threshold (None = auto-calculate)
    padding : tuple of int, optional
        Padding around objects (z, y, x) (default: (5,8,8))
    min_size : int, optional
        Minimum component size (default: 100)
    method : str, optional
        Threshold method: "robust", "otsu", "percentile", or "manual" (default: "robust")
        "robust" is recommended for sparse foreground volumes (<10% foreground)
    max_components : int, optional
        Maximum colonies to keep (default: 4)
    roi_percentile_value : float, optional
        Percentile value when method="percentile" (default: 95.0)
    roi_top_z_include_margin : int, optional
        Extend to top if within N slices (default: 2)

    Returns
    -------
    rois : list of tuple
        List of (z_min, z_max, y_min, y_max, x_min, x_max) tuples

    Notes
    -----
    Original implementation: lines 1065-1112

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> rois = detect_multi_roi_connected_components(vol, max_components=6, method="robust")
    >>> len(rois)  # Number of detected colonies
    """
    check_roi_time_budget("the multi-ROI CPU 3D connected components")
    try:
        # Reuse core of single-ROI path
        if threshold is None:
            threshold = calculate_optimal_threshold(volume, method, roi_percentile_value)
            if threshold is None:
                return []

        binary_mask = volume > threshold
        if not np.any(binary_mask):
            return []

        from scipy import ndimage as ndi

        check_roi_time_budget("the multi-ROI CPU 3D labeling")
        labeled_mask, num_features = ndi.label(binary_mask)

        if num_features == 0:
            return []

        sizes = np.bincount(labeled_mask.ravel())
        sizes = sizes[1:]
        slices = ndi.find_objects(labeled_mask)

        # Keep components by size
        keep = [(i, sz) for i, sz in enumerate(sizes) if sz >= min_size and slices[i] is not None]
        if not keep:
            return []

        keep_sorted = sorted(keep, key=lambda t: t[1], reverse=True)[:max_components]

        rois = []
        for i, _ in keep_sorted:
            slc = slices[i]
            z_min = max(0, slc[0].start - padding[0])
            z_max = min(volume.shape[0], slc[0].stop + padding[0])
            y_min = max(0, slc[1].start - padding[1])
            y_max = min(volume.shape[1], slc[1].stop + padding[1])
            x_min = max(0, slc[2].start - padding[2])
            x_max = min(volume.shape[2], slc[2].stop + padding[2])

            if roi_top_z_include_margin > 0 and (volume.shape[0] - z_max) <= roi_top_z_include_margin:
                z_max = volume.shape[0]

            rois.append((z_min, z_max, y_min, y_max, x_min, x_max))

        return rois

    except RoiTimeBudgetExceeded:
        raise
    except Exception:
        return []


# The return SHAPE is chosen by `return_mask`, so callers unpack it two
# different ways: six bounds when False, `(bounds, mask)` when True. Without
# these overloads every call site sees the whole union and both unpacks are
# errors -- which is what steps.py, orchestrator.py and this module's own
# caller were reporting.
def _detect_roi_smart_unextended(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 100,
    method: str = "robust",
    gpu_roi_detection: bool = True,
    roi_percentile_value: float = 95.0,
    roi_top_z_include_margin: int = 2,
    roi_min_component_size: int = 5000,
    z_extra_volumes: list[np.ndarray] | None = None,
    br_subtracted: bool = False,
    return_mask: bool = False,
) -> RoiSmartResult:
    """
    Smart ROI detection that automatically chooses between GPU and CPU.

    Parameters
    ----------
    volume : np.ndarray
        Input 3D volume (Z,Y,X)
    threshold : float or None, optional
        Manual threshold (None = auto-calculate)
    padding : tuple of int, optional
        Padding around objects (z, y, x) (default: (5,8,8))
    min_size : int, optional
        Minimum component size (default: 100)
    method : str, optional
        Threshold method: "robust", "otsu", "percentile", or "manual" (default: "robust")
        "robust" is recommended for sparse foreground volumes (<10% foreground)
    gpu_roi_detection : bool, optional
        Attempt GPU detection first (default: True)
    roi_percentile_value : float, optional
        Percentile value when method="percentile" (default: 95.0)
    roi_top_z_include_margin : int, optional
        Extend to top if within N slices (default: 2)
    roi_min_component_size : int, optional
        Minimum 2D component size (in pixels) to include in ROI (default: 5000).
        Components smaller than this are excluded. This allows multiple spatially
        separated nuclei/objects to be included in the ROI.
    z_extra_volumes : list of np.ndarray, optional
        Additional 3D volumes (Z,Y,X) from other channels to combine for Z-extent
        detection. XY bounds use primary volume; Z bounds use max signal across all
        channels. Useful when signal decays differently across Z in different channels.

    return_mask : bool, optional
        If True, return ``(roi, mask2d)`` where ``mask2d`` is the GPU 2D
        foreground mask (or None for CPU paths). This lets callers receive the
        mask explicitly instead of via a thread-unsafe module global (default:
        False).

    Returns
    -------
    roi : tuple of int or None
        (z_min, z_max, y_min, y_max, x_min, x_max) or None. When
        ``return_mask=True`` this is instead ``(roi, mask2d)``.

    Notes
    -----
    Original implementation: lines 1570-1589

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> roi = detect_roi_smart(vol, gpu_roi_detection=True, method="robust")
    >>> if roi is not None:
    ...     print(f"ROI detected: {roi}")
    """

    def _cpu_ret() -> RoiSmartResult:
        """CPU connected-components result, paired with a None mask if requested."""
        roi_cpu = detect_roi_connected_components(
            volume,
            threshold,
            padding,
            min_size,
            method,
            roi_percentile_value=roi_percentile_value,
            roi_top_z_include_margin=roi_top_z_include_margin,
            z_extra_volumes=z_extra_volumes,
            br_subtracted=br_subtracted,
        )
        return (roi_cpu, None) if return_mask else roi_cpu

    if gpu_roi_detection:
        try:
            import cupy  # noqa: F401

            # detect_roi_gpu mirrors this function's return_mask contract, so
            # branch on the flag rather than passing it through and re-splitting
            # the result: a runtime bool cannot select an overload, and the
            # ternary that used to do the splitting hid which shape came back.
            roi_gpu: RoiBounds | None
            mask_gpu: np.ndarray | None
            if return_mask:
                roi_gpu, mask_gpu = detect_roi_gpu(
                    volume,
                    threshold,
                    padding,
                    min_size,
                    method,
                    roi_top_z_include_margin=roi_top_z_include_margin,
                    roi_min_component_size=roi_min_component_size,
                    z_extra_volumes=z_extra_volumes,
                    br_subtracted=br_subtracted,
                    roi_percentile_value=roi_percentile_value,
                    return_mask=True,
                )
            else:
                roi_gpu = detect_roi_gpu(
                    volume,
                    threshold,
                    padding,
                    min_size,
                    method,
                    roi_top_z_include_margin=roi_top_z_include_margin,
                    roi_min_component_size=roi_min_component_size,
                    z_extra_volumes=z_extra_volumes,
                    br_subtracted=br_subtracted,
                    roi_percentile_value=roi_percentile_value,
                )
                mask_gpu = None
            if roi_gpu is None:
                logger.info("GPU ROI returned None; falling back to CPU ROI detection")
                return _cpu_ret()
            return (roi_gpu, mask_gpu) if return_mask else roi_gpu
        except ImportError:
            logger.info("CuPy not available, using CPU ROI detection")
            return _cpu_ret()
        except RoiTimeBudgetExceeded:
            raise
        except Exception as e:
            logger.warning(f"GPU ROI detection failed: {e}, falling back to CPU")
            return _cpu_ret()
    else:
        return _cpu_ret()


@overload
def detect_roi_smart(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 100,
    method: str = "robust",
    gpu_roi_detection: bool = True,
    roi_percentile_value: float = 95.0,
    roi_top_z_include_margin: int = 2,
    roi_min_component_size: int = 5000,
    z_extra_volumes: list[np.ndarray] | None = None,
    br_subtracted: bool = False,
    return_mask: Literal[False] = False,
    extend_dim_edges: bool = True,
) -> RoiBounds | None: ...


@overload
def detect_roi_smart(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 100,
    method: str = "robust",
    gpu_roi_detection: bool = True,
    roi_percentile_value: float = 95.0,
    roi_top_z_include_margin: int = 2,
    roi_min_component_size: int = 5000,
    z_extra_volumes: list[np.ndarray] | None = None,
    br_subtracted: bool = False,
    *,
    return_mask: Literal[True],
    extend_dim_edges: bool = True,
) -> tuple[RoiBounds | None, np.ndarray | None]: ...


def detect_roi_smart(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 100,
    method: str = "robust",
    gpu_roi_detection: bool = True,
    roi_percentile_value: float = 95.0,
    roi_top_z_include_margin: int = 2,
    roi_min_component_size: int = 5000,
    z_extra_volumes: list[np.ndarray] | None = None,
    br_subtracted: bool = False,
    return_mask: bool = False,
    extend_dim_edges: bool = True,
) -> RoiSmartResult:
    """Smart ROI detection (see :func:`_detect_roi_smart_unextended`), then dim-edge growth.

    The finished box is grown through dim but real tissue by
    :func:`_extend_bounds_for_dim_edges`, once, after the GPU/CPU choice and its fallbacks have
    run unchanged: growing inside the GPU detector pushed a box past its ">85% of the volume"
    check, which then swapped in the CPU detector's different bounds. Skipped for
    BR-subtracted data (the low threshold is meaningless there), for a volume streamed
    from disk, and when ``extend_dim_edges`` is False (``seg_roi_extend_dim_edges``): the box
    detection gave before the growth was added, which a run made before it needs to reproduce.
    """
    result = _detect_roi_smart_unextended(
        volume,
        threshold=threshold,
        padding=padding,
        min_size=min_size,
        method=method,
        gpu_roi_detection=gpu_roi_detection,
        roi_percentile_value=roi_percentile_value,
        roi_top_z_include_margin=roi_top_z_include_margin,
        roi_min_component_size=roi_min_component_size,
        z_extra_volumes=z_extra_volumes,
        br_subtracted=br_subtracted,
        return_mask=return_mask,
    )
    roi: Any
    mask: Any
    roi, mask = result if return_mask else (result, None)  # type: ignore[misc]
    if roi is None or br_subtracted or not extend_dim_edges or not isinstance(volume, np.ndarray):
        return result
    z0, z1, y0, y1, x0, x1 = (int(v) for v in roi)
    grown = _extend_bounds_for_dim_edges(volume, z0, z1, y0, y1, x0, x1)
    return (grown, mask) if return_mask else grown


def detect_multi_roi_smart(
    volume: np.ndarray,
    threshold: float | None = None,
    padding: tuple[int, int, int] = (5, 8, 8),
    min_size: int = 100,
    method: str = "robust",
    max_components: int = 4,
    gpu_roi_detection: bool = True,
    multi_roi_open_radius: int = 1,
    roi_percentile_value: float = 95.0,
    roi_top_z_include_margin: int = 2,
) -> list[tuple[int, int, int, int, int, int]]:
    """
    Smart multi-ROI detection (list of ROIs) using GPU when available.

    Parameters
    ----------
    volume : np.ndarray
        Input 3D volume (Z,Y,X)
    threshold : float or None, optional
        Manual threshold (None = auto-calculate)
    padding : tuple of int, optional
        Padding around objects (z, y, x) (default: (5,8,8))
    min_size : int, optional
        Minimum component size (default: 100)
    method : str, optional
        Threshold method: "robust", "otsu", "percentile", or "manual" (default: "robust")
        "robust" is recommended for sparse foreground volumes (<10% foreground)
    max_components : int, optional
        Maximum colonies to keep (default: 4)
    gpu_roi_detection : bool, optional
        Attempt GPU detection first (default: True)
    multi_roi_open_radius : int, optional
        Morphological opening iterations (default: 1)
    roi_percentile_value : float, optional
        Percentile value when method="percentile" (default: 95.0)
    roi_top_z_include_margin : int, optional
        Extend to top if within N slices (default: 2)

    Returns
    -------
    rois : list of tuple
        List of (z_min, z_max, y_min, y_max, x_min, x_max) tuples

    Notes
    -----
    Original implementation: lines 1591-1608

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> rois = detect_multi_roi_smart(vol, max_components=6, gpu_roi_detection=True, method="robust")
    >>> len(rois)  # Number of detected colonies
    """
    if gpu_roi_detection:
        try:
            import cupy  # noqa: F401

            rois = detect_multi_roi_gpu(
                volume,
                threshold,
                padding,
                min_size,
                method,
                max_components,
                multi_roi_open_radius=multi_roi_open_radius,
                roi_percentile_value=roi_percentile_value,
                roi_top_z_include_margin=roi_top_z_include_margin,
            )
            if rois:
                return rois
            return detect_multi_roi_connected_components(
                volume,
                threshold,
                padding,
                min_size,
                method,
                max_components,
                roi_percentile_value=roi_percentile_value,
                roi_top_z_include_margin=roi_top_z_include_margin,
            )
        except ImportError:
            return detect_multi_roi_connected_components(
                volume,
                threshold,
                padding,
                min_size,
                method,
                max_components,
                roi_percentile_value=roi_percentile_value,
                roi_top_z_include_margin=roi_top_z_include_margin,
            )
        except RoiTimeBudgetExceeded:
            raise
        except Exception as e:
            logger.warning(f"GPU multi-ROI detection failed: {e}, falling back to CPU")
            return detect_multi_roi_connected_components(
                volume,
                threshold,
                padding,
                min_size,
                method,
                max_components,
                roi_percentile_value=roi_percentile_value,
                roi_top_z_include_margin=roi_top_z_include_margin,
            )
    else:
        return detect_multi_roi_connected_components(
            volume,
            threshold,
            padding,
            min_size,
            method,
            max_components,
            roi_percentile_value=roi_percentile_value,
            roi_top_z_include_margin=roi_top_z_include_margin,
        )


def refine_roi_z_edges(
    volume: np.ndarray,
    roi: tuple[int, int, int, int, int, int],
    min_fg_fraction: float = 0.003,
    min_z_extent: int = 3,
    roi_threshold_method: str = "robust",
) -> tuple[int, int, int, int, int, int]:
    """
    Trim near-empty Z boundary slices inside ROI.

    This prevents degenerate planes from entering downstream 2D+stitching.
    Preserves top-of-stack inclusion when there is signal.

    Parameters
    ----------
    volume : np.ndarray
        3D numpy array (Z,Y,X)
    roi : tuple of int
        (z_min, z_max, y_min, y_max, x_min, x_max)
    min_fg_fraction : float, optional
        Minimum fraction of foreground pixels (above local threshold) required
        for a slice to be considered non-empty (default: 0.003 = 0.3%)
    min_z_extent : int, optional
        Minimum number of Z slices to preserve after trimming (default: 3)
    roi_threshold_method : str, optional
        Threshold method for local thresholding: "robust", "otsu", or "percentile"
        (default: "robust")

    Returns
    -------
    refined_roi : tuple of int
        Refined (z_min, z_max, y_min, y_max, x_min, x_max)

    Notes
    -----
    Original implementation: lines 1610-1686

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> roi = (5, 45, 50, 450, 50, 450)
    >>> refined = refine_roi_z_edges(vol, roi, min_fg_fraction=0.003)
    >>> # Refined ROI will have near-empty boundary slices removed
    """
    try:
        z_min, z_max, y_min, y_max, x_min, x_max = roi
        z_min = int(z_min)
        z_max = int(z_max)
        y_min = int(y_min)
        y_max = int(y_max)
        x_min = int(x_min)
        x_max = int(x_max)

        subvol = volume[z_min:z_max, y_min:y_max, x_min:x_max]
        if subvol.size == 0 or subvol.ndim != 3:
            return roi

        # Local robust threshold (reuse existing helper)
        thr = calculate_optimal_threshold(subvol, method=roi_threshold_method)
        if thr is None:
            # Fallback percentile if not available
            thr = float(xp_percentile(subvol, 95))

        # Compute per-slice foreground fractions
        with np.errstate(invalid="ignore"):
            fg = subvol > thr
        area = fg.shape[1] * fg.shape[2]
        if area <= 0:
            return roi

        per_slice_frac = fg.reshape(fg.shape[0], -1).sum(axis=1) / float(area)

        # Find first/last slice meeting minimum fraction
        valid_indices = np.where(per_slice_frac >= float(min_fg_fraction))[0]
        if valid_indices.size == 0:
            # No confident slices; be conservative and keep original
            return roi

        new_z0_idx = int(valid_indices[0])
        new_z1_idx = int(valid_indices[-1]) + 1  # exclusive

        # Enforce minimum extent
        if new_z1_idx - new_z0_idx < int(min_z_extent):
            # Expand symmetrically around center within bounds
            center = (new_z0_idx + new_z1_idx) // 2
            half = max(1, min_z_extent // 2)
            new_z0_idx = max(0, center - half)
            new_z1_idx = min(subvol.shape[0], center + half + (min_z_extent % 2))

        # Map back to global Z
        new_z_min = z_min + new_z0_idx
        new_z_max = z_min + new_z1_idx

        # Ensure valid ordering and at least 2 slices
        if new_z_max <= new_z_min + 1:
            new_z_max = min(z_max, new_z_min + 2)

        refined = (new_z_min, new_z_max, y_min, y_max, x_min, x_max)

        # Log refinement if changed
        if refined != roi:
            logger.info(
                f"Refined ROI Z edges from {(z_min, z_max)} to {(new_z_min, new_z_max)} "
                f"(min_fg_fraction={min_fg_fraction})"
            )

        return refined

    except Exception as e:
        logger.debug(f"ROI Z-edge refinement skipped due to error: {e}")
        return roi


def crop_volume(volume: np.ndarray, roi: tuple[int, int, int, int, int, int]) -> np.ndarray:
    """
    Crop volume to ROI coordinates.

    Parameters
    ----------
    volume : np.ndarray
        Input 3D (Z,Y,X) or 4D (Z,C,Y,X) volume
    roi : tuple of int
        ROI coordinates (z_min, z_max, y_min, y_max, x_min, x_max)

    Returns
    -------
    cropped_volume : np.ndarray
        Cropped volume

    Notes
    -----
    Original implementation: lines 2678-2690

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> roi = (10, 40, 100, 400, 100, 400)
    >>> cropped = crop_volume(vol, roi)
    >>> cropped.shape
    (30, 300, 300)
    """
    z_min, z_max, y_min, y_max, x_min, x_max = roi
    if volume.ndim == 4:  # Z,C,Y,X
        return volume[z_min:z_max, :, y_min:y_max, x_min:x_max]
    return volume[z_min:z_max, y_min:y_max, x_min:x_max]
