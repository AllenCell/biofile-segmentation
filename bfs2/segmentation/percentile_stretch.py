"""
Percentile stretch normalization for Cellpose preprocessing (GUI-matched).

This module provides image normalization functions that match Cellpose GUI behavior.
The critical difference from the default Cellpose transforms.normalize_img is the
processing order: normalization FIRST, then optional smoothing/sharpening.

Original source: lines 1688-1862
"""

import logging

import numpy as np

from bfs2.preprocessing.intensity_analysis import tile_norm_levels
from bfs2.segmentation import memfix
from bfs2.utils.order_stats import exact_percentiles
from bfs2.utils.xp import (
    get_array_module_from_array,
    xp_clip,
    xp_median,
    xp_percentile,
)

logger = logging.getLogger(__name__)


def _percentile_values(volume, p_low: float, p_high: float) -> tuple[float, float]:
    """``float(percentile(volume, p))`` for both ends of the stretch.

    With seg_memfix ``pct`` a host array goes through :func:`exact_percentiles` (np.percentile's
    values without its copy of the volume per call); otherwise, and for a device array, the
    array's own backend.
    """
    if isinstance(volume, np.ndarray) and memfix.enabled("pct"):
        low, high = exact_percentiles(volume, (p_low, p_high))
    else:
        low, high = xp_percentile(volume, p_low), xp_percentile(volume, p_high)
    return float(low), float(high)


def _resolve_torch_device(gpu_device: int | None = None):
    """Return a torch.device that honors the scheduler's GPU binding.

    When ``gpu_device`` is given, it wins. Otherwise we use
    ``torch.cuda.current_device()`` so that a thread bound by
    ``GPUDeviceScheduler.acquire`` / ``bind_gpu_device`` routes work to the
    assigned GPU instead of defaulting to ``cuda:0``.
    """
    import torch

    if not torch.cuda.is_available():
        return torch.device("cpu")
    if gpu_device is not None:
        return torch.device(f"cuda:{int(gpu_device)}")
    return torch.device(f"cuda:{torch.cuda.current_device()}")


def compute_background_noise_floor(
    volume: np.ndarray, scale_factor: float = 2.0, roi_bounds: tuple[int, int, int, int, int, int] | None = None
) -> tuple[float, float, float]:
    """
    Compute noise floor from background statistics OUTSIDE the ROI region.

    When roi_bounds is provided, samples background from regions outside the ROI
    (where actual background pixels exist). This gives much more accurate noise
    floor estimates than sampling from within the nucleus region.

    Uses median-based calculation: noise_floor = scale_factor * bg_median
    This is more robust than MAD-based methods as it's directly proportional
    to the background intensity level.

    Parameters
    ----------
    volume : np.ndarray
        Input volume (Z,Y,X) - should be the FULL volume, not cropped
    scale_factor : float, optional
        Multiplier for background median (default: 2.0 = 2x median)
        Higher values = more aggressive (clips more background)
        Lower values = more permissive
        Typical values: 1.5-3.0
    roi_bounds : tuple of 6 ints, optional
        ROI bounds (z_min, z_max, y_min, y_max, x_min, x_max) to EXCLUDE from sampling.
        If provided, background is sampled from regions outside this ROI.
        If None, falls back to lower 50% intensity estimation.

    Returns
    -------
    noise_floor : float
        Computed noise floor value (scale_factor * bg_median)
    bg_median : float
        Background median intensity
    bg_mad : float
        Background median absolute deviation (for informational purposes)

    Examples
    --------
    >>> vol = np.random.randint(100, 200, (50, 512, 512), dtype=np.uint16)
    >>> vol[20:30, 200:300, 200:300] = 5000  # Add bright nucleus
    >>> # Sample background from outside the nucleus ROI
    >>> noise_floor, median, mad = compute_background_noise_floor(
    ...     vol, scale_factor=2.0, roi_bounds=(20, 30, 200, 300, 200, 300))
    >>> print(f"Noise floor: {noise_floor:.1f} (median={median:.1f}, MAD={mad:.1f})")
    """
    if roi_bounds is not None:
        # Sample background from OUTSIDE the ROI region using vectorized operations
        z_min, z_max, y_min, y_max, x_min, x_max = roi_bounds
        xp = get_array_module_from_array(volume)

        # Create sampling indices (every 3rd z, 4th y, 4th x for efficiency)
        z_indices = xp.arange(0, volume.shape[0], 3)
        y_indices = xp.arange(0, volume.shape[1], 4)
        x_indices = xp.arange(0, volume.shape[2], 4)

        # Create 3D coordinate grids using meshgrid (vectorized)
        zz, yy, xx = xp.meshgrid(z_indices, y_indices, x_indices, indexing="ij")

        # Boolean mask for points OUTSIDE the ROI
        # A point is outside ROI if it's NOT (in_z AND in_y AND in_x)
        in_z = (zz >= z_min) & (zz < z_max)
        in_y = (yy >= y_min) & (yy < y_max)
        in_x = (xx >= x_min) & (xx < x_max)
        outside_roi = ~(in_z & in_y & in_x)

        # Extract background values using advanced indexing (single operation)
        background_values = volume[zz[outside_roi], yy[outside_roi], xx[outside_roi]]

        if len(background_values) > 100:  # Need enough samples
            background_values = background_values.astype(xp.float64)
            bg_median = float(xp_median(background_values))
            bg_mad = float(xp_median(xp.abs(background_values - bg_median)))
            noise_floor = scale_factor * bg_median
            return noise_floor, bg_median, bg_mad
        else:
            logger.warning(
                f"Not enough background samples outside ROI ({len(background_values)}), falling back to intensity-based estimation"
            )

    # Fallback: Sample ~2% of voxels and estimate background from lower 50% of intensities
    xp = get_array_module_from_array(volume)
    samp = volume[::3, ::4, ::4].ravel().astype(xp.float64)

    if len(samp) == 0:
        return 0.0, 0.0, 0.0

    # Estimate background from lower 50% of intensities
    p50 = float(xp_percentile(samp, 50))
    background_mask = samp <= p50
    background_values = samp[background_mask]

    if len(background_values) > 0:
        bg_median = float(xp_median(background_values))
        # MAD = median absolute deviation (for informational logging)
        bg_mad = float(xp_median(xp.abs(background_values - bg_median)))
        noise_floor = scale_factor * bg_median
    else:
        bg_median = p50
        bg_mad = 0.0
        noise_floor = p50

    return noise_floor, bg_median, bg_mad


def _warn_if_tile_norm_with_minmax(tile_norm_blocksize: float) -> None:
    """Min/Max and local tile normalization are mutually exclusive strategies.

    Min/Max holds one constant level pair for the whole volume; applying
    cellpose's per-tile normalization on top would rescale every tile locally
    and undo exactly that property, so a configured blocksize is refused
    loudly instead of applied silently.
    """
    if (tile_norm_blocksize or 0) > 0:
        logger.warning(
            f"tile_norm_blocksize={tile_norm_blocksize} is a Percentile Stretch option and is "
            "ignored by Min/Max stretch: Min/Max holds one constant level pair per volume, "
            "which local per-tile normalization would undo"
        )


def minmax_stretch(
    volume: np.ndarray,
    *,
    auto: bool = True,
    min_val: float | None = None,
    max_val: float | None = None,
    invert: bool = False,
    smooth_radius: float = 0,
    sharpen_radius: float = 0,
    gpu_device: int | None = None,
) -> np.ndarray:
    """
    Apply min/max intensity stretch normalization.

    This function normalizes the volume by stretching intensities to [0, 1] range
    using either automatic (computed from data) or fixed min/max values.

    Parameters
    ----------
    volume : np.ndarray
        Input volume (Z,Y,X) or (Z,C,Y,X)
    auto : bool, optional
        If True, compute robust per-timepoint bounds from the tile-norm
        statistic (median per-tile P1 floor, max per-tile P99 ceiling) — the
        literal min/max would import camera-offset noise and the negative
        floor of denoised float outputs. If False, use the provided
        min_val/max_val, held constant across the timelapse (default: True)
    min_val : float, optional
        Fixed minimum value for stretching (used when auto=False)
    max_val : float, optional
        Fixed maximum value for stretching (used when auto=False)
    invert : bool, optional
        Invert intensities before normalization (default: False)
    smooth_radius : float, optional
        Gaussian smoothing radius applied AFTER normalization (0 = disabled)
    sharpen_radius : float, optional
        Unsharp mask radius applied AFTER normalization (0 = disabled)

    Returns
    -------
    normalized_volume : np.ndarray
        Normalized volume in float32, range [0,1]

    Examples
    --------
    >>> # Automatic min/max
    >>> vol = np.random.randint(100, 10000, (50, 512, 512), dtype=np.uint16)
    >>> normed = minmax_stretch(vol, auto=True)
    >>> normed.dtype, normed.min(), normed.max()
    (dtype('float32'), 0.0, 1.0)

    >>> # Fixed min/max (useful for consistent normalization across timepoints)
    >>> normed = minmax_stretch(vol, auto=False, min_val=0, max_val=65535)
    >>> normed.dtype
    dtype('float32')
    """
    try:
        # Convert to float32
        vol_f32 = volume.astype(np.float32)

        # Invert if requested
        if invert:
            vol_f32 = vol_f32.max() - vol_f32

        # Determine min/max values
        if auto:
            # Robust per-volume bounds from the tile-norm statistic, NOT the
            # literal min/max: denoised float outputs go negative and the raw
            # minimum carries camera-offset noise, so the floor is the median
            # per-tile P1 (typical local background) and the ceiling the
            # brightest tile's P99 — tile normalization's local levels folded
            # into one volume-constant pair, recomputed per timepoint.
            vmin, vmax = tile_norm_levels(vol_f32)
            logger.info(f"Min/max stretch (auto, tile-norm levels): min={vmin:.2f}, max={vmax:.2f}")
        else:
            vmin = float(min_val) if min_val is not None else 0.0
            vmax = float(max_val) if max_val is not None else 65535.0
            logger.info(f"Min/max stretch (fixed): min={vmin:.2f}, max={vmax:.2f}")

        # Avoid division by zero
        if vmax - vmin < 1e-10:
            logger.warning(f"Min and max are too close ({vmin} vs {vmax}), returning zeros")
            return np.zeros_like(vol_f32)

        # Apply min/max stretch to [0, 1]
        vol_f32 = (vol_f32 - vmin) / (vmax - vmin)
        vol_f32 = xp_clip(vol_f32, 0.0, 1.0)

        # Optional post-normalization filtering
        if (smooth_radius or 0) > 0 or (sharpen_radius or 0) > 0:
            from cellpose import transforms

            vol_f32 = transforms.smooth_sharpen_img(
                vol_f32,
                smooth_radius=smooth_radius or 0,
                sharpen_radius=sharpen_radius or 0,
                device=_resolve_torch_device(gpu_device),
                is3D=True,
            )

        return vol_f32

    except Exception as e:
        logger.warning(f"Min/max stretch preprocessing failed ({e}); using original volume")
        return volume


def _check_percentile_values_flags(
    volume: np.ndarray,
    *,
    normalize: bool,
    norm3D: bool,
    percentile_values: tuple[float, float] | None,
) -> None:
    """Reject or flag the normalization flags the ``percentile_values`` branch cannot honour.

    N01. When ``percentile_values`` is supplied, ``normalize_then_filter`` does the
    contrast stretch itself instead of calling ``transforms.normalize_img``, and
    that manual path used to ignore both ``normalize`` and ``norm3D`` without a
    word. ``preprocess_flow_volume`` / ``preprocess_stitched_volume`` always pass
    ``percentile_values``, so the dead branch is taken on every production
    preprocess.

    What each flag actually means here, measured against cellpose 4.2.1.1:

    * ``normalize=False`` — genuinely dropped: the volume is stretched anyway.
      Mirroring cellpose is not an option either; ``normalize_img(normalize=False)``
      zeroes every channel (``cgood`` stays False) and returns an all-zero volume.
      So refuse the combination rather than pick one of two wrong answers.
    * ``norm3D=False`` on a 3D ``(Z, Y, X)`` volume — *not* a behaviour loss.
      ``normalize_img`` branches on ``if img_norm.ndim == 3 or norm3D``, i.e. it
      reads a 3D array as YXC and normalises it as one block regardless. The flag
      has never done anything for 3D input in either branch, so warn (the knob is
      inert) instead of failing or inventing a per-Z stretch nobody has ever had.
    * ``norm3D=False`` on 4D ``(Z, Y, X, C)`` — a real divergence: cellpose
      normalises per Z-slice there. Refuse rather than silently whole-volume it.
    """
    if percentile_values is None:
        return

    if not normalize:
        raise ValueError(
            "normalize=False cannot be honoured together with percentile_values: the "
            "pre-computed values force a manual contrast stretch, so the volume would be "
            "normalized anyway. Pass percentile_values=None to let cellpose handle "
            "normalize=False, or leave normalize=True."
        )

    if not norm3D:
        if volume.ndim >= 4:
            raise ValueError(
                f"norm3D=False cannot be honoured together with percentile_values on a "
                f"{volume.ndim}D volume of shape {volume.shape}: cellpose would normalize per "
                f"Z-slice, but pre-computed percentile values describe the whole volume. Pass "
                f"percentile_values=None to get the per-slice normalization, or set norm3D=True."
            )
        logger.warning(
            "norm3D=False has no effect on a %dD volume: cellpose 4.2.1.1 normalize_img treats a "
            "3D array as YXC and normalizes it as one block regardless of norm3D, so this run is "
            "whole-volume normalized either way. Set norm3D=True to silence this, or supply a 4D "
            "(Z, Y, X, C) volume with percentile_values=None for genuine per-slice normalization.",
            volume.ndim,
        )


def normalize_then_filter(
    volume: np.ndarray,
    *,
    normalize: bool = True,
    norm3D: bool = True,
    invert: bool = False,
    percentile: tuple[float, float] = (1.0, 90.0),
    percentile_values: tuple[float, float] | None = None,
    smooth_radius: float = 0,
    sharpen_radius: float = 0,
    tile_norm_blocksize: float = 0,
    tile_norm_smooth3D: float = 0,
    gpu_device: int | None = None,
) -> np.ndarray:
    """
    Apply percentile normalization followed by optional filtering (GUI-matched order).

    This function replicates Cellpose GUI preprocessing workflow:
    1. Apply normalize99 (percentile normalization) FIRST
    2. Then apply smooth_sharpen_img (Gaussian smoothing/sharpening)

    This order is CRITICAL for matching GUI behavior. The default transforms.normalize_img
    applies smoothing BEFORE normalization, which produces different results.

    Parameters
    ----------
    volume : np.ndarray
        Input volume (Z,Y,X) or (Z,C,Y,X)
    normalize : bool, optional
        Whether to apply normalization (default: True)
    norm3D : bool, optional
        If True, compute percentiles over full 3D volume; if False, per-slice (default: True)
    invert : bool, optional
        Invert intensities before normalization (default: False)
    percentile : tuple of float, optional
        (low, high) percentiles for stretching (default: (1.0, 90.0))
    percentile_values : tuple of float, optional
        Pre-computed (pix_low, pix_high) pixel values. If provided, these exact values
        are used for normalization instead of computing from volume. This avoids
        transforms.normalize_img recomputing percentiles and is critical when
        preprocessing full volume using ROI-derived intensity statistics.
    smooth_radius : float, optional
        Gaussian smoothing radius applied AFTER normalization (0 = disabled)
    sharpen_radius : float, optional
        Unsharp mask radius applied AFTER normalization (0 = disabled)
    tile_norm_blocksize : float, optional
        Block size for tile normalization (0 = disabled)
    tile_norm_smooth3D : float, optional
        Smoothness factor for tile normalization (0 = disabled)

    Returns
    -------
    normalized_volume : np.ndarray
        Normalized volume in float32, range [0,1]

    Notes
    -----
    Original implementation: lines 1779-1816

    GUI workflow (CORRECT):
        normalize (percentile stretch) → smooth/sharpen

    transforms.normalize_img (WRONG order):
        smooth/sharpen → normalize

    Requires cellpose and torch to be installed.

    Examples
    --------
    >>> # Basic normalization only
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> normed = normalize_then_filter(vol, percentile=(1, 99))
    >>> normed.dtype, normed.min(), normed.max()
    (dtype('float32'), 0.0, 1.0)

    >>> # With post-normalization smoothing (GUI-style)
    >>> normed_smooth = normalize_then_filter(vol, percentile=(1, 90), smooth_radius=2.0)
    >>> normed_smooth.shape == vol.shape
    True
    """
    # N01: validate BEFORE the try/except below — that handler logs a warning and
    # returns the untouched volume, which would silently swallow these errors.
    _check_percentile_values_flags(volume, normalize=normalize, norm3D=norm3D, percentile_values=percentile_values)

    try:
        from cellpose import transforms

        # Get percentile values - either pre-computed or computed from volume
        p_low, p_high = percentile
        if percentile_values is not None:
            pix_low, pix_high = percentile_values
        else:
            pix_low, pix_high = _percentile_values(volume, p_low, p_high)
        logger.info(f"Contrast stretch: percentile=[{p_low}, {p_high}] -> pixel_values=[{pix_low:.1f}, {pix_high:.1f}]")

        # Step 1: normalize FIRST (percentile stretch)
        if percentile_values is not None:
            # Use pre-computed values directly - manual normalization to avoid
            # transforms.normalize_img recomputing percentiles from the volume
            vol_f32 = volume.astype(np.float32)
            if invert:
                vol_f32 = vol_f32.max() - vol_f32
            # Apply percentile stretch using pre-computed values
            vol_f32 = (vol_f32 - pix_low) / (pix_high - pix_low + 1e-10)
            vol_f32 = xp_clip(vol_f32, 0.0, 1.0)
        else:
            # Use Cellpose's normalize_img (computes percentiles from volume)
            vol_f32 = transforms.normalize_img(
                volume,
                normalize=normalize,
                norm3D=norm3D,
                invert=invert,
                percentile=percentile,
                sharpen_radius=0,  # Don't apply yet
                smooth_radius=0,  # Don't apply yet
                tile_norm_blocksize=tile_norm_blocksize,
                tile_norm_smooth3D=tile_norm_smooth3D,
            )

        # Step 2: optional filtering AFTER normalization (GUI order)
        if (smooth_radius or 0) > 0 or (sharpen_radius or 0) > 0:
            vol_f32 = transforms.smooth_sharpen_img(
                vol_f32,
                smooth_radius=smooth_radius or 0,
                sharpen_radius=sharpen_radius or 0,
                device=_resolve_torch_device(gpu_device),
                is3D=True,
            )

        return vol_f32

    except Exception as e:
        logger.warning(f"Percentile-stretch preprocessing failed ({e}); using original volume")
        return volume


def preprocess_flow_volume(
    volume: np.ndarray,
    enable: bool = True,
    stretch_method: str = "percentile",
    norm3D: bool = True,
    percentile: tuple[float, float] = (1.0, 90.0),
    percentile_values: tuple[float, float] | None = None,
    minmax_auto: bool = True,
    minmax_min: float = 0,
    minmax_max: float = 65535,
    invert: bool = False,
    smooth_radius: float = 0,
    sharpen_radius: float = 0,
    tile_norm_blocksize: float = 0,
    tile_norm_smooth3D: float = 0,
    noise_floor_enable: bool = False,
    noise_floor_scale: float = 2.0,
    noise_floor_min: float = 0,
    precomputed_noise_floor: float | None = None,
    gpu_device: int | None = None,
) -> np.ndarray:
    """
    Preprocess volume for 3D flows segmentation path.

    Parameters
    ----------
    volume : np.ndarray
        Input volume (Z,Y,X) or (Z,C,Y,X)
    enable : bool, optional
        Master switch for preprocessing (default: True)
    stretch_method : str, optional
        Contrast stretch method: "percentile" or "minmax" (default: "percentile")
    norm3D : bool, optional
        True: compute percentiles on full 3D; False: per-slice (default: True)
    percentile : tuple of float, optional
        (low, high) percentiles used for stretching (default: (1.0, 90.0))
    percentile_values : tuple of float, optional
        Pre-computed (pix_low, pix_high) pixel values from ROI subvolume.
        If provided, these exact values are used for stretching instead of
        computing from the volume. Critical for preprocessing full volume
        using ROI-derived intensity statistics.
    minmax_auto : bool, optional
        Use automatic min/max from data (default: True)
    minmax_min : float, optional
        Fixed minimum value for min/max stretch (default: 0)
    minmax_max : float, optional
        Fixed maximum value for min/max stretch (default: 65535)
    invert : bool, optional
        Invert intensities before normalization (default: False)
    smooth_radius : float, optional
        Post-normalization Gaussian smoothing radius (0 = off)
    sharpen_radius : float, optional
        Post-normalization unsharp mask radius (0 = off)
    tile_norm_blocksize : float, optional
        Block size for tile normalization (0 = disabled)
    tile_norm_smooth3D : float, optional
        Smoothness factor for tile normalization (0 = disabled)
    noise_floor_enable : bool, optional
        Enable auto noise floor clamping for low percentile (default: False)
    noise_floor_scale : float, optional
        Multiplier for background median (default: 2.0 = 2x median)
        noise_floor = scale * background_median
    noise_floor_min : float, optional
        Minimum noise floor value (default: 0 = disabled).
        If > 0, the final noise floor is max(auto_detected, noise_floor_min).
        Useful for ensuring consistent noise suppression across timepoints.
    precomputed_noise_floor : float, optional
        Pre-computed noise floor value (from background outside ROI).
        If provided, this value is used directly instead of computing from the volume.

    Returns
    -------
    preprocessed_volume : np.ndarray
        Preprocessed volume (float32 [0,1] if enabled, else original)

    Notes
    -----
    Original implementation: lines 1841-1862

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> preprocessed = preprocess_flow_volume(vol, enable=True, percentile=(1, 90))
    >>> preprocessed.dtype, preprocessed.shape
    (dtype('float32'), (50, 512, 512))
    """
    if not enable:
        return volume

    if stretch_method == "minmax":
        _warn_if_tile_norm_with_minmax(tile_norm_blocksize)
        logger.info(
            f"3D flows preprocessing -> min/max stretch, auto:{minmax_auto}, "
            f"min:{minmax_min}, max:{minmax_max}, invert:{invert}, "
            f"smooth:{smooth_radius}, sharpen:{sharpen_radius}"
        )
        return minmax_stretch(
            volume,
            auto=minmax_auto,
            min_val=minmax_min,
            max_val=minmax_max,
            invert=invert,
            smooth_radius=smooth_radius,
            sharpen_radius=sharpen_radius,
            gpu_device=gpu_device,
        )
    else:
        # Get percentile values - either pre-computed from ROI or computed from volume
        p_low, p_high = percentile
        if percentile_values is not None:
            pix_low, pix_high = percentile_values
            logger.info(f"Using pre-computed percentile values from ROI: [{pix_low:.1f}, {pix_high:.1f}]")
        else:
            pix_low, pix_high = _percentile_values(volume, p_low, p_high)

        # Apply auto noise floor clamping if enabled
        volume_to_process = volume
        if noise_floor_enable:
            if precomputed_noise_floor is not None:
                # Use pre-computed noise floor (from background outside ROI)
                noise_floor = precomputed_noise_floor
                logger.info(f"Using pre-computed noise floor from background: {noise_floor:.1f}")
            else:
                # Fallback: compute from this volume (less accurate for cropped ROI)
                noise_floor, bg_median, bg_mad = compute_background_noise_floor(volume, noise_floor_scale)
                logger.info(
                    f"Auto noise floor (from crop): bg_median={bg_median:.1f}, MAD={bg_mad:.1f}, "
                    f"noise_floor={noise_floor:.1f} (median + {noise_floor_scale}*MAD)"
                )

            # Apply minimum noise floor if specified
            if noise_floor_min > 0 and noise_floor < noise_floor_min:
                logger.info(f"Applying noise floor minimum: {noise_floor:.1f} -> {noise_floor_min:.1f}")
                noise_floor = noise_floor_min

            if pix_low < noise_floor:
                logger.info(f"Clamping low percentile from {pix_low:.1f} to noise floor {noise_floor:.1f}")
                # Clip volume values below noise floor to prevent background noise from affecting normalization
                volume_to_process = xp_clip(volume, noise_floor, None)
                pix_low = noise_floor

        logger.info(
            f"Contrast Stretch - 3D Flows Method: percentile=[{p_low}, {p_high}] -> "
            f"pixel_values=[{pix_low:.1f}, {pix_high:.1f}], norm3D:{norm3D}, invert:{invert}, "
            f"smooth:{smooth_radius}, sharpen:{sharpen_radius}"
        )
        return normalize_then_filter(
            volume_to_process,
            normalize=True,
            norm3D=norm3D,
            invert=invert,
            percentile=percentile,
            percentile_values=(pix_low, pix_high),
            smooth_radius=smooth_radius,
            sharpen_radius=sharpen_radius,
            tile_norm_blocksize=tile_norm_blocksize,
            tile_norm_smooth3D=tile_norm_smooth3D,
            gpu_device=gpu_device,
        )


def preprocess_stitched_volume(
    volume: np.ndarray,
    enable: bool = True,
    stretch_method: str = "percentile",
    norm3D: bool = True,
    percentile: tuple[float, float] = (1.0, 90.0),
    percentile_values: tuple[float, float] | None = None,
    minmax_auto: bool = True,
    minmax_min: float = 0,
    minmax_max: float = 65535,
    invert: bool = False,
    smooth_radius: float = 0,
    sharpen_radius: float = 0,
    tile_norm_blocksize: float = 0,
    tile_norm_smooth3D: float = 0,
    noise_floor_enable: bool = False,
    noise_floor_scale: float = 2.0,
    noise_floor_min: float = 0,
    precomputed_noise_floor: float | None = None,
    gpu_device: int | None = None,
) -> np.ndarray:
    """
    Preprocess volume for 2D+stitching segmentation path.

    Parameters
    ----------
    volume : np.ndarray
        Input volume (Z,Y,X) or (Z,C,Y,X)
    enable : bool, optional
        Master switch for preprocessing (default: True)
    stretch_method : str, optional
        Contrast stretch method: "percentile" or "minmax" (default: "percentile")
    norm3D : bool, optional
        True: compute percentiles on full 3D; False: per-slice (default: True)
    percentile : tuple of float, optional
        (low, high) percentiles used for stretching (default: (1.0, 90.0))
    percentile_values : tuple of float, optional
        Pre-computed (pix_low, pix_high) pixel values from ROI subvolume.
        If provided, these exact values are used for stretching instead of
        computing from the volume. Critical for preprocessing full volume
        using ROI-derived intensity statistics.
    minmax_auto : bool, optional
        Use automatic min/max from data (default: True)
    minmax_min : float, optional
        Fixed minimum value for min/max stretch (default: 0)
    minmax_max : float, optional
        Fixed maximum value for min/max stretch (default: 65535)
    invert : bool, optional
        Invert intensities before normalization (default: False)
    smooth_radius : float, optional
        Post-normalization Gaussian smoothing radius (0 = off)
    sharpen_radius : float, optional
        Post-normalization unsharp mask radius (0 = off)
    tile_norm_blocksize : float, optional
        Block size for tile normalization (0 = disabled)
    tile_norm_smooth3D : float, optional
        Smoothness factor for tile normalization (0 = disabled)
    noise_floor_enable : bool, optional
        Enable auto noise floor clamping for low percentile (default: False)
    noise_floor_scale : float, optional
        Multiplier for background median (default: 2.0 = 2x median)
        noise_floor = scale * background_median
    noise_floor_min : float, optional
        Minimum noise floor value (default: 0 = disabled).
        If > 0, the final noise floor is max(auto_detected, noise_floor_min).
        Useful for ensuring consistent noise suppression across timepoints.
    precomputed_noise_floor : float, optional
        Pre-computed noise floor value (from background outside ROI).
        If provided, this value is used directly instead of computing from the volume.

    Returns
    -------
    preprocessed_volume : np.ndarray
        Preprocessed volume (float32 [0,1] if enabled, else original)

    Notes
    -----
    Original implementation: lines 1818-1839

    Examples
    --------
    >>> vol = np.random.randint(0, 10000, (50, 512, 512), dtype=np.uint16)
    >>> preprocessed = preprocess_stitched_volume(vol, enable=True, percentile=(1, 90))
    >>> preprocessed.dtype, preprocessed.shape
    (dtype('float32'), (50, 512, 512))
    """
    if not enable:
        return volume

    if stretch_method == "minmax":
        _warn_if_tile_norm_with_minmax(tile_norm_blocksize)
        logger.info(
            f"2D stitched preprocessing -> min/max stretch, auto:{minmax_auto}, "
            f"min:{minmax_min}, max:{minmax_max}, invert:{invert}, "
            f"smooth:{smooth_radius}, sharpen:{sharpen_radius}"
        )
        return minmax_stretch(
            volume,
            auto=minmax_auto,
            min_val=minmax_min,
            max_val=minmax_max,
            invert=invert,
            smooth_radius=smooth_radius,
            sharpen_radius=sharpen_radius,
            gpu_device=gpu_device,
        )
    else:
        # Get percentile values - either pre-computed from ROI or computed from volume
        p_low, p_high = percentile
        if percentile_values is not None:
            pix_low, pix_high = percentile_values
            logger.info(f"Using pre-computed percentile values from ROI: [{pix_low:.1f}, {pix_high:.1f}]")
        else:
            pix_low, pix_high = _percentile_values(volume, p_low, p_high)

        # Apply auto noise floor clamping if enabled
        volume_to_process = volume
        if noise_floor_enable:
            if precomputed_noise_floor is not None:
                # Use pre-computed noise floor (from background outside ROI)
                noise_floor = precomputed_noise_floor
                logger.info(f"Using pre-computed noise floor from background: {noise_floor:.1f}")
            else:
                # Fallback: compute from this volume (less accurate for cropped ROI)
                noise_floor, bg_median, bg_mad = compute_background_noise_floor(volume, noise_floor_scale)
                logger.info(
                    f"Auto noise floor (from crop): bg_median={bg_median:.1f}, MAD={bg_mad:.1f}, "
                    f"noise_floor={noise_floor:.1f} (median + {noise_floor_scale}*MAD)"
                )

            # Apply minimum noise floor if specified
            if noise_floor_min > 0 and noise_floor < noise_floor_min:
                logger.info(f"Applying noise floor minimum: {noise_floor:.1f} -> {noise_floor_min:.1f}")
                noise_floor = noise_floor_min

            if pix_low < noise_floor:
                logger.info(f"Clamping low percentile from {pix_low:.1f} to noise floor {noise_floor:.1f}")
                # Clip volume values below noise floor to prevent background noise from affecting normalization
                volume_to_process = xp_clip(volume, noise_floor, None)
                pix_low = noise_floor

        logger.info(
            f"Contrast Stretch - 2D Stitched Method: percentile=[{p_low}, {p_high}] -> "
            f"pixel_values=[{pix_low:.1f}, {pix_high:.1f}], norm3D:{norm3D}, invert:{invert}, "
            f"smooth:{smooth_radius}, sharpen:{sharpen_radius}"
        )
        return normalize_then_filter(
            volume_to_process,
            normalize=True,
            norm3D=norm3D,
            invert=invert,
            percentile=percentile,
            percentile_values=(pix_low, pix_high),
            smooth_radius=smooth_radius,
            sharpen_radius=sharpen_radius,
            tile_norm_blocksize=tile_norm_blocksize,
            tile_norm_smooth3D=tile_norm_smooth3D,
            gpu_device=gpu_device,
        )


def preprocess_merged_nucleus_crop(
    volume_crop: np.ndarray,
    enable: bool = True,
    normalize: bool = True,
    norm3D: bool = True,
    invert: bool = False,
    percentile: tuple[float, float] = (1.0, 90.0),
    smooth_radius: float = 0,
    sharpen_radius: float = 0,
    tile_norm_blocksize: float = 0,
    tile_norm_smooth3D: float = 0,
    gpu_device: int | None = None,
) -> np.ndarray:
    """
    Preprocess merged nucleus crop for re-segmentation (GUI-matched).

    CRITICAL FIXES TO MATCH GUI BEHAVIOR:
    1. Volume crop contains FULL intensity context (not masked before normalization)
    2. Normalization sees complete intensity range (like Cellpose GUI)
    3. CORRECT PROCESSING ORDER: Normalize first, THEN apply smoothing (like GUI)

    WHY THIS MATTERS:
    - transforms.normalize_img applies smooth_sharpen_img BEFORE normalize99
    - GUI applies normalization FIRST, then filtering
    - This order difference causes completely different filtered results

    Parameters
    ----------
    volume_crop : np.ndarray
        Cropped volume with FULL intensity context (not masked)
    enable : bool, optional
        Master switch for preprocessing (default: True)
    normalize : bool, optional
        Whether to apply normalization (default: True)
    norm3D : bool, optional
        Use 3D normalization across the crop (default: True)
    invert : bool, optional
        Invert crop intensity (default: False)
    percentile : tuple of float, optional
        Percentile range for normalization (default: (1.0, 90.0))
    smooth_radius : float, optional
        Radius for smoothing (0 = disabled)
    sharpen_radius : float, optional
        Radius for sharpening (0 = disabled)
    tile_norm_blocksize : float, optional
        Block size for tile normalization (0 = disabled)
    tile_norm_smooth3D : float, optional
        Smoothness factor for tile normalization (0 = disabled)

    Returns
    -------
    preprocessed_crop : np.ndarray
        Preprocessed volume crop (float32 [0,1] if enabled, else original)

    Notes
    -----
    Original implementation: lines 1688-1777

    GUI PARAMETERS EXACTLY MATCHED (typical):
    - normalize=True, norm3D=True, percentile=[1.0, 90.0]
    - smooth_radius=2.0 (pure Gaussian)
    - sharpen_radius=0.0
    - tile_norm_blocksize=0.0, tile_norm_smooth3D=0.0, invert=False

    Examples
    --------
    >>> crop = np.random.randint(0, 10000, (20, 100, 100), dtype=np.uint16)
    >>> preprocessed = preprocess_merged_nucleus_crop(crop, enable=True, smooth_radius=2.0)
    >>> preprocessed.dtype, preprocessed.shape
    (dtype('float32'), (20, 100, 100))
    """
    if not enable:
        logger.debug("Crop preprocessing disabled, returning original crop")
        return volume_crop

    try:
        from cellpose import transforms

        logger.debug(f"Applying normalization preprocessing to crop: shape={volume_crop.shape}")

        # Compute and log the actual pixel values corresponding to percentiles
        p_low, p_high = percentile
        pix_low = float(xp_percentile(volume_crop, p_low))
        pix_high = float(xp_percentile(volume_crop, p_high))
        logger.info(
            f"Crop preprocessing: percentile=[{p_low}, {p_high}] -> pixel_values=[{pix_low:.1f}, {pix_high:.1f}]"
        )

        # Log preprocessing parameters to verify they match GUI settings
        preprocessing_params = {
            "normalize": normalize,
            "norm3D": norm3D,
            "invert": invert,
            "percentile": percentile,
            "sharpen_radius": sharpen_radius,
            "smooth_radius": smooth_radius,
            "tile_norm_blocksize": tile_norm_blocksize,
            "tile_norm_smooth3D": tile_norm_smooth3D,
        }
        logger.info(f"Crop preprocessing parameters (match GUI exactly): {preprocessing_params}")
        logger.info("Processing FULL crop context (not masked) - normalization sees complete intensity range like GUI")
        if smooth_radius > 0:
            logger.info(f"Applying Gaussian smoothing (radius={smooth_radius}) - matches GUI custom filter settings")

        # Apply operations in GUI order (normalize FIRST, then smooth) — must
        # match the GUI workflow rather than transforms.normalize_img's order.

        # Step 1: Apply normalization first (like GUI workflow)
        processed_crop = transforms.normalize_img(
            volume_crop,
            normalize=normalize,
            norm3D=norm3D,
            invert=invert,
            percentile=percentile,
            sharpen_radius=0,  # Don't apply filtering yet
            smooth_radius=0,  # Don't apply filtering yet
            tile_norm_blocksize=tile_norm_blocksize,
            tile_norm_smooth3D=tile_norm_smooth3D,
        )

        # Step 2: Apply smoothing/sharpening separately after normalization (like GUI)
        if smooth_radius > 0 or sharpen_radius > 0:
            logger.info(f"Applying filtering after normalization: smooth={smooth_radius}, sharpen={sharpen_radius}")
            processed_crop = transforms.smooth_sharpen_img(
                processed_crop,
                smooth_radius=smooth_radius,
                sharpen_radius=sharpen_radius,
                device=_resolve_torch_device(gpu_device),
                is3D=True,
            )

        logger.info(f"Preprocessing completed: crop range [{processed_crop.min():.3f}, {processed_crop.max():.3f}]")
        return processed_crop

    except Exception as e:
        logger.warning(f"Crop preprocessing failed: {e}, using original crop")
        return volume_crop


def contrast_stretch_uint16(
    volume: np.ndarray,
    *,
    percentile: tuple[float, float] = (1.0, 99.0),
    percentile_values: tuple[float, float] | None = None,
    invert: bool = False,
) -> np.ndarray:
    """
    Apply percentile contrast stretching and output uint16 values.

    This function performs the same percentile-based contrast stretching as
    normalize_then_filter, but outputs uint16 values (0-65535) instead of
    float32 [0,1]. This is useful when you want to pass pre-stretched data
    to Cellpose with normalize=False.

    Parameters
    ----------
    volume : np.ndarray
        Input volume (Z,Y,X) - should be uint16 or compatible
    percentile : tuple of float, optional
        (low, high) percentiles for stretching (default: (1.0, 99.0))
    percentile_values : tuple of float, optional
        Pre-computed (pix_low, pix_high) pixel values. If provided, these exact
        values are used for stretching instead of computing from volume.
    invert : bool, optional
        Invert intensities before stretching (default: False)

    Returns
    -------
    stretched_volume : np.ndarray
        Contrast-stretched volume in uint16, range [0, 65535]

    Notes
    -----
    The stretching formula is:
    1. Clip values to [pix_low, pix_high]
    2. Scale to [0, 65535]: (val - pix_low) / (pix_high - pix_low) * 65535

    Examples
    --------
    >>> vol = np.random.randint(100, 10000, (50, 512, 512), dtype=np.uint16)
    >>> stretched = contrast_stretch_uint16(vol, percentile=(1, 99))
    >>> stretched.dtype
    dtype('uint16')
    >>> stretched.min(), stretched.max()  # Will be close to 0 and 65535
    (0, 65535)
    """
    # Get percentile values
    p_low, p_high = percentile
    if percentile_values is not None:
        pix_low, pix_high = percentile_values
    else:
        pix_low = float(xp_percentile(volume, p_low))
        pix_high = float(xp_percentile(volume, p_high))

    logger.info(
        f"Contrast stretch (uint16 output): percentile=[{p_low}, {p_high}] -> "
        f"pixel_values=[{pix_low:.1f}, {pix_high:.1f}], invert={invert}"
    )

    # Convert to float for math operations
    vol_f = volume.astype(np.float64)

    # Invert if requested (before stretching)
    if invert:
        vol_f = vol_f.max() - vol_f

    # Clip to percentile range
    vol_f = xp_clip(vol_f, pix_low, pix_high)

    # Stretch to 0-65535 range
    range_val = pix_high - pix_low
    if range_val < 1e-10:
        logger.warning(f"Percentile range too small ({pix_low} to {pix_high}), returning zeros")
        xp = get_array_module_from_array(volume)
        return xp.zeros_like(volume, dtype=xp.uint16)

    vol_f = (vol_f - pix_low) / range_val * 65535.0

    # Clip and convert to uint16
    vol_f = xp_clip(vol_f, 0, 65535)
    xp = get_array_module_from_array(vol_f)
    result = vol_f.astype(xp.uint16)

    logger.info(f"Contrast stretch complete: output range [{result.min()}, {result.max()}]")
    return result
