"""Volume cropping utilities for test data.

This module provides utilities for cropping image volumes to smaller regions
for faster testing. Uses GPU-accelerated ROI detection to find cell-containing
regions, then crops to a specified percentage of that ROI.

Supports two crop modes:
- XY-only: Crops X/Y dimensions to percentage, keeps full Z-range (default, for tall z-stacks)
- All-dimensions: Crops Z, Y, X equally to percentage (for flat samples)

Example
-------
>>> from bfs2.preprocessing.crop import calculate_test_crop_coords, apply_crop_to_volume
>>>
>>> # Calculate crop coordinates for tall spheroid
>>> coords, orig_dims, crop_dims = calculate_test_crop_coords(
...     volume, crop_percentage=20, crop_xy_only=True
... )
>>> # Original: 2048x2048x300 -> Cropped: 200x200x250 (XY cropped, Z-range kept)
>>>
>>> # Apply crop to volume
>>> cropped = apply_crop_to_volume(volume, coords)
"""

import logging
from typing import Any

import numpy as np

from bfs2.utils.xp import (
    get_array_module_from_array,
    xp_any,
    xp_mean,
    xp_percentile,
)

logger = logging.getLogger(__name__)


def remove_zero_padded_borders(volume: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    """
    Remove zero-padded border voxels from a 3D or 4D volume.

    Finds the tight bounding box around all non-zero voxels and returns
    the trimmed volume along with offset information.

    Uses edge sampling for fast early-exit when no padding exists.

    Parameters
    ----------
    volume : np.ndarray
        Input volume, either 3D (Z, Y, X) or 4D (Z, C, Y, X)

    Returns
    -------
    trimmed_volume : np.ndarray
        Volume with zero-padded borders removed
    offset : tuple of int
        (z_offset, y_offset, x_offset) - the amount trimmed from min side
    removed_dims : tuple of int
        (z_removed, y_removed, x_removed) - total voxels removed per dimension

    Examples
    --------
    >>> vol = np.zeros((100, 512, 512), dtype=np.uint16)
    >>> vol[10:90, 50:450, 50:450] = 1000  # Add non-zero region
    >>> trimmed, offset, removed = remove_zero_padded_borders(vol)
    >>> trimmed.shape
    (80, 400, 400)
    >>> offset
    (10, 50, 50)
    >>> removed
    (20, 112, 112)
    """
    is_4d = volume.ndim == 4
    orig_shape = volume.shape

    # Fast early-exit: sample edge slices to check if any zero-padding exists
    # This avoids creating a full-size boolean mask when there's no padding
    if is_4d:
        z_dim, c_dim, y_dim, x_dim = orig_shape
        # Check first/last Z slices, edges of Y/X (max across channels) - GPU-accelerated
        first_z = xp_any(volume[0, :, :, :] > 0)
        last_z = xp_any(volume[-1, :, :, :] > 0)
        first_y = xp_any(volume[:, :, 0, :] > 0)
        last_y = xp_any(volume[:, :, -1, :] > 0)
        first_x = xp_any(volume[:, :, :, 0] > 0)
        last_x = xp_any(volume[:, :, :, -1] > 0)
    else:
        z_dim, y_dim, x_dim = orig_shape
        # Check first/last Z slices, edges of Y/X - GPU-accelerated
        first_z = xp_any(volume[0, :, :] > 0)
        last_z = xp_any(volume[-1, :, :] > 0)
        first_y = xp_any(volume[:, 0, :] > 0)
        last_y = xp_any(volume[:, -1, :] > 0)
        first_x = xp_any(volume[:, :, 0] > 0)
        last_x = xp_any(volume[:, :, -1] > 0)

    # If all edges have non-zero data, there's no padding to remove
    if first_z and last_z and first_y and last_y and first_x and last_x:
        logger.info("Removed zero-padding: offset=(0, 0, 0), removed=(0, 0, 0)")
        logger.info(f"Original shape: {orig_shape} -> Trimmed shape: {orig_shape}")
        return volume, (0, 0, 0), (0, 0, 0)

    # Padding detected on at least one edge - do full analysis
    logger.debug("Zero-padding detected on edges, performing full analysis...")

    if is_4d:
        # For 4D volumes (Z, C, Y, X), check across all channels - GPU-accelerated
        nonzero_mask = xp_any(volume > 0, axis=1)  # (Z, Y, X)
    else:
        # For 3D volumes (Z, Y, X)
        nonzero_mask = volume > 0

    # Find bounding box of non-zero voxels - GPU-accelerated
    z_nonzero = xp_any(nonzero_mask, axis=(1, 2))
    y_nonzero = xp_any(nonzero_mask, axis=(0, 2))
    x_nonzero = xp_any(nonzero_mask, axis=(0, 1))

    # Get min/max indices for each dimension
    z_indices = np.where(z_nonzero)[0]
    y_indices = np.where(y_nonzero)[0]
    x_indices = np.where(x_nonzero)[0]

    # Handle edge case: all zeros (shouldn't happen but be safe)
    if len(z_indices) == 0 or len(y_indices) == 0 or len(x_indices) == 0:
        logger.warning("Volume is entirely zeros, cannot remove padding")
        return volume, (0, 0, 0), (0, 0, 0)

    z_min, z_max = z_indices[0], z_indices[-1] + 1
    y_min, y_max = y_indices[0], y_indices[-1] + 1
    x_min, x_max = x_indices[0], x_indices[-1] + 1

    # Calculate offset and removed dimensions
    offset = (z_min, y_min, x_min)

    if is_4d:
        removed_dims = (
            orig_shape[0] - (z_max - z_min),
            orig_shape[2] - (y_max - y_min),
            orig_shape[3] - (x_max - x_min),
        )
        # Trim the volume
        trimmed = volume[z_min:z_max, :, y_min:y_max, x_min:x_max]
    else:
        removed_dims = (
            orig_shape[0] - (z_max - z_min),
            orig_shape[1] - (y_max - y_min),
            orig_shape[2] - (x_max - x_min),
        )
        # Trim the volume
        trimmed = volume[z_min:z_max, y_min:y_max, x_min:x_max]

    logger.info(f"Removed zero-padding: offset={offset}, removed={removed_dims}")
    logger.info(f"Original shape: {orig_shape} -> Trimmed shape: {trimmed.shape}")

    return trimmed, offset, removed_dims


def calculate_test_crop_coords(
    volume: np.ndarray,
    crop_percentage: float,
    crop_xy_only: bool = True,
    params: dict[str, Any] | None = None,
    min_roi_size: tuple[int, int, int] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """
    Calculate crop coordinates using GPU bounding box detection.

    Steps:
    1. Detect ROI bounding box around cells using GPU
    2. Enforce minimum ROI size to prevent small objects from creating tiny crops
    3. Calculate center crop within ROI based on percentage
    4. XY-only mode: crop XY to percentage, keep full Z-range
       All-dims mode: crop Z, Y, X equally to percentage

    Parameters
    ----------
    volume : ndarray
        Input volume (Z, Y, X) or (Z, C, Y, X)
    crop_percentage : float
        Percentage of ROI to keep (10-50)
    crop_xy_only : bool, optional
        If True, crop XY to percentage but keep full Z-range from ROI
        If False, crop Z, Y, X equally to percentage
        Default: True (for tall z-stacks)
    params : Dict[str, Any], optional
        Additional parameters for ROI detection
    min_roi_size : tuple[int, int, int], optional
        Minimum ROI size (min_z, min_y, min_x) in pixels. If detected ROI is smaller,
        it will be expanded to meet minimums. Default: (10, 256, 256)

    Returns
    -------
    crop_coords : tuple
        (z_min, z_max, y_min, y_max, x_min, x_max)
    original_dims : tuple
        (Z, Y, X) before crop
    cropped_dims : tuple
        (Z, Y, X) after crop

    Examples
    --------
    >>> # XY-only crop for tall spheroid (300 Z-planes)
    >>> coords, orig, crop = calculate_test_crop_coords(vol, 20, crop_xy_only=True)
    >>> # Original: 2048x2048x300 -> Cropped: 200x200x250 (keeps Z-range)

    >>> # All-dims crop for flat sample
    >>> coords, orig, crop = calculate_test_crop_coords(vol, 20, crop_xy_only=False)
    >>> # Original: 2048x2048x30 -> Cropped: 200x200x6 (crops all dims)
    """
    # Import ROI detection functions
    try:
        from bfs2.segmentation.roi_detection import detect_roi_connected_components, detect_roi_gpu
    except ImportError:
        logger.error("Failed to import ROI detection functions from bfs2.segmentation.roi_detection")
        raise

    # Handle 3D vs 4D volume
    roi_params = params or {}
    if volume.ndim == 4:
        # (Z, C, Y, X) - use specified channel for ROI detection (default: 0)
        roi_channel = int(roi_params.get("crop_roi_channel", 0))
        if roi_channel >= volume.shape[1]:
            logger.warning(f"crop_roi_channel {roi_channel} >= num_channels {volume.shape[1]}, using 0")
            roi_channel = 0
        roi_volume = volume[:, roi_channel, :, :]
        y_dim = volume.shape[2]
        x_dim = volume.shape[3]
        logger.info(f"4D volume detected (Z, C, Y, X): {volume.shape}, using channel {roi_channel} for ROI")
    elif volume.ndim == 3:
        # (Z, Y, X)
        roi_volume = volume
        y_dim = volume.shape[1]
        x_dim = volume.shape[2]
        logger.info(f"3D volume detected (Z, Y, X): {volume.shape}")
    else:
        raise ValueError(f"Unsupported volume dimensions: {volume.shape}. Expected 3D or 4D.")

    # Check if GPU should be used (default: True)
    use_gpu = str(roi_params.get("crop_use_gpu", "true")).lower() == "true"

    # 1. ROI detection to find bounding box around cells
    if use_gpu:
        logger.info("Detecting ROI using GPU bounding box method...")
    else:
        logger.info("Detecting ROI using CPU connected components method...")

    # Build ROI detection parameters
    # Map parameters to detect_roi_gpu() actual signature
    # Valid parameters: threshold, padding, min_size, method, keep_n_border, roi_skip_first_slice, roi_top_z_include_margin, roi_min_component_size

    # Map threshold mode to roi method
    threshold_mode = roi_params.get("crop_threshold_mode", "Auto (robust)")
    if threshold_mode == "Percentile":
        roi_method = "percentile"
    elif threshold_mode == "Manual Intensity":
        roi_method = "manual"
    else:
        roi_method = roi_params.get("roi_method", "robust")

    roi_kwargs = {
        "min_size": int(roi_params.get("roi_min_size", 5000)),
        "padding": tuple(map(int, roi_params.get("roi_padding", "5,20,20").split(","))),
        "method": roi_method,
        "roi_min_component_size": int(roi_params.get("roi_min_component_size", 5000)),
        "min_component_pct": float(roi_params.get("crop_min_component_pct", 0.5)),
    }

    # Handle threshold based on mode
    if roi_method == "percentile":
        # Use percentile with modal stretch (consistent with histogram display)
        # Modal stretch subtracts camera offset (mode) for better threshold detection
        percentile = float(roi_params.get("crop_threshold_percentile", 97.0))

        # Compute mode (camera offset) using histogram on subsample
        sample = roi_volume.ravel()[::100]  # Subsample for speed
        hist, bin_edges = np.histogram(sample, bins=256)
        mode_idx = np.argmax(hist)
        mode_value = (bin_edges[mode_idx] + bin_edges[mode_idx + 1]) / 2
        mode_uint16 = np.uint16(min(mode_value, 65535))

        # Apply modal stretch on SUBSAMPLE only (memory efficient - no full volume copy)
        # Use uint16 saturating subtraction: where(sample >= mode, sample - mode, 0)
        xp = get_array_module_from_array(sample)
        sample_stretched = xp.where(sample >= mode_uint16, sample - mode_uint16, xp.uint16(0))

        # Compute percentile on stretched subsample, then add mode back
        stretch_threshold = float(xp_percentile(sample_stretched, percentile))
        threshold = stretch_threshold + mode_value

        # Clean up subsample
        del sample, sample_stretched

        roi_kwargs["threshold"] = threshold
        logger.info(
            f"Using percentile {percentile:.1f}th with modal stretch: "
            f"mode={mode_value:.1f}, stretch_thr={stretch_threshold:.1f}, final={threshold:.1f}"
        )
    elif roi_method == "manual":
        # Use manual threshold value
        threshold = float(roi_params.get("crop_threshold_manual", 150.0))
        roi_kwargs["threshold"] = threshold
        logger.info(f"Using manual threshold = {threshold:.1f} for ROI detection")
    # 'robust' and 'otsu' auto-calculate thresholds

    try:
        if use_gpu:
            roi = detect_roi_gpu(roi_volume, **roi_kwargs)
        else:
            # CPU connected components (subset of roi_kwargs supported)
            cpu_kwargs = {
                "padding": roi_kwargs["padding"],
                "min_size": roi_kwargs["min_size"],
                "method": roi_kwargs["method"],
                "min_component_pct": roi_kwargs["min_component_pct"],
            }
            if "threshold" in roi_kwargs:
                cpu_kwargs["threshold"] = roi_kwargs["threshold"]
            roi = detect_roi_connected_components(roi_volume, **cpu_kwargs)
    except Exception as e:
        logger.error(f"ROI detection failed: {e}")
        raise RuntimeError(f"Failed to detect ROI for crop calculation: {e}") from e

    # Ensure ROI was detected (not None)
    if roi is None:
        raise RuntimeError("ROI detection returned None - no signal detected in volume")

    # roi format: (z_min, z_max, y_min, y_max, x_min, x_max)

    # 2. Enforce minimum ROI size to prevent small objects from creating tiny crops
    # Default minimum: 10 Z-planes, 256x256 XY
    if min_roi_size is None:
        min_z = int(roi_params.get("crop_min_roi_z", 10))
        min_y = int(roi_params.get("crop_min_roi_y", 256))
        min_x = int(roi_params.get("crop_min_roi_x", 256))
        min_roi_size = (min_z, min_y, min_x)

    roi_z = roi[1] - roi[0]
    roi_y = roi[3] - roi[2]
    roi_x = roi[5] - roi[4]

    # Expand ROI if smaller than minimum
    roi_list = list(roi)
    expanded = False

    if roi_z < min_roi_size[0]:
        expand_z = min_roi_size[0] - roi_z
        expand_before = expand_z // 2
        expand_after = expand_z - expand_before
        roi_list[0] = max(0, roi_list[0] - expand_before)
        roi_list[1] = min(roi_volume.shape[0], roi_list[1] + expand_after)
        roi_z = roi_list[1] - roi_list[0]
        expanded = True

    if roi_y < min_roi_size[1]:
        expand_y = min_roi_size[1] - roi_y
        expand_before = expand_y // 2
        expand_after = expand_y - expand_before
        roi_list[2] = max(0, roi_list[2] - expand_before)
        roi_list[3] = min(roi_volume.shape[1], roi_list[3] + expand_after)
        roi_y = roi_list[3] - roi_list[2]
        expanded = True

    if roi_x < min_roi_size[2]:
        expand_x = min_roi_size[2] - roi_x
        expand_before = expand_x // 2
        expand_after = expand_x - expand_before
        roi_list[4] = max(0, roi_list[4] - expand_before)
        roi_list[5] = min(roi_volume.shape[2], roi_list[5] + expand_after)
        roi_x = roi_list[5] - roi_list[4]
        expanded = True

    if expanded:
        roi = tuple(roi_list)
        logger.info(f"ROI expanded to minimum size: Z>={min_roi_size[0]}, Y>={min_roi_size[1]}, X>={min_roi_size[2]}")

    logger.info(
        f"ROI detected: Z={roi_z}, Y={roi_y}, X={roi_x} "
        f"(coords: Z={roi[0]}:{roi[1]}, Y={roi[2]}:{roi[3]}, X={roi[4]}:{roi[5]})"
    )

    # 3. Calculate center crop within ROI
    if crop_xy_only:
        # XY-only mode: crop XY to percentage, keep full Z-range
        crop_z_size = roi_z  # Keep all Z planes
        crop_y_size = int(roi_y * crop_percentage / 100)
        crop_x_size = int(roi_x * crop_percentage / 100)
        logger.info(f"XY-only crop mode: keeping full Z-range ({roi_z} planes), cropping XY to {crop_percentage}%")
    else:
        # All-dims mode: crop Z, Y, X equally
        crop_z_size = int(roi_z * crop_percentage / 100)
        crop_y_size = int(roi_y * crop_percentage / 100)
        crop_x_size = int(roi_x * crop_percentage / 100)
        logger.info(f"All-dims crop mode: cropping Z, Y, X to {crop_percentage}%")

    # Ensure minimum sizes
    crop_z_size = max(1, crop_z_size)
    crop_y_size = max(10, crop_y_size)
    crop_x_size = max(10, crop_x_size)

    # 4. Determine crop bounds based on percentage

    if crop_percentage >= 100:
        # 100%: Use exact ROI bounds - no padding, no recentering
        z_min, z_max = roi[0], roi[1]
        y_min, y_max = roi[2], roi[3]
        x_min, x_max = roi[4], roi[5]
        logger.info("Crop 100%: using exact ROI bounds")
    else:
        # <100%: Center crop on signal centroid within ROI

        # Extract ROI region and calculate intensity-weighted centroid
        roi_region = roi_volume[roi[0] : roi[1], roi[2] : roi[3], roi[4] : roi[5]]

        # Use threshold to find foreground signal
        try:
            from skimage.filters import threshold_otsu

            thr = threshold_otsu(roi_region)
        except Exception:
            thr = xp_percentile(roi_region, 95)

        fg_mask = roi_region > thr

        if xp_any(fg_mask):
            # Calculate centroid of foreground pixels
            xp = get_array_module_from_array(fg_mask)
            z_coords, y_coords, x_coords = xp.where(fg_mask)
            # Use .item() for safe CuPy/NumPy to Python scalar conversion
            mean_z = xp_mean(z_coords)
            mean_y = xp_mean(y_coords)
            mean_x = xp_mean(x_coords)
            centroid_z = int(mean_z.item() if hasattr(mean_z, "item") else mean_z) + roi[0]
            centroid_y = int(mean_y.item() if hasattr(mean_y, "item") else mean_y) + roi[2]
            centroid_x = int(mean_x.item() if hasattr(mean_x, "item") else mean_x) + roi[4]
        else:
            # Fallback to bounding box center
            centroid_z = (roi[0] + roi[1]) // 2
            centroid_y = (roi[2] + roi[3]) // 2
            centroid_x = (roi[4] + roi[5]) // 2

        # Calculate ROI center for comparison
        roi_center_z = (roi[0] + roi[1]) // 2
        roi_center_y = (roi[2] + roi[3]) // 2
        roi_center_x = (roi[4] + roi[5]) // 2
        logger.info(f"Signal centroid: Z={centroid_z}, Y={centroid_y}, X={centroid_x}")
        logger.info(f"ROI center: Z={roi_center_z}, Y={roi_center_y}, X={roi_center_x}")
        logger.info(
            f"Centroid offset from ROI center: dZ={centroid_z - roi_center_z}, dY={centroid_y - roi_center_y}, dX={centroid_x - roi_center_x}"
        )

        # Calculate symmetric bounds around centroid
        z_half = crop_z_size // 2
        y_half = crop_y_size // 2
        x_half = crop_x_size // 2

        z_min = centroid_z - z_half
        z_max = centroid_z + (crop_z_size - z_half)
        y_min = centroid_y - y_half
        y_max = centroid_y + (crop_y_size - y_half)
        x_min = centroid_x - x_half
        x_max = centroid_x + (crop_x_size - x_half)

        logger.info(f"Initial crop bounds (before clipping): Z={z_min}:{z_max}, Y={y_min}:{y_max}, X={x_min}:{x_max}")

        # Clip to ROI bounds to avoid including black space outside detected region
        if z_min < roi[0]:
            z_max += roi[0] - z_min
            z_min = roi[0]
        if z_max > roi[1]:
            z_min -= z_max - roi[1]
            z_max = roi[1]
        z_min = max(roi[0], z_min)
        z_max = min(roi[1], z_max)

        if y_min < roi[2]:
            y_max += roi[2] - y_min
            y_min = roi[2]
        if y_max > roi[3]:
            y_min -= y_max - roi[3]
            y_max = roi[3]
        y_min = max(roi[2], y_min)
        y_max = min(roi[3], y_max)

        if x_min < roi[4]:
            x_shift = roi[4] - x_min
            x_max += x_shift
            x_min = roi[4]
            logger.debug(f"X bounds shifted right by {x_shift} to stay within ROI")
        if x_max > roi[5]:
            x_shift = x_max - roi[5]
            x_min -= x_shift
            x_max = roi[5]
            logger.debug(f"X bounds shifted left by {x_shift} to stay within ROI")
        x_min = max(roi[4], x_min)
        x_max = min(roi[5], x_max)

        logger.info(f"Final crop bounds (after clipping): Z={z_min}:{z_max}, Y={y_min}:{y_max}, X={x_min}:{x_max}")

    # Return coordinates and dimensions
    crop_coords = (z_min, z_max, y_min, y_max, x_min, x_max)
    original_dims = (volume.shape[0], y_dim, x_dim)
    cropped_dims = (z_max - z_min, y_max - y_min, x_max - x_min)

    logger.info(f"Crop coordinates: Z={z_min}:{z_max}, Y={y_min}:{y_max}, X={x_min}:{x_max}")
    logger.info(f"Dimensions: {original_dims} -> {cropped_dims} ({crop_percentage}%)")

    reduction = (
        (cropped_dims[0] * cropped_dims[1] * cropped_dims[2])
        / (original_dims[0] * original_dims[1] * original_dims[2])
        * 100
    )
    logger.info(f"Volume reduction: {100 - reduction:.1f}% smaller ({reduction:.2f}% of original)")

    return crop_coords, original_dims, cropped_dims


def apply_crop_to_volume(
    volume: np.ndarray,
    crop_coords: tuple[int, int, int, int, int, int],
    axes: str | None = None,
) -> np.ndarray:
    """
    Apply crop coordinates to volume.

    Parameters
    ----------
    volume : ndarray
        Input volume (Z, Y, X) or (Z, C, Y, X) or (T, Z, Y, X) or (T, Z, C, Y, X)
    crop_coords : tuple
        (z_min, z_max, y_min, y_max, x_min, x_max)
    axes : str, optional
        Explicit axis order for 4D volumes. One of "ZCYX" or "TZYX".
        If None, uses heuristic (shape[1] < 10 -> ZCYX, else TZYX).

    Returns
    -------
    cropped : ndarray
        Cropped volume with same number of dimensions

    Examples
    --------
    >>> # 3D volume
    >>> vol = np.random.rand(100, 512, 512)
    >>> coords = (10, 60, 100, 300, 100, 300)
    >>> cropped = apply_crop_to_volume(vol, coords)
    >>> cropped.shape
    (50, 200, 200)

    >>> # 4D volume (Z, C, Y, X) - explicit axes
    >>> vol = np.random.rand(100, 2, 512, 512)
    >>> cropped = apply_crop_to_volume(vol, coords, axes="ZCYX")
    >>> cropped.shape
    (50, 2, 200, 200)
    """
    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

    if volume.ndim == 3:
        # (Z, Y, X)
        return volume[z_min:z_max, y_min:y_max, x_min:x_max]
    elif volume.ndim == 4:
        # Use explicit axes if provided
        if axes is not None:
            axes_upper = axes.upper()
            if axes_upper == "ZCYX":
                return volume[z_min:z_max, :, y_min:y_max, x_min:x_max]
            elif axes_upper == "TZYX":
                return volume[:, z_min:z_max, y_min:y_max, x_min:x_max]
            else:
                raise ValueError(f"Unsupported axes '{axes}' for 4D volume. Use 'ZCYX' or 'TZYX'.")

        # Fallback heuristic: if second dimension is small (<10), likely channels
        # Warn if the heuristic is ambiguous (small Z could be confused with channels)
        z_crop_size = z_max - z_min
        if volume.shape[1] < 10 and z_crop_size <= volume.shape[1]:
            logger.warning(
                f"Ambiguous 4D volume shape {volume.shape}: dim[1]={volume.shape[1]} could be "
                f"channels (ZCYX) or small Z-stack (TZYX). Assuming ZCYX. "
                f"Pass axes='TZYX' to treat as time series."
            )
        if volume.shape[1] < 10:
            # (Z, C, Y, X)
            return volume[z_min:z_max, :, y_min:y_max, x_min:x_max]
        else:
            # (T, Z, Y, X) - treat first dimension as time
            return volume[:, z_min:z_max, y_min:y_max, x_min:x_max]
    elif volume.ndim == 5:
        # (T, Z, C, Y, X)
        return volume[:, z_min:z_max, :, y_min:y_max, x_min:x_max]
    else:
        raise ValueError(f"Unsupported volume dimensions: {volume.shape}")


def get_crop_suffix(params: dict[str, str]) -> str:
    """
    Get folder suffix based on crop settings.

    Parameters
    ----------
    params : dict
        Processing parameters

    Returns
    -------
    str
        "_Crop" if crop enabled, else ""

    Examples
    --------
    >>> params = {"crop_enabled": "True"}
    >>> get_crop_suffix(params)
    '_Crop'
    >>> params = {"crop_enabled": "False"}
    >>> get_crop_suffix(params)
    ''
    """
    # Import get_param locally to avoid circular import
    try:
        # Try to import from BFS if running in that context
        import sys

        if "BFS" in sys.modules:
            from BFS import get_param

            crop_enabled = get_param(params, "crop_enabled", False)
        else:
            # Fallback: direct dictionary access with type conversion
            crop_enabled_str = params.get("crop_enabled", "False")
            crop_enabled = crop_enabled_str in ["True", "true", "1", True]
    except Exception:
        # Fallback: direct dictionary access
        crop_enabled_str = params.get("crop_enabled", "False")
        crop_enabled = crop_enabled_str in ["True", "true", "1", True]

    if crop_enabled:
        return "_Crop"
    return ""


def get_output_folder_name_with_crop(base_name: str, params: dict[str, str]) -> str:
    """
    Append _Crop suffix to folder name if crop enabled.

    Parameters
    ----------
    base_name : str
        Base folder name (e.g., "Raw_Denoised")
    params : dict
        Processing parameters

    Returns
    -------
    str
        Folder name with _Crop suffix if enabled

    Examples
    --------
    >>> get_output_folder_name_with_crop("Raw_Denoised", {"crop_enabled": "True"})
    'Raw_Denoised_Crop'
    >>> get_output_folder_name_with_crop("Raw_Denoised", {"crop_enabled": "False"})
    'Raw_Denoised'
    """
    suffix = get_crop_suffix(params)
    return f"{base_name}{suffix}"
