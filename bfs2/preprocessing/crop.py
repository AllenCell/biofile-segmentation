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
>>> # Original: 2048×2048×300 → Cropped: 200×200×250 (XY cropped, Z-range kept)
>>>
>>> # Apply crop to volume
>>> cropped = apply_crop_to_volume(volume, coords)
"""

import logging
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


def remove_zero_padded_borders(
    volume: np.ndarray
) -> tuple[np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    """
    Remove zero-padded border voxels from a 3D or 4D volume.

    Finds the tight bounding box around all non-zero voxels and returns
    the trimmed volume along with offset information.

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

    if is_4d:
        # For 4D volumes (Z, C, Y, X), check across all channels
        # Create max projection across channels to find any non-zero voxels
        nonzero_mask = np.any(volume > 0, axis=1)  # (Z, Y, X)
    else:
        # For 3D volumes (Z, Y, X)
        nonzero_mask = volume > 0

    # Find bounding box of non-zero voxels
    z_nonzero = np.any(nonzero_mask, axis=(1, 2))
    y_nonzero = np.any(nonzero_mask, axis=(0, 2))
    x_nonzero = np.any(nonzero_mask, axis=(0, 1))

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

    orig_shape = volume.shape
    if is_4d:
        removed_dims = (
            orig_shape[0] - (z_max - z_min),
            orig_shape[2] - (y_max - y_min),
            orig_shape[3] - (x_max - x_min)
        )
        # Trim the volume
        trimmed = volume[z_min:z_max, :, y_min:y_max, x_min:x_max]
    else:
        removed_dims = (
            orig_shape[0] - (z_max - z_min),
            orig_shape[1] - (y_max - y_min),
            orig_shape[2] - (x_max - x_min)
        )
        # Trim the volume
        trimmed = volume[z_min:z_max, y_min:y_max, x_min:x_max]

    logger.info(f"Removed zero-padding: offset={offset}, removed={removed_dims}")
    logger.info(f"Original shape: {orig_shape} → Trimmed shape: {trimmed.shape}")

    return trimmed, offset, removed_dims


def calculate_test_crop_coords(
    volume: np.ndarray,
    crop_percentage: float,
    crop_xy_only: bool = True,
    params: Optional[dict[str, Any]] = None
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """
    Calculate crop coordinates using GPU bounding box detection.

    Steps:
    1. Detect ROI bounding box around cells using GPU
    2. Calculate center crop within ROI based on percentage
    3. XY-only mode: crop XY to percentage, keep full Z-range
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
    >>> # Original: 2048×2048×300 → Cropped: 200×200×250 (keeps Z-range)

    >>> # All-dims crop for flat sample
    >>> coords, orig, crop = calculate_test_crop_coords(vol, 20, crop_xy_only=False)
    >>> # Original: 2048×2048×30 → Cropped: 200×200×6 (crops all dims)
    """
    # Import ROI detection function
    try:
        from bfs2.segmentation.roi_detection import detect_roi_gpu
    except ImportError:
        logger.error("Failed to import detect_roi_gpu from bfs2.segmentation.roi_detection")
        raise

    # Handle 3D vs 4D volume
    if volume.ndim == 4:
        # (Z, C, Y, X) - use first channel for ROI detection
        roi_volume = volume[:, 0, :, :]
        logger.info(f"4D volume detected (Z, C, Y, X): {volume.shape}, using channel 0 for ROI")
    elif volume.ndim == 3:
        # (Z, Y, X)
        roi_volume = volume
        logger.info(f"3D volume detected (Z, Y, X): {volume.shape}")
    else:
        raise ValueError(f"Unsupported volume dimensions: {volume.shape}. Expected 3D or 4D.")

    # 1. GPU ROI detection to find bounding box around cells
    logger.info("Detecting ROI using GPU bounding box method...")

    # Build ROI detection parameters
    roi_params = params or {}

    # Map parameters to detect_roi_gpu() actual signature
    # Valid parameters: threshold, padding, min_size, method, keep_n_border, roi_skip_first_slice, roi_top_z_include_margin, roi_min_component_size
    roi_kwargs = {
        'min_size': int(roi_params.get('roi_min_size', 5000)),
        'padding': tuple(map(int, roi_params.get('roi_padding', '5,20,20').split(','))),
        'method': roi_params.get('roi_method', 'otsu'),
        'roi_min_component_size': int(roi_params.get('roi_min_component_size', 5000)),
    }

    # Only add threshold if method is not 'otsu' (otsu auto-calculates threshold)
    if roi_kwargs['method'] != 'otsu' and 'roi_percentile_value' in roi_params:
        roi_kwargs['threshold'] = float(roi_params.get('roi_percentile_value', 95.0))

    try:
        roi = detect_roi_gpu(roi_volume, **roi_kwargs)
    except Exception as e:
        logger.error(f"ROI detection failed: {e}")
        raise RuntimeError(f"Failed to detect ROI for crop calculation: {e}")

    # roi format: (z_min, z_max, y_min, y_max, x_min, x_max)

    # 2. Calculate ROI dimensions
    roi_z = roi[1] - roi[0]
    roi_y = roi[3] - roi[2]
    roi_x = roi[5] - roi[4]

    logger.info(f"ROI detected: Z={roi_z}, Y={roi_y}, X={roi_x} "
                f"(coords: Z={roi[0]}:{roi[1]}, Y={roi[2]}:{roi[3]}, X={roi[4]}:{roi[5]})")

    # 3. Calculate center crop within ROI
    if crop_xy_only:
        # XY-only mode: crop XY to percentage, keep full Z-range
        crop_z_size = roi_z  # Keep all Z planes
        crop_y_size = int(roi_y * crop_percentage / 100)
        crop_x_size = int(roi_x * crop_percentage / 100)
        logger.info(f"XY-only crop mode: keeping full Z-range ({roi_z} planes), "
                   f"cropping XY to {crop_percentage}%")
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

    # 4. Center the crop within ROI
    roi_center_z = roi[0] + roi_z // 2
    roi_center_y = roi[2] + roi_y // 2
    roi_center_x = roi[4] + roi_x // 2

    z_min = max(0, roi_center_z - crop_z_size // 2)
    z_max = min(volume.shape[0], z_min + crop_z_size)

    y_dim = volume.shape[1] if volume.ndim == 3 else volume.shape[2]
    y_min = max(0, roi_center_y - crop_y_size // 2)
    y_max = min(y_dim, y_min + crop_y_size)

    x_dim = volume.shape[2] if volume.ndim == 3 else volume.shape[3]
    x_min = max(0, roi_center_x - crop_x_size // 2)
    x_max = min(x_dim, x_min + crop_x_size)

    # Return coordinates and dimensions
    crop_coords = (z_min, z_max, y_min, y_max, x_min, x_max)
    original_dims = (volume.shape[0], y_dim, x_dim)
    cropped_dims = (z_max - z_min, y_max - y_min, x_max - x_min)

    logger.info(f"Crop coordinates: Z={z_min}:{z_max}, Y={y_min}:{y_max}, X={x_min}:{x_max}")
    logger.info(f"Dimensions: {original_dims} → {cropped_dims} ({crop_percentage}%)")

    reduction = (cropped_dims[0] * cropped_dims[1] * cropped_dims[2]) / \
                (original_dims[0] * original_dims[1] * original_dims[2]) * 100
    logger.info(f"Volume reduction: {100 - reduction:.1f}% smaller ({reduction:.2f}% of original)")

    return crop_coords, original_dims, cropped_dims


def apply_crop_to_volume(
    volume: np.ndarray,
    crop_coords: tuple[int, int, int, int, int, int]
) -> np.ndarray:
    """
    Apply crop coordinates to volume.

    Parameters
    ----------
    volume : ndarray
        Input volume (Z, Y, X) or (Z, C, Y, X) or (T, Z, Y, X) or (T, Z, C, Y, X)
    crop_coords : tuple
        (z_min, z_max, y_min, y_max, x_min, x_max)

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

    >>> # 4D volume (Z, C, Y, X)
    >>> vol = np.random.rand(100, 2, 512, 512)
    >>> cropped = apply_crop_to_volume(vol, coords)
    >>> cropped.shape
    (50, 2, 200, 200)
    """
    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords

    if volume.ndim == 3:
        # (Z, Y, X)
        return volume[z_min:z_max, y_min:y_max, x_min:x_max]
    elif volume.ndim == 4:
        # Could be (Z, C, Y, X) or (T, Z, Y, X)
        # Heuristic: if second dimension is small (<10), likely channels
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
        if 'BFS' in sys.modules:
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
