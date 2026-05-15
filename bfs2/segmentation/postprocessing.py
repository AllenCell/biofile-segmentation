"""
Post-processing utilities for segmentation masks.

This module provides GPU-accelerated object filtering and label uniqueness validation.

Original source: lines 1864-2027
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


def ensure_unique_labels(mask: np.ndarray | None) -> np.ndarray | None:
    """
    Ensure that every connected component has a unique label value.

    If the number of unique non-zero labels is less than the number of
    connected components, then at least one label ID is reused in multiple
    disconnected regions. In that case, relabel the entire mask to sequential
    IDs per connected component.

    Parameters
    ----------
    mask : np.ndarray or None
        Input label mask (Z,Y,X)

    Returns
    -------
    corrected_mask : np.ndarray or None
        Mask with unique labels, or None if input was None

    Notes
    -----
    Original implementation: lines 2000-2027

    This situation can occur after 2D+stitching if the same label ID is assigned
    to disconnected objects across slices.

    Examples
    --------
    >>> # Create mask with reused label ID
    >>> mask = np.zeros((10, 100, 100), dtype=np.uint16)
    >>> mask[0:3, 10:30, 10:30] = 1  # First object with ID 1
    >>> mask[6:9, 60:80, 60:80] = 1  # Second disconnected object also ID 1
    >>> corrected = ensure_unique_labels(mask)
    >>> # corrected will have unique IDs for each connected component
    """
    try:
        if mask is None or (isinstance(mask, np.ndarray) and mask.size == 0):
            return mask

        unique_ids = np.unique(mask)
        unique_ids = unique_ids[unique_ids > 0]
        num_ids = int(unique_ids.size)

        from skimage.measure import label as cc_label
        cc = cc_label(mask > 0, connectivity=1)
        num_cc = int(cc.max())

        logger.info(f"Label uniqueness check -> unique_ids={num_ids}, connected_components={num_cc}")

        if num_cc > num_ids:
            logger.warning(
                "Detected label ID reuse across disconnected regions; "
                "relabeling to sequential unique IDs"
            )
            # Use cc labels as final mask
            return cc.astype(np.uint16)

        return mask

    except Exception as e:
        logger.warning(f"Label uniqueness check failed: {e}")
        return mask


def filter_small_objects_gpu(
    masks: np.ndarray,
    min_z_slices: int = 2,
    min_volume: int = 50,
    use_gpu: bool = True
) -> np.ndarray:
    """
    GPU-accelerated filtering to remove small objects and single-slice artifacts.

    Parameters
    ----------
    masks : np.ndarray
        3D numpy array with labeled objects (Z,Y,X)
    min_z_slices : int, optional
        Minimum number of Z slices an object must span (default: 2)
    min_volume : int, optional
        Minimum voxel volume (number of pixels) an object must have (default: 50)
    use_gpu : bool, optional
        Use GPU acceleration if available (default: True)

    Returns
    -------
    filtered_masks : np.ndarray
        Filtered masks with small objects and artifacts removed

    Notes
    -----
    Original implementation: lines 1864-1890 (wrapper), 1892-1927 (GPU), 1929-1970 (CPU)

    GPU implementation uses vectorized operations for maximum performance.
    Falls back to CPU if CuPy unavailable or use_gpu=False.

    Examples
    --------
    >>> masks = np.random.randint(0, 100, (50, 512, 512), dtype=np.uint16)
    >>> filtered = filter_small_objects_gpu(masks, min_z_slices=4, min_volume=5000)
    >>> # Objects not meeting criteria will be removed (set to 0)
    """
    logger.info(f"GPU filtering objects: min_z_slices={min_z_slices}, min_volume={min_volume}")

    # Try GPU acceleration first
    if use_gpu:
        try:
            import cupy  # noqa: F401
            return _filter_small_objects_gpu_impl(masks, min_z_slices, min_volume)
        except ImportError:
            logger.info("CuPy not available, using CPU filtering")
        except Exception as e:
            logger.warning(f"GPU filtering failed: {e}, falling back to CPU")

    # CPU fallback
    return _filter_small_objects_cpu_impl(masks, min_z_slices, min_volume)


def _filter_small_objects_gpu_impl(
    masks: np.ndarray,
    min_z_slices: int,
    min_volume: int
) -> np.ndarray:
    """
    GPU implementation of small object filtering using CuPy (vectorized).

    Parameters
    ----------
    masks : np.ndarray
        3D label mask (Z,Y,X)
    min_z_slices : int
        Minimum Z slices an object must span
    min_volume : int
        Minimum voxel count

    Returns
    -------
    filtered_masks : np.ndarray
        Filtered masks (CPU array)

    Notes
    -----
    Original implementation: lines 1892-1927

    This implementation is fully vectorized on GPU for maximum performance.
    Preserves original object IDs for kept objects.
    """
    import cupy as cp

    masks_gpu = cp.asarray(masks)
    if masks_gpu.size == 0:
        return masks

    num_labels = int(cp.max(masks_gpu)) + 1
    if num_labels <= 1:
        return masks

    # Per-label volumes (vectorized bincount)
    masks_flat = masks_gpu.ravel().astype(cp.int32)
    counts = cp.bincount(masks_flat, minlength=num_labels)
    counts = counts.astype(cp.int64)

    # Per-label z-span using vectorized (label, z) pair encoding
    # This avoids the per-slice loop that caused O(Z) GPU operations
    Z, Y, X = masks_gpu.shape

    # Get foreground voxel indices and their labels
    fg_indices = cp.nonzero(masks_flat)[0]
    if fg_indices.size == 0:
        # No foreground voxels, return original
        return masks

    labels_fg = masks_flat[fg_indices]

    # Compute z-coordinates from flat indices
    z_fg = (fg_indices // (Y * X)).astype(cp.int64)

    # Encode (label, z) pairs as single integer: pair = label * (Z+1) + z
    key_base = Z + 1
    pairs = labels_fg.astype(cp.int64) * key_base + z_fg

    # Find unique (label, z) pairs - each unique pair means label appears in that z-slice
    unique_pairs = cp.unique(pairs)

    # Decode labels from pairs: label = pair // key_base
    pair_labels = (unique_pairs // key_base).astype(cp.int32)

    # Count how many z-slices each label appears in (z-span)
    z_span_full = cp.bincount(pair_labels, minlength=num_labels)
    z_span = z_span_full[1:]  # exclude background (label 0)

    # Keep criteria for labels 1..N-1 (background label 0 excluded)
    keep = (z_span >= int(min_z_slices)) & (counts[1:] >= int(min_volume))
    keep_ids = cp.where(keep)[0] + 1

    # Build LUT that preserves original IDs; drop others to 0
    lut = cp.zeros(num_labels, dtype=masks_gpu.dtype)
    lut[keep_ids] = keep_ids.astype(masks_gpu.dtype)
    filtered_masks_gpu = lut[masks_gpu]

    filtered_masks = cp.asnumpy(filtered_masks_gpu)

    # Clean up GPU memory
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass

    kept_count = int(keep.sum().get())
    removed_count = int(counts[1:].size - kept_count)
    logger.info(f"GPU filtering: kept ~{kept_count} objects, removed ~{removed_count} objects")

    return filtered_masks


def _filter_small_objects_cpu_impl(
    masks: np.ndarray,
    min_z_slices: int,
    min_volume: int
) -> np.ndarray:
    """
    CPU implementation of small object filtering.

    Parameters
    ----------
    masks : np.ndarray
        3D label mask (Z,Y,X)
    min_z_slices : int
        Minimum Z slices an object must span
    min_volume : int
        Minimum voxel count

    Returns
    -------
    filtered_masks : np.ndarray
        Filtered masks

    Notes
    -----
    Original implementation: lines 1929-1970

    Iterates over each object and checks volume and Z-span criteria.
    Preserves original object IDs for kept objects.
    """
    # Get unique object IDs
    unique_ids = np.unique(masks)
    unique_ids = unique_ids[unique_ids > 0]  # Exclude background

    if len(unique_ids) == 0:
        logger.info("No objects found in masks")
        return masks

    # Create output mask
    filtered_masks = np.zeros_like(masks)
    kept_count = 0
    removed_count = 0

    # Process each object
    for obj_id in unique_ids:
        # Find object pixels
        obj_mask = (masks == obj_id)

        # Calculate volume (number of voxels)
        volume = np.sum(obj_mask)

        # Find Z slices where this object appears
        z_coords = np.where(obj_mask)[0]
        if len(z_coords) > 0:
            z_span = len(np.unique(z_coords))
        else:
            z_span = 0

        # Apply filtering criteria
        if z_span >= min_z_slices and volume >= min_volume:
            # Keep this object
            filtered_masks[obj_mask] = obj_id
            kept_count += 1
        else:
            # Remove this object
            removed_count += 1
            logger.debug(f"Removed object {obj_id}: z_span={z_span}, volume={volume}")

    logger.info(f"CPU filtering: kept {kept_count} objects, removed {removed_count} objects")
    return filtered_masks


def filter_single_slice_objects(
    masks: np.ndarray,
    min_z_slices: int = 2,
    min_volume: int = 50,
    use_gpu: bool = True,
    enable_filtering: bool = True
) -> np.ndarray:
    """
    Enhanced filtering that removes both single-slice artifacts and small debris objects.

    This is a convenience wrapper around filter_small_objects_gpu with enable flag.

    Parameters
    ----------
    masks : np.ndarray
        3D numpy array with labeled objects (Z,Y,X)
    min_z_slices : int, optional
        Minimum number of Z slices an object must span to be kept (default: 2)
    min_volume : int, optional
        Minimum voxel count (default: 50)
    use_gpu : bool, optional
        Use GPU acceleration if available (default: True)
    enable_filtering : bool, optional
        Master switch for filtering (default: True)

    Returns
    -------
    filtered_masks : np.ndarray
        Filtered masks with small objects and artifacts removed

    Notes
    -----
    Original implementation: lines 1972-1994

    Examples
    --------
    >>> masks = np.random.randint(0, 100, (50, 512, 512), dtype=np.uint16)
    >>> filtered = filter_single_slice_objects(
    ...     masks,
    ...     min_z_slices=4,
    ...     min_volume=5000,
    ...     enable_filtering=True
    ... )
    """
    # Check if filtering is enabled
    if not enable_filtering:
        logger.info("Object filtering disabled, returning original masks")
        return masks

    logger.info(
        f"Applying object filtering: min_z_slices={min_z_slices}, "
        f"min_volume={min_volume}, use_gpu={use_gpu}"
    )

    return filter_small_objects_gpu(
        masks,
        min_z_slices=min_z_slices,
        min_volume=min_volume,
        use_gpu=use_gpu
    )
