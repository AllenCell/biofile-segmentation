"""
Post-processing utilities for segmentation masks.

This module provides GPU-accelerated object filtering and label uniqueness validation.

Original source: lines 1864-2027
"""

import logging

import numpy as np

from bfs2.segmentation import memfix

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
            logger.warning("Detected label ID reuse across disconnected regions; relabeling to sequential unique IDs")
            # Use cc labels as final mask
            return cc.astype(np.uint16)

        return mask

    except Exception as e:
        logger.warning(f"Label uniqueness check failed: {e}")
        return mask


def filter_small_objects_gpu(
    masks: np.ndarray, min_z_slices: int = 2, min_volume: int = 50, use_gpu: bool = True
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
        filtered = None
        try:
            import cupy  # noqa: F401

            filtered = _filter_small_objects_gpu_impl(masks, min_z_slices, min_volume)
        except ImportError:
            logger.info("CuPy not available, using CPU filtering")
        except Exception as e:
            logger.warning(f"GPU filtering failed: {e}, falling back to CPU")
        if memfix.enabled("alloc"):
            # The GPU pass's device arrays, and a failure's traceback, are released by now, so
            # this returns their blocks to the driver (free_all_blocks() skips referenced ones).
            # Best-effort: on a broken runtime it must not replace the CPU fallback (issue #235).
            from bfs2.utils.xp import free_gpu_memory

            try:
                free_gpu_memory(full=True)
            except Exception:
                logger.debug("CuPy memory-pool free skipped (runtime unavailable)")
        if filtered is not None:
            return filtered

    # CPU fallback
    return _filter_small_objects_cpu_impl(masks, min_z_slices, min_volume)


def _filter_small_objects_gpu_impl(masks: np.ndarray, min_z_slices: int, min_volume: int) -> np.ndarray:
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
    # Promote 2D to 3D for consistent indexing
    was_2d = masks_gpu.ndim == 2
    if was_2d:  # pragma: no cover — GPU-only path
        masks_gpu = masks_gpu[cp.newaxis, :, :]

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

    if not memfix.enabled("alloc"):
        # Clean up GPU memory (the device arrays above are still referenced here; seg_memfix
        # "alloc" frees the pool after they are released instead)
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    kept_count = int(keep.sum().get())
    removed_count = int(counts[1:].size - kept_count)
    logger.info(f"GPU filtering: kept ~{kept_count} objects, removed ~{removed_count} objects")

    if was_2d:  # pragma: no cover — GPU-only path
        filtered_masks = filtered_masks[0]
    return filtered_masks


def _filter_small_objects_cpu_impl(masks: np.ndarray, min_z_slices: int, min_volume: int) -> np.ndarray:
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
    # Promote 2D to 3D for consistent indexing
    was_2d = masks.ndim == 2
    if was_2d:
        masks = masks[np.newaxis, :, :]

    # Get unique object IDs
    unique_ids = np.unique(masks)
    unique_ids = unique_ids[unique_ids > 0]  # Exclude background

    if len(unique_ids) == 0:
        logger.info("No objects found in masks")
        return masks[0] if was_2d else masks

    # Create output mask
    filtered_masks = np.zeros_like(masks)
    kept_count = 0
    removed_count = 0

    # Process each object
    for obj_id in unique_ids:
        # Find object pixels
        obj_mask = masks == obj_id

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
    if was_2d:
        filtered_masks = filtered_masks[0]
    return filtered_masks


def filter_single_slice_objects(
    masks: np.ndarray, min_z_slices: int = 2, min_volume: int = 50, use_gpu: bool = True, enable_filtering: bool = True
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

    logger.info(f"Applying object filtering: min_z_slices={min_z_slices}, min_volume={min_volume}, use_gpu={use_gpu}")

    return filter_small_objects_gpu(masks, min_z_slices=min_z_slices, min_volume=min_volume, use_gpu=use_gpu)


# =============================================================================
# Fragment Fixing Functions
# =============================================================================


def fix_plane_disconnected_fragments(
    masks: np.ndarray,
    fragment_max_pct: float = 0.1,
    use_gpu: bool = True,
) -> tuple[np.ndarray, int]:
    """
    Fix per-plane disconnected fragments by reassigning to Z-connected neighbors.

    For each Z-slice, identifies 2D connected components of each label. Components
    that are NOT Z-connected to the main body of their label are considered fragments.
    These fragments are reassigned to neighbors, prioritizing Z-connectivity over
    2D perimeter contact.

    This corrects Cellpose flow artifacts where pixel flows "bleed" across nucleus
    boundaries, causing voxels to be assigned to the wrong label.

    Parameters
    ----------
    masks : np.ndarray
        3D label mask (Z, Y, X)
    fragment_max_pct : float
        Maximum fragment size as fraction of label's total volume (default 10%).
        Fragments larger than this are kept with their original label.
    use_gpu : bool
        Use GPU acceleration if available (default: True)

    Returns
    -------
    result : np.ndarray
        Corrected masks with fragments reassigned
    reassign_count : int
        Total number of voxels reassigned

    Notes
    -----
    Algorithm:
    1. For each Z-slice and each label, find 2D connected components
    2. Identify the "main" CC (Z-connected to same label in adjacent slices)
    3. For non-main CCs (fragments) below size threshold:
       a. Priority 1: Find Z-connected neighbor in adjacent slices
       b. Priority 2: Fall back to largest perimeter contact
    4. Reassign fragment voxels to best neighbor

    Examples
    --------
    >>> masks = load_segmentation_masks()
    >>> fixed_masks, count = fix_plane_disconnected_fragments(masks, fragment_max_pct=0.1)
    >>> print(f"Reassigned {count} voxels")
    """
    logger.info(f"Fixing plane-disconnected fragments: fragment_max_pct={fragment_max_pct}")

    if masks is None or masks.size == 0:
        return masks, 0

    # Single Z-slice or 2D: no planes to fix
    if masks.ndim == 2 or masks.shape[0] == 1:
        return masks, 0

    # Try GPU acceleration first
    if use_gpu:
        try:
            import cupy  # noqa: F401

            return _fix_plane_disconnected_gpu_impl(masks, fragment_max_pct)
        except ImportError:
            logger.info("CuPy not available, using CPU implementation")
        except Exception as e:
            logger.warning(f"GPU fragment fixing failed: {e}, falling back to CPU")

    # CPU fallback
    return _fix_plane_disconnected_cpu_impl(masks, fragment_max_pct)


def _fix_plane_disconnected_gpu_impl(
    masks: np.ndarray,
    fragment_max_pct: float,
) -> tuple[np.ndarray, int]:
    """
    GPU-accelerated implementation of per-plane disconnected fragment correction.

    Uses CuPy for vectorized operations where possible, with per-slice 2D connected
    component analysis. The algorithm processes all Z-slices with GPU acceleration
    for label volume computation and neighbor finding.

    Optimization: Pre-filters to only process labels that have touching neighbors,
    skipping isolated nuclei entirely.

    Parameters
    ----------
    masks : np.ndarray
        3D label mask (Z, Y, X)
    fragment_max_pct : float
        Maximum fragment size as fraction of label's total volume

    Returns
    -------
    result : np.ndarray
        Corrected masks
    reassign_count : int
        Total number of voxels reassigned
    """
    import cupy as cp

    # Hoisted out of the per-(slice, label) loop below: re-importing on every
    # connected-component pass was pure overhead.
    from skimage.measure import label as label_2d

    Z, Y, X = masks.shape
    masks_gpu = cp.asarray(masks)
    result_gpu = masks_gpu.copy()

    # Pre-compute label volumes on GPU (vectorized)
    max_label = int(masks_gpu.max())
    if max_label == 0:
        return masks, 0

    label_volumes_gpu = cp.bincount(masks_gpu.ravel().astype(cp.int32), minlength=max_label + 1)
    label_volumes = cp.asnumpy(label_volumes_gpu)

    # OPTIMIZATION: Pre-filter to only process labels with neighbors
    labels_with_neighbors = _find_labels_with_neighbors_gpu(masks_gpu)

    if not labels_with_neighbors:
        return masks, 0

    reassign_count = 0

    # Process each Z-slice
    for z in range(Z):
        slice_gpu = result_gpu[z]

        # N03: host mirror of `result_gpu[z]`. Reading `masks[z]` here was wrong:
        # reassignment writes into `result_gpu[z]` inside the *label* loop, and the
        # CPU implementation re-reads those writes when it computes the connected
        # components of the next label in the same slice (`slice_2d` is a live view
        # of `result`). Reading the untouched input instead made the GPU path build
        # its CCs from stale data and emit different masks. Mirroring one slice is
        # enough: writes only ever land in the slice currently being processed, so
        # `masks[z]` is still the live content at the top of iteration z. This
        # preserves the point of S5 -- no per-slice device->host round-trip --
        # without holding a second copy of the whole volume in host memory.
        slice_np = masks[z].copy()

        # Get labels in this slice (host-side np.unique == device cp.unique).
        labels_in_slice = np.unique(slice_np)
        labels_in_slice = labels_in_slice[labels_in_slice > 0]

        # Only process labels that have neighbors
        labels_to_process = [lbl for lbl in labels_in_slice if lbl in labels_with_neighbors]

        for orig_label in labels_to_process:
            # 2D connected components (CPU - no good GPU alternative)
            label_mask = slice_np == orig_label
            cc_labeled, num_cc = label_2d(label_mask, return_num=True)

            if num_cc == 0:
                continue

            # Move CC labels to GPU
            cc_labeled_gpu = cp.asarray(cc_labeled)

            # Find main CC using Z-connectivity
            main_cc = _find_main_cc_gpu(cc_labeled_gpu, num_cc, orig_label, result_gpu, z, Z)

            # Batched fragment sizes: one bincount + one device->host transfer
            # for ALL connected components, instead of a cp.sum().get() sync
            # per CC. Sizes are identical to the per-CC sums, so keep/remove
            # decisions are unchanged.
            cc_sizes = cp.asnumpy(cp.bincount(cc_labeled_gpu.ravel().astype(cp.int64), minlength=num_cc + 1))

            # Process non-main CCs
            label_vol = int(label_volumes[orig_label])
            max_fragment_size = fragment_max_pct * label_vol

            for cc_id in range(1, num_cc + 1):
                if cc_id == main_cc:
                    continue

                fragment_size = int(cc_sizes[cc_id])

                # Volume gate
                if fragment_size >= max_fragment_size:
                    continue

                cc_mask_gpu = cc_labeled_gpu == cc_id

                # Priority 1: Z-connected neighbor
                best_neighbor = _find_z_connected_neighbor_gpu(cc_mask_gpu, result_gpu, z, Z, orig_label)

                # Priority 2: Perimeter contact fallback
                if best_neighbor is None:
                    best_neighbor = _find_best_perimeter_neighbor_gpu(slice_gpu, cc_mask_gpu, orig_label)

                if best_neighbor is not None and best_neighbor != orig_label:
                    result_gpu[z][cc_mask_gpu] = best_neighbor
                    # Mirror the write immediately: the next label in this same
                    # slice reads `slice_np` to build its connected components.
                    # `cc_labeled` is already on the host, so no transfer.
                    slice_np[cc_labeled == cc_id] = best_neighbor
                    reassign_count += fragment_size

    result = cp.asnumpy(result_gpu)

    # Clean up GPU memory
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass

    logger.info(f"GPU fragment fixing: reassigned {reassign_count} voxels")
    return result, reassign_count


def _fix_plane_disconnected_cpu_impl(
    masks: np.ndarray,
    fragment_max_pct: float,
) -> tuple[np.ndarray, int]:
    """
    CPU implementation of per-plane disconnected fragment correction.

    Optimization: Pre-filters to only process labels that have touching neighbors,
    skipping isolated nuclei entirely.

    Parameters
    ----------
    masks : np.ndarray
        3D label mask (Z, Y, X)
    fragment_max_pct : float
        Maximum fragment size as fraction of label's total volume

    Returns
    -------
    result : np.ndarray
        Corrected masks
    reassign_count : int
        Total number of voxels reassigned
    """
    from scipy.ndimage import generate_binary_structure
    from skimage.measure import label as label_2d

    Z, Y, X = masks.shape
    result = masks.copy()

    # Pre-compute label volumes
    unique_labels = np.unique(masks)
    unique_labels = unique_labels[unique_labels > 0]

    if len(unique_labels) == 0:
        return result, 0

    label_volumes = {}
    for lbl in unique_labels:
        label_volumes[lbl] = int(np.sum(masks == lbl))

    # OPTIMIZATION: Pre-filter to only process labels with neighbors
    labels_with_neighbors = _find_labels_with_neighbors_cpu(masks)

    if not labels_with_neighbors:
        return result, 0

    reassign_count = 0
    struct_2d = generate_binary_structure(2, 1)  # 4-connectivity for perimeter

    for z in range(Z):
        slice_2d = result[z]

        # Get labels in this slice
        labels_in_slice = np.unique(slice_2d)
        labels_in_slice = labels_in_slice[labels_in_slice > 0]

        # Only process labels with neighbors
        labels_to_process = [lbl for lbl in labels_in_slice if lbl in labels_with_neighbors]

        for orig_label in labels_to_process:
            # Find 2D connected components
            label_mask = slice_2d == orig_label
            cc_labeled, num_cc = label_2d(label_mask, return_num=True)

            if num_cc == 0:
                continue

            # Find main CC (Z-connected)
            main_cc = _find_main_cc_for_label(cc_labeled, num_cc, orig_label, result, z, Z)

            # Process non-main CCs
            for cc_id in range(1, num_cc + 1):
                if cc_id == main_cc:
                    continue

                cc_mask = cc_labeled == cc_id
                fragment_size = int(np.sum(cc_mask))

                # Volume gate
                label_vol = label_volumes.get(orig_label, 1)
                if fragment_size >= fragment_max_pct * label_vol:
                    continue

                # Priority 1: Z-connected neighbor
                best_neighbor = _find_z_connected_neighbor(cc_mask, result, z, Z, orig_label)

                # Priority 2: Perimeter contact fallback
                if best_neighbor is None:
                    best_neighbor = _find_best_perimeter_neighbor(slice_2d, cc_mask, orig_label, struct_2d)

                if best_neighbor is not None and best_neighbor != orig_label:
                    result[z][cc_mask] = best_neighbor
                    reassign_count += fragment_size

    logger.info(f"CPU fragment fixing: reassigned {reassign_count} voxels")
    return result, reassign_count


def _find_labels_with_neighbors_gpu(masks_gpu) -> set[int]:
    """
    Find labels that touch at least one other label (6-connectivity in 3D).

    GPU implementation of the pre-filtering optimization.

    Parameters
    ----------
    masks_gpu : cupy.ndarray
        3D label mask on GPU

    Returns
    -------
    labels_with_neighbors : set[int]
        Set of label IDs that have at least one touching neighbor
    """
    import cupy as cp

    labels_with_neighbors: set[int] = set()

    # Check 6-connectivity by shifting in each direction
    shifts = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]

    for dz, dy, dx in shifts:
        # N04: exactly one of (dz, dy, dx) is non-zero for 6-connectivity, so the
        # other two rolls were full-volume no-op copies (18 volume copies per call
        # instead of 6). ``cp.roll(a, 0, axis=k)`` returns an identical copy, so
        # rolling only the live axis yields a bit-identical ``shifted``.
        axis, shift = next((i, s) for i, s in enumerate((dz, dy, dx)) if s != 0)
        shifted = cp.roll(masks_gpu, shift, axis=axis)

        # Zero the wrap-around edge slab introduced by roll so opposite faces of
        # the volume don't register as spurious neighbors.
        if dz == 1:
            shifted[0, :, :] = 0
        elif dz == -1:
            shifted[-1, :, :] = 0
        if dy == 1:
            shifted[:, 0, :] = 0
        elif dy == -1:
            shifted[:, -1, :] = 0
        if dx == 1:
            shifted[:, :, 0] = 0
        elif dx == -1:
            shifted[:, :, -1] = 0

        # Find boundary voxels where neighbors differ
        boundary = (masks_gpu > 0) & (shifted > 0) & (masks_gpu != shifted)

        if cp.any(boundary):
            boundary_labels = cp.unique(masks_gpu[boundary])
            labels_with_neighbors.update(int(x) for x in cp.asnumpy(boundary_labels))

            neighbor_labels = cp.unique(shifted[boundary])
            labels_with_neighbors.update(int(x) for x in cp.asnumpy(neighbor_labels))

    return labels_with_neighbors


def _find_labels_with_neighbors_cpu(masks: np.ndarray) -> set[int]:
    """
    Find labels that touch at least one other label (6-connectivity in 3D).

    CPU implementation of the pre-filtering optimization.

    Parameters
    ----------
    masks : np.ndarray
        3D label mask (Z, Y, X)

    Returns
    -------
    labels_with_neighbors : set[int]
        Set of label IDs that have at least one touching neighbor
    """
    labels_with_neighbors: set[int] = set()

    # Check 6-connectivity by shifting in each direction
    shifts = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]

    for dz, dy, dx in shifts:
        shifted = np.roll(np.roll(np.roll(masks, dz, axis=0), dy, axis=1), dx, axis=2)

        # Zero the wrap-around edge slab introduced by roll so opposite faces of
        # the volume don't register as spurious neighbors.
        if dz == 1:
            shifted[0, :, :] = 0
        elif dz == -1:
            shifted[-1, :, :] = 0
        if dy == 1:
            shifted[:, 0, :] = 0
        elif dy == -1:
            shifted[:, -1, :] = 0
        if dx == 1:
            shifted[:, :, 0] = 0
        elif dx == -1:
            shifted[:, :, -1] = 0

        # Find boundary voxels where neighbors differ
        boundary = (masks > 0) & (shifted > 0) & (masks != shifted)

        if np.any(boundary):
            boundary_labels = np.unique(masks[boundary])
            labels_with_neighbors.update(boundary_labels.tolist())

            neighbor_labels = np.unique(shifted[boundary])
            labels_with_neighbors.update(neighbor_labels.tolist())

    return labels_with_neighbors


def _find_main_cc_for_label(
    cc_labeled: np.ndarray,
    num_cc: int,
    orig_label: int,
    masks_3d: np.ndarray,
    z: int,
    Z: int,
) -> int | None:
    """
    Find the main connected component for a label in a Z-slice.

    Uses Z-connectivity as primary criterion (CC that connects to the same label
    in adjacent Z-slices). Returns None if NO CCs are Z-connected, indicating
    all CCs in this slice are potential fragments.

    Parameters
    ----------
    cc_labeled : np.ndarray
        2D array with CC labels for this label's mask in slice z
    num_cc : int
        Number of connected components
    orig_label : int
        The original label ID we're analyzing
    masks_3d : np.ndarray
        Full 3D mask array
    z : int
        Current Z-slice index
    Z : int
        Total number of Z-slices

    Returns
    -------
    main_cc : int or None
        The CC ID (1-indexed) that is the main component, or None if no CC
        is Z-connected (all are fragments)
    """
    cc_sizes = []
    cc_z_connected = []

    for cc_id in range(1, num_cc + 1):
        cc_mask = cc_labeled == cc_id
        cc_sizes.append((cc_id, int(np.sum(cc_mask))))

        # Check Z-connectivity: does this CC overlap with orig_label in z-1 or z+1?
        connected = False
        if z > 0:
            above = masks_3d[z - 1]
            if np.any((above == orig_label) & cc_mask):
                connected = True
        if z < Z - 1 and not connected:
            below = masks_3d[z + 1]
            if np.any((below == orig_label) & cc_mask):
                connected = True

        cc_z_connected.append((cc_id, connected))

    # Prefer Z-connected CCs
    z_connected_ccs = [cid for cid, conn in cc_z_connected if conn]

    if len(z_connected_ccs) == 1:
        return z_connected_ccs[0]
    elif len(z_connected_ccs) > 1:
        # Multiple connected: return largest among them
        sizes_dict = dict(cc_sizes)
        return max(z_connected_ccs, key=lambda cid: sizes_dict[cid])
    else:
        # None connected: ALL are potential fragments
        return None


def _find_main_cc_gpu(
    cc_labeled_gpu,
    num_cc: int,
    orig_label: int,
    masks_3d_gpu,
    z: int,
    Z: int,
) -> int | None:
    """
    Find main CC using Z-connectivity (GPU version).

    Parameters
    ----------
    cc_labeled_gpu : cupy.ndarray
        2D array with CC labels
    num_cc : int
        Number of connected components
    orig_label : int
        Original label ID
    masks_3d_gpu : cupy.ndarray
        Full 3D mask on GPU
    z : int
        Current Z-slice
    Z : int
        Total Z-slices

    Returns
    -------
    main_cc : int or None
        Main CC ID or None if all are fragments
    """
    import cupy as cp

    cc_flat = cc_labeled_gpu.ravel().astype(cp.int64)

    # Batched fragment sizes: one bincount + one device->host transfer for
    # ALL connected components, instead of a cp.sum().get() sync per CC.
    cc_sizes_np = cp.asnumpy(cp.bincount(cc_flat, minlength=num_cc + 1))

    # Batched Z-connectivity: a CC is connected iff any of its pixels overlap
    # orig_label in the slice above OR below. The logical OR of the two
    # adjacency masks matches the original short-circuited per-CC cp.any()
    # checks exactly, but needs only a single device->host transfer.
    adjacent = cp.zeros(cc_labeled_gpu.shape, dtype=cp.bool_)
    if z > 0:
        adjacent |= masks_3d_gpu[z - 1] == orig_label
    if z < Z - 1:
        adjacent |= masks_3d_gpu[z + 1] == orig_label

    adj_cc_ids = cc_flat[adjacent.ravel()]
    if adj_cc_ids.size > 0:
        connected_counts = cp.asnumpy(cp.bincount(adj_cc_ids, minlength=num_cc + 1))
    else:
        connected_counts = np.zeros(num_cc + 1, dtype=np.int64)

    # Prefer Z-connected CCs (ascending cc_id order, as before)
    z_connected_ccs = [cc_id for cc_id in range(1, num_cc + 1) if connected_counts[cc_id] > 0]

    if len(z_connected_ccs) == 1:
        return z_connected_ccs[0]
    elif len(z_connected_ccs) > 1:
        return max(z_connected_ccs, key=lambda cid: int(cc_sizes_np[cid]))
    else:
        return None


def _find_z_connected_neighbor(
    cc_mask: np.ndarray,
    masks_3d: np.ndarray,
    z: int,
    Z: int,
    orig_label: int,
) -> int | None:
    """
    Find a neighbor label that the fragment is Z-connected to.

    Checks if the fragment overlaps with any label (other than orig_label)
    in adjacent Z-slices. Returns the label with most overlap. This helps
    correct Cellpose flow artifacts where voxels bleed across nucleus boundaries.

    Parameters
    ----------
    cc_mask : np.ndarray
        Binary mask of the fragment (connected component) in the current slice
    masks_3d : np.ndarray
        Full 3D mask array
    z : int
        Current Z-slice index
    Z : int
        Total number of Z-slices
    orig_label : int
        The original label of the fragment (to exclude from candidates)

    Returns
    -------
    best_neighbor : int or None
        The label ID with most Z-overlap, or None if no valid Z-connected neighbor
    """
    candidates: dict[int, int] = {}

    # Check slice above
    if z > 0:
        above = masks_3d[z - 1]
        labels_above = above[cc_mask]
        for lbl in np.unique(labels_above):
            if lbl > 0 and lbl != orig_label:
                candidates[lbl] = candidates.get(lbl, 0) + int(np.sum(labels_above == lbl))

    # Check slice below
    if z < Z - 1:
        below = masks_3d[z + 1]
        labels_below = below[cc_mask]
        for lbl in np.unique(labels_below):
            if lbl > 0 and lbl != orig_label:
                candidates[lbl] = candidates.get(lbl, 0) + int(np.sum(labels_below == lbl))

    if not candidates:
        return None

    # Return label with most Z-overlap. Break ties deterministically by the
    # smaller label id so the result does not depend on dict insertion order.
    # (A volume-based tie-break would require an O(volume) rescan per candidate.)
    return max(candidates, key=lambda lbl: (candidates[lbl], -lbl))


def _find_z_connected_neighbor_gpu(
    cc_mask_gpu,
    masks_3d_gpu,
    z: int,
    Z: int,
    orig_label: int,
) -> int | None:
    """
    Find a neighbor label that the fragment is Z-connected to (GPU version).

    Parameters
    ----------
    cc_mask_gpu : cupy.ndarray
        Binary mask of the fragment on GPU
    masks_3d_gpu : cupy.ndarray
        Full 3D mask on GPU
    z : int
        Current Z-slice index
    Z : int
        Total number of Z-slices
    orig_label : int
        Original label to exclude

    Returns
    -------
    best_neighbor : int or None
        Label with most Z-overlap, or None if no Z-connected neighbor
    """
    import cupy as cp

    candidates: dict[int, int] = {}

    def _add_overlaps(adjacent_slice) -> None:
        # Batched overlap counts: one bincount + one device->host transfer for
        # ALL overlapping labels in this adjacent slice, instead of a
        # .get() sync per unique label. Counts are identical to the per-label
        # cp.sum() values, so the chosen neighbor is unchanged.
        overlap_vals = adjacent_slice[cc_mask_gpu].astype(cp.int64)
        if overlap_vals.size == 0:
            return
        counts = cp.asnumpy(cp.bincount(overlap_vals))
        for lbl in np.nonzero(counts)[0]:
            lbl = int(lbl)
            if lbl > 0 and lbl != orig_label:
                candidates[lbl] = candidates.get(lbl, 0) + int(counts[lbl])

    # Check slice above
    if z > 0:
        _add_overlaps(masks_3d_gpu[z - 1])

    # Check slice below
    if z < Z - 1:
        _add_overlaps(masks_3d_gpu[z + 1])

    if not candidates:
        return None

    # Break ties deterministically by the smaller label id, independent of dict
    # insertion order. (A volume tie-break would need an O(volume) rescan +
    # device sync per candidate.)
    return max(candidates, key=lambda lbl: (candidates[lbl], -lbl))


def _find_best_perimeter_neighbor(
    slice_2d: np.ndarray,
    cc_mask: np.ndarray,
    orig_label: int,
    struct_2d: np.ndarray,
) -> int | None:
    """
    Find the neighbor label with the largest shared perimeter edge.

    This is the fallback when no Z-connected neighbor is found.

    Parameters
    ----------
    slice_2d : np.ndarray
        2D slice of the mask
    cc_mask : np.ndarray
        Binary mask of the fragment (connected component)
    orig_label : int
        The original label of the fragment (to exclude from neighbors)
    struct_2d : np.ndarray
        Structuring element for dilation (4-connectivity)

    Returns
    -------
    best_neighbor : int or None
        The label ID with largest perimeter contact, or None if no valid neighbors
    """
    from scipy.ndimage import binary_dilation

    # Dilate fragment to find perimeter neighbors
    dilated = binary_dilation(cc_mask, structure=struct_2d)
    perimeter = dilated & ~cc_mask

    # Get neighbor labels on the perimeter
    neighbor_labels = slice_2d[perimeter]

    # Filter: exclude background (0) and the original label
    valid_neighbors = neighbor_labels[(neighbor_labels > 0) & (neighbor_labels != orig_label)]

    if len(valid_neighbors) == 0:
        return None

    # Return the most common neighbor (largest perimeter contact)
    unique_neighbors, counts = np.unique(valid_neighbors, return_counts=True)
    return int(unique_neighbors[np.argmax(counts)])


def _find_best_perimeter_neighbor_gpu(
    slice_gpu,
    cc_mask_gpu,
    orig_label: int,
) -> int | None:
    """
    Find neighbor with largest perimeter contact (GPU version).

    Parameters
    ----------
    slice_gpu : cupy.ndarray
        2D slice of mask on GPU
    cc_mask_gpu : cupy.ndarray
        Binary mask of fragment on GPU
    orig_label : int
        Original label to exclude

    Returns
    -------
    best_neighbor : int or None
        Label with largest perimeter contact
    """
    import cupy as cp
    import cupyx.scipy.ndimage as cp_ndimage

    # Dilate to find perimeter (4-connectivity)
    dilated = cp_ndimage.binary_dilation(cc_mask_gpu, iterations=1)
    perimeter = dilated & ~cc_mask_gpu

    # Get neighbor labels on perimeter
    neighbor_labels = slice_gpu[perimeter]

    # Filter: exclude background and original label
    valid_mask = (neighbor_labels > 0) & (neighbor_labels != orig_label)
    valid_neighbors = neighbor_labels[valid_mask]

    if valid_neighbors.size == 0:
        return None

    # Find most common neighbor
    unique_neighbors, counts = cp.unique(valid_neighbors, return_counts=True)
    best_idx = cp.argmax(counts).get()
    return int(unique_neighbors[best_idx].get())
