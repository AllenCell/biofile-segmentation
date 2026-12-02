"""
GPU-accelerated Object Intensity Measurements.

This module provides CuPy-based GPU acceleration for intensity measurements.
All functions gracefully fall back to CPU implementations when GPU is unavailable.
"""

import numpy as np

from .backend import (
    GPU_AVAILABLE,
    ensure_numpy,
    get_buffer,
    release_buffer,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage

# Import constants from original module
from cp_measure.core.measureobjectintensity import (
    C_LOCATION,
    INTEGRATED_INTENSITY,
    INTEGRATED_INTENSITY_EDGE,
    INTENSITY,
    LOC_CMI_X,
    LOC_CMI_Y,
    LOC_CMI_Z,
    LOC_MAX_X,
    LOC_MAX_Y,
    LOC_MAX_Z,
    LOWER_QUARTILE_INTENSITY,
    MAD_INTENSITY,
    MASS_DISPLACEMENT,
    MAX_INTENSITY,
    MAX_INTENSITY_EDGE,
    MEAN_INTENSITY,
    MEAN_INTENSITY_EDGE,
    MEDIAN_INTENSITY,
    MIN_INTENSITY,
    MIN_INTENSITY_EDGE,
    STD_INTENSITY,
    STD_INTENSITY_EDGE,
    UPPER_QUARTILE_INTENSITY,
)


def _find_boundaries_gpu(labels: "cp.ndarray") -> "cp.ndarray":
    """
    Find inner boundaries of labeled regions on GPU.

    Uses morphological erosion to detect edges.
    """
    if labels.ndim == 2:
        kernel = cp.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=cp.uint8)
    else:
        kernel = cp.ones((3, 3, 3), dtype=cp.uint8)
        kernel[0, 0, 0] = kernel[0, 0, 2] = kernel[0, 2, 0] = kernel[0, 2, 2] = 0
        kernel[2, 0, 0] = kernel[2, 0, 2] = kernel[2, 2, 0] = kernel[2, 2, 2] = 0

    # Erode and find difference
    eroded = cp_ndimage.minimum_filter(labels, footprint=kernel)
    boundaries = (labels != eroded) & (labels > 0)
    return boundaries


# Foreground voxels per chunk of the MAD's segmented re-sort (whole labels per chunk), so
# its scratch (|x - median|, sort keys, order) stays bounded on large volumes.
_MAD_CHUNK_VOXELS = 64_000_000


def _segment_order_statistics(sorted_pixels, sorted_indices, label_counts, starts, plane, x_size, out, xp) -> None:
    """Quartiles, MAD and max position of every label at once, from label-sorted voxels.

    ``sorted_pixels``/``sorted_indices`` are the foreground voxels sorted by (label,
    value); label ``k`` occupies ``[starts[k], starts[k] + label_counts[k])``. ``out`` is
    ``(lower_q, median, upper_q, mad, max_x, max_y, max_z)``, float32 arrays indexed by
    label, filled in place for every label with at least one voxel.

    This replaces a Python loop over labels (~25 kernel launches and 3 device syncs per
    object) with the same arithmetic on all labels: the quartile weights are the same
    float64 values, applied in float32 as the loop's scalar arithmetic was; the MAD is the
    same order statistic (the ``n // 2``-th smallest ``|x - median|``); the max position is
    the same last voxel of each segment.
    """
    lower_q, median, upper_q, mad, max_x, max_y, max_z = out
    labs = xp.nonzero(label_counts)[0]
    if labs.size == 0:
        return
    n = label_counts[labs].astype(xp.int64)
    s = starts[labs].astype(xp.int64)

    for frac, dest in ((0.25, lower_q), (0.50, median), (0.75, upper_q)):
        idx = frac * (n - 1)
        lo = idx.astype(xp.int64)
        hi = xp.minimum(lo + 1, n - 1)
        weight = idx - lo
        low_part = sorted_pixels[s + lo] * (1 - weight).astype(xp.float32)
        high_part = sorted_pixels[s + hi] * weight.astype(xp.float32)
        dest[labs] = low_part + high_part

    # MAD: re-sort |x - median| within each label, a chunk of whole labels at a time.
    k = n // 2
    seg_end = s + n
    n_labels = int(labs.size)
    a = 0
    while a < n_labels:
        v0 = int(s[a])
        b = int(xp.searchsorted(seg_end, v0 + _MAD_CHUNK_VOXELS, side="right"))
        b = min(max(b, a + 1), n_labels)
        v1 = int(seg_end[b - 1])
        # Segment index of every voxel in [v0, v1): segments are contiguous and non-empty.
        marks = xp.zeros(v1 - v0, dtype=xp.int64)
        marks[s[a + 1 : b] - v0] = 1
        seg = xp.cumsum(marks)
        del marks
        absdev = xp.abs(sorted_pixels[v0:v1] - median[labs[a:b]][seg])
        order = xp.lexsort(xp.stack([absdev, seg.astype(xp.float64)]))
        mad[labs[a:b]] = absdev[order][s[a:b] - v0 + k[a:b]]
        del seg, absdev, order
        a = b

    last_voxel = sorted_indices[s + n - 1].astype(xp.int64)
    max_z[labs] = (last_voxel // plane).astype(xp.float32)
    max_y[labs] = ((last_voxel % plane) // x_size).astype(xp.float32)
    max_x[labs] = (last_voxel % x_size).astype(xp.float32)


def get_intensity_gpu(masks: np.ndarray, pixels: np.ndarray, use_gpu: bool | None = None) -> dict:
    """
    GPU-accelerated intensity measurements using vectorized bincount operations.

    This optimized implementation processes ALL labels in parallel using cp.bincount,
    eliminating per-label loops and reducing GPU→CPU sync points from O(n_labels) to O(1).

    Parameters
    ----------
    masks : numpy.ndarray
        Labeled array where 0 is background
    pixels : numpy.ndarray
        Grayscale image (2D or 3D)
    use_gpu : bool, optional
        Force GPU (True) or CPU (False) mode. If None, auto-detect.

    Returns
    -------
    dict
        Dictionary of intensity measurements
    """
    # Determine whether to use GPU
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        # Fall back to CPU implementation
        from cp_measure.core.measureobjectintensity import get_intensity

        return get_intensity(masks, pixels)

    # GPU implementation - VECTORIZED for all labels at once
    masks_gpu = to_gpu(masks)
    pixels_gpu = to_gpu(pixels)

    # Handle 2D vs 3D
    is_2d = pixels_gpu.ndim == 2
    if is_2d:
        pixels_gpu = pixels_gpu.reshape(1, *pixels_gpu.shape)
        masks_gpu = masks_gpu.reshape(1, *masks_gpu.shape)

    # Get max label value for bincount
    max_label = int(masks_gpu.max())
    if max_label == 0:
        return _empty_intensity_result()

    # Flatten arrays for bincount operations.
    # copy=False skips the allocation when dtype already matches (the wrapper
    # pre-converts masks to int32 and images to float32 before calling us);
    # for ~1 G-voxel volumes this is the difference between a 3.5 GB copy and
    # a view, and avoids an OOM at this site on large scenes.
    masks_flat = masks_gpu.ravel().astype(cp.int32, copy=False)
    pixels_flat = pixels_gpu.ravel().astype(cp.float32, copy=False)

    # Safe division helper
    def safe_div(a, b, default=0.0):
        return cp.where(b > 0, a / b, default)

    # Stream stats in ~256 MB chunks to bound transient memory; relies on the
    # CP wrapper's float32/65535 normalization to keep pixels_gpu finite (NaN
    # features are preferred over a ~10 GB full-volume pixels_valid copy).
    n_bins = max_label + 1
    target_chunk_voxels = 64_000_000  # ≈ 256 MB of float32 per chunk
    total_voxels = pixels_flat.size
    chunk_sz = max(1, min(total_voxels, target_chunk_voxels))

    counts = cp.zeros(n_bins, dtype=cp.float32)
    sums = cp.zeros(n_bins, dtype=cp.float64)
    sums2 = cp.zeros(n_bins, dtype=cp.float64)
    mins = cp.full(n_bins, cp.inf, dtype=cp.float32)
    maxs = cp.full(n_bins, -cp.inf, dtype=cp.float32)

    for c_off in range(0, total_voxels, chunk_sz):
        c_end = min(c_off + chunk_sz, total_voxels)
        m_chunk = masks_flat[c_off:c_end]
        p_chunk = pixels_flat[c_off:c_end]
        counts += cp.bincount(m_chunk, minlength=n_bins).astype(cp.float32)
        sums += cp.bincount(m_chunk, weights=p_chunk, minlength=n_bins)
        sums2 += cp.bincount(m_chunk, weights=p_chunk * p_chunk, minlength=n_bins)
        fg_chunk_mask = m_chunk > 0
        if bool(fg_chunk_mask.any()):
            cp.minimum.at(mins, m_chunk[fg_chunk_mask], p_chunk[fg_chunk_mask])
            cp.maximum.at(maxs, m_chunk[fg_chunk_mask], p_chunk[fg_chunk_mask])

    sums = sums.astype(cp.float32)
    sums2 = sums2.astype(cp.float32)

    means = safe_div(sums, counts)
    variance = safe_div(sums2, counts) - means * means
    stds = cp.sqrt(cp.maximum(variance, 0.0))

    mins = cp.where(cp.isinf(mins), 0.0, mins)
    maxs = cp.where(cp.isinf(maxs), 0.0, maxs)

    # =========================================================================
    # EDGE STATISTICS — same chunking pattern, operating on boundaries view.
    # =========================================================================
    boundaries = _find_boundaries_gpu(masks_gpu)
    edge_flat = boundaries.ravel()

    edge_counts = cp.zeros(n_bins, dtype=cp.float32)
    edge_sums = cp.zeros(n_bins, dtype=cp.float64)
    edge_sums2 = cp.zeros(n_bins, dtype=cp.float64)
    edge_mins = cp.full(n_bins, cp.inf, dtype=cp.float32)
    edge_maxs = cp.full(n_bins, -cp.inf, dtype=cp.float32)

    for c_off in range(0, total_voxels, chunk_sz):
        c_end = min(c_off + chunk_sz, total_voxels)
        m_chunk = masks_flat[c_off:c_end]
        p_chunk = pixels_flat[c_off:c_end]
        e_chunk = edge_flat[c_off:c_end]
        em_chunk = cp.where(e_chunk, m_chunk, 0)  # small chunk int32
        edge_counts += cp.bincount(em_chunk, minlength=n_bins).astype(cp.float32)
        edge_sums += cp.bincount(em_chunk, weights=p_chunk, minlength=n_bins)
        edge_sums2 += cp.bincount(em_chunk, weights=p_chunk * p_chunk, minlength=n_bins)
        efg_chunk = em_chunk > 0
        if bool(efg_chunk.any()):
            cp.minimum.at(edge_mins, em_chunk[efg_chunk], p_chunk[efg_chunk])
            cp.maximum.at(edge_maxs, em_chunk[efg_chunk], p_chunk[efg_chunk])

    edge_sums = edge_sums.astype(cp.float32)
    edge_sums2 = edge_sums2.astype(cp.float32)
    edge_means = safe_div(edge_sums, edge_counts)
    edge_variance = safe_div(edge_sums2, edge_counts) - edge_means * edge_means
    edge_stds = cp.sqrt(cp.maximum(edge_variance, 0.0))
    edge_mins = cp.where(cp.isinf(edge_mins), 0.0, edge_mins)
    edge_maxs = cp.where(cp.isinf(edge_maxs), 0.0, edge_maxs)

    # =========================================================================
    # CENTER OF MASS — Z-chunked to avoid full-volume coordinate arrays.
    #
    # Instead of materializing z_flat/y_flat/x_flat for all Z×Y×X voxels
    # (which costs ~15 GB at 974M voxels), we process chunks of Z-slices.
    # Y/X coordinates repeat identically every plane so a small template
    # (~4.5 MB) is tiled per chunk. Z is constant per plane (scalar multiply).
    # Each chunk runs fully vectorized bincount on ~72M elements.
    # Peak memory: ~300 MB vs 15 GB.
    # =========================================================================
    Z, Y, X = masks_gpu.shape
    plane = Y * X
    # Compute chunk_z dynamically so peak GPU memory stays bounded.
    # Each chunk allocates 3 float32 arrays of size n*plane (z_vals, y_chunk, x_chunk).
    com_chunk_voxels = 16_000_000
    chunk_z = max(1, min(Z, com_chunk_voxels // max(1, plane)))

    # Y/X coordinate templates — reused for every chunk (~4.5 MB each)
    y_template = (cp.arange(plane, dtype=cp.int32) // X).astype(cp.float32)
    x_template = (cp.arange(plane, dtype=cp.int32) % X).astype(cp.float32)

    # Accumulators
    sum_z_w = cp.zeros(n_bins, dtype=cp.float32)
    sum_y_w = cp.zeros(n_bins, dtype=cp.float32)
    sum_x_w = cp.zeros(n_bins, dtype=cp.float32)
    sum_z_uw = cp.zeros(n_bins, dtype=cp.float32)
    sum_y_uw = cp.zeros(n_bins, dtype=cp.float32)
    sum_x_uw = cp.zeros(n_bins, dtype=cp.float32)

    for z0 in range(0, Z, chunk_z):
        z1 = min(z0 + chunk_z, Z)
        n = z1 - z0
        off = z0 * plane
        length = n * plane

        m = masks_flat[off : off + length]
        # Derive fg mask per chunk instead of materializing a full-volume
        # fg_mask — saves ~2.5 GB on big scenes. Kept as bool: multiplying by
        # float32 promotes to float32 (0.0/1.0) without an explicit .astype()
        # copy, avoiding a redundant chunk-sized float32 allocation.
        fg_chunk = m > 0
        w = pixels_flat[off : off + length] * fg_chunk

        z_vals = cp.repeat(cp.arange(z0, z1, dtype=cp.float32), plane)
        y_chunk = cp.tile(y_template, n)
        x_chunk = cp.tile(x_template, n)

        sum_z_w += cp.bincount(m, weights=w * z_vals, minlength=n_bins)
        sum_y_w += cp.bincount(m, weights=w * y_chunk, minlength=n_bins)
        sum_x_w += cp.bincount(m, weights=w * x_chunk, minlength=n_bins)
        sum_z_uw += cp.bincount(m, weights=fg_chunk * z_vals, minlength=n_bins)
        sum_y_uw += cp.bincount(m, weights=fg_chunk * y_chunk, minlength=n_bins)
        sum_x_uw += cp.bincount(m, weights=fg_chunk * x_chunk, minlength=n_bins)

        del z_vals, y_chunk, x_chunk, w, fg_chunk

    del y_template, x_template

    # Center of mass (intensity-weighted)
    cmi_z = safe_div(sum_z_w, sums)
    cmi_y = safe_div(sum_y_w, sums)
    cmi_x = safe_div(sum_x_w, sums)
    del sum_z_w, sum_y_w, sum_x_w

    # Geometric center (unweighted)
    cm_z = safe_div(sum_z_uw, counts)
    cm_y = safe_div(sum_y_uw, counts)
    cm_x = safe_div(sum_x_uw, counts)
    del sum_z_uw, sum_y_uw, sum_x_uw

    # Mass displacement = distance between intensity center and geometric center
    mass_disp = cp.sqrt((cm_x - cmi_x) ** 2 + (cm_y - cmi_y) ** 2 + (cm_z - cmi_z) ** 2)

    # =========================================================================
    # QUARTILES, MAD, AND MAX POSITION - vectorized via sort-by-label
    # Sort all foreground pixels by label, compute label boundaries,
    # then extract quartiles/positions from sorted array using offsets.
    # Eliminates per-label Python loops and per-label GPU sorts.
    # =========================================================================

    # Use buffer pool for temporary arrays (reduces allocation overhead)
    buffer_shape = (max_label + 1,)
    lower_q = get_buffer(buffer_shape, cp.float32)
    median_arr = get_buffer(buffer_shape, cp.float32)
    upper_q = get_buffer(buffer_shape, cp.float32)
    mad_arr = get_buffer(buffer_shape, cp.float32)
    max_pos_x = get_buffer(buffer_shape, cp.float32)
    max_pos_y = get_buffer(buffer_shape, cp.float32)
    max_pos_z = get_buffer(buffer_shape, cp.float32)

    # Initialize buffers to zero
    lower_q.fill(0)
    median_arr.fill(0)
    upper_q.fill(0)
    mad_arr.fill(0)
    max_pos_x.fill(0)
    max_pos_y.fill(0)
    max_pos_z.fill(0)

    # Get foreground pixel indices. `masks_flat > 0` allocates a full-volume
    # bool (~N bytes) which we free as soon as cp.where has extracted the
    # sparse index list.
    fg_mask_tmp = masks_flat > 0
    fg_indices = cp.where(fg_mask_tmp)[0]
    del fg_mask_tmp
    if len(fg_indices) > 0:
        fg_labels_arr = masks_flat[fg_indices]
        fg_pixels_arr = pixels_flat[fg_indices]

        # Sort by (label, pixel_value) using lexsort: sorts by last key first
        sort_order = cp.lexsort(cp.stack([fg_pixels_arr, fg_labels_arr]))
        sorted_labels = fg_labels_arr[sort_order]
        sorted_pixels = fg_pixels_arr[sort_order]
        sorted_indices = fg_indices[sort_order]

        # Compute label boundaries: where the label changes in sorted array
        # counts[label] = number of pixels in that label
        label_counts = cp.bincount(sorted_labels.astype(cp.int32, copy=False), minlength=max_label + 1)
        # Cumulative sum gives end offsets; start offsets are cumsum - count
        cumsum = cp.cumsum(label_counts)
        starts = cumsum - label_counts  # start index for each label in sorted array

        _segment_order_statistics(
            sorted_pixels,
            sorted_indices,
            label_counts,
            starts,
            plane,
            X,
            (lower_q, median_arr, upper_q, mad_arr, max_pos_x, max_pos_y, max_pos_z),
            cp,
        )

    # =========================================================================
    # EXTRACT RESULTS for labels 1..max_label (index 0 is background)
    # Single GPU→CPU transfer at the end
    # =========================================================================

    # Use labels 1:max_label+1 to exclude background
    label_range = cp.arange(1, max_label + 1)

    result = {
        f"{INTENSITY}_{INTEGRATED_INTENSITY}": sums[label_range].copy(),
        f"{INTENSITY}_{MEAN_INTENSITY}": means[label_range].copy(),
        f"{INTENSITY}_{STD_INTENSITY}": stds[label_range].copy(),
        f"{INTENSITY}_{MIN_INTENSITY}": mins[label_range].copy(),
        f"{INTENSITY}_{MAX_INTENSITY}": maxs[label_range].copy(),
        f"{INTENSITY}_{INTEGRATED_INTENSITY_EDGE}": edge_sums[label_range].copy(),
        f"{INTENSITY}_{MEAN_INTENSITY_EDGE}": edge_means[label_range].copy(),
        f"{INTENSITY}_{STD_INTENSITY_EDGE}": edge_stds[label_range].copy(),
        f"{INTENSITY}_{MIN_INTENSITY_EDGE}": edge_mins[label_range].copy(),
        f"{INTENSITY}_{MAX_INTENSITY_EDGE}": edge_maxs[label_range].copy(),
        f"{INTENSITY}_{MASS_DISPLACEMENT}": mass_disp[label_range].copy(),
        f"{INTENSITY}_{LOWER_QUARTILE_INTENSITY}": lower_q[label_range].copy(),
        f"{INTENSITY}_{MEDIAN_INTENSITY}": median_arr[label_range].copy(),
        f"{INTENSITY}_{MAD_INTENSITY}": mad_arr[label_range].copy(),
        f"{INTENSITY}_{UPPER_QUARTILE_INTENSITY}": upper_q[label_range].copy(),
        f"{C_LOCATION}_{LOC_CMI_X}": cmi_x[label_range].copy(),
        f"{C_LOCATION}_{LOC_CMI_Y}": cmi_y[label_range].copy(),
        f"{C_LOCATION}_{LOC_CMI_Z}": cmi_z[label_range].copy(),
        f"{C_LOCATION}_{LOC_MAX_X}": max_pos_x[label_range].copy(),
        f"{C_LOCATION}_{LOC_MAX_Y}": max_pos_y[label_range].copy(),
        f"{C_LOCATION}_{LOC_MAX_Z}": max_pos_z[label_range].copy(),
    }

    # Release buffers back to pool for reuse
    release_buffer(lower_q)
    release_buffer(median_arr)
    release_buffer(upper_q)
    release_buffer(mad_arr)
    release_buffer(max_pos_x)
    release_buffer(max_pos_y)
    release_buffer(max_pos_z)

    # Single batch transfer to CPU
    return ensure_numpy(result)


def _empty_intensity_result() -> dict:
    """Return empty result dictionary for zero objects."""
    return {
        f"{INTENSITY}_{INTEGRATED_INTENSITY}": np.array([]),
        f"{INTENSITY}_{MEAN_INTENSITY}": np.array([]),
        f"{INTENSITY}_{STD_INTENSITY}": np.array([]),
        f"{INTENSITY}_{MIN_INTENSITY}": np.array([]),
        f"{INTENSITY}_{MAX_INTENSITY}": np.array([]),
        f"{INTENSITY}_{INTEGRATED_INTENSITY_EDGE}": np.array([]),
        f"{INTENSITY}_{MEAN_INTENSITY_EDGE}": np.array([]),
        f"{INTENSITY}_{STD_INTENSITY_EDGE}": np.array([]),
        f"{INTENSITY}_{MIN_INTENSITY_EDGE}": np.array([]),
        f"{INTENSITY}_{MAX_INTENSITY_EDGE}": np.array([]),
        f"{INTENSITY}_{MASS_DISPLACEMENT}": np.array([]),
        f"{INTENSITY}_{LOWER_QUARTILE_INTENSITY}": np.array([]),
        f"{INTENSITY}_{MEDIAN_INTENSITY}": np.array([]),
        f"{INTENSITY}_{MAD_INTENSITY}": np.array([]),
        f"{INTENSITY}_{UPPER_QUARTILE_INTENSITY}": np.array([]),
        f"{C_LOCATION}_{LOC_CMI_X}": np.array([]),
        f"{C_LOCATION}_{LOC_CMI_Y}": np.array([]),
        f"{C_LOCATION}_{LOC_CMI_Z}": np.array([]),
        f"{C_LOCATION}_{LOC_MAX_X}": np.array([]),
        f"{C_LOCATION}_{LOC_MAX_Y}": np.array([]),
        f"{C_LOCATION}_{LOC_MAX_Z}": np.array([]),
    }
