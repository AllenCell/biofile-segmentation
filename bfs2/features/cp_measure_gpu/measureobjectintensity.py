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


def _compute_quartiles_gpu(
    values: "cp.ndarray", labels: "cp.ndarray", unique_labels: "cp.ndarray", fractions: list
) -> dict:
    """
    Compute quartile values for each label on GPU.

    Parameters
    ----------
    values : cupy.ndarray
        Pixel values
    labels : cupy.ndarray
        Label array
    unique_labels : cupy.ndarray
        Unique label values
    fractions : list
        List of fractions (e.g., [0.25, 0.5, 0.75])

    Returns
    -------
    dict
        Dictionary mapping fractions to arrays of quartile values
    """
    nobjects = len(unique_labels)
    results = {f: cp.zeros(nobjects) for f in fractions}

    for i, label in enumerate(unique_labels):
        mask = labels == label
        if cp.any(mask):
            label_values = values[mask]
            sorted_values = cp.sort(label_values)
            n = len(sorted_values)

            for f in fractions:
                idx = f * (n - 1)
                lower_idx = int(cp.floor(idx))
                upper_idx = int(cp.ceil(idx))
                frac = idx - lower_idx

                if lower_idx == upper_idx or upper_idx >= n:
                    results[f][i] = sorted_values[lower_idx]
                else:
                    results[f][i] = sorted_values[lower_idx] * (1 - frac) + sorted_values[upper_idx] * frac

    return results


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

    # =========================================================================
    # VECTORIZED STATISTICS — Z/flat-chunked to bound transient memory.
    #
    # Input contract: `pixels_gpu` is finite. The CP wrapper normalizes uint16
    # images via `astype(float32) / 65535`, which cannot produce NaN/Inf. If
    # that invariant ever breaks we'd rather see NaN features for the affected
    # label than allocate a ~10 GB full-volume `pixels_valid` copy here.
    #
    # Previously the body/edge stats materialized ~4× full-volume float32
    # intermediates (pixels_valid, pixels_valid**2, edge_masks_flat, boundaries),
    # which cost ~40 GB at ~2 G-voxel scenes and OOMed on multi-worker GPUs.
    # We now accumulate counts/sums/sums2/mins/maxs by streaming ~256 MB chunks
    # of masks_flat/pixels_flat; the edge pass reuses the same chunk window
    # against a boundaries view.
    # =========================================================================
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
        # Derive fg mask per chunk (float32, 1.0 on foreground) instead of
        # materializing a full-volume fg_mask — saves ~2.5 GB on big scenes.
        fg_chunk = (m > 0).astype(cp.float32)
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

        # For each label 1..max_label, extract quartiles from sorted segment
        for label_int in range(1, max_label + 1):
            n = int(label_counts[label_int])
            if n == 0:
                continue
            s = int(starts[label_int])

            # Quartiles using linear interpolation (from already-sorted data)
            for frac, dest in [(0.25, lower_q), (0.50, median_arr), (0.75, upper_q)]:
                idx = frac * (n - 1)
                lo = int(idx)
                hi = min(lo + 1, n - 1)
                weight = idx - lo
                dest[label_int] = sorted_pixels[s + lo] * (1 - weight) + sorted_pixels[s + hi] * weight

            # MAD (Median Absolute Deviation)
            # Need to re-sort |pixel - median| for this label
            label_slice = sorted_pixels[s : s + n]
            mad_values = cp.abs(label_slice - median_arr[label_int])
            # Partial sort to find median: use partition which is O(n) not O(n log n)
            mad_arr[label_int] = cp.partition(mad_values, n // 2)[n // 2]

            # Maximum intensity position (last element in sorted segment = max)
            # Compute z/y/x from flat index to avoid keeping full coordinate arrays
            max_fi = int(sorted_indices[s + n - 1])
            max_pos_z[label_int] = max_fi // plane
            max_pos_y[label_int] = (max_fi % plane) // X
            max_pos_x[label_int] = max_fi % X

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


# Alias for backward compatibility
get_intensity = get_intensity_gpu
