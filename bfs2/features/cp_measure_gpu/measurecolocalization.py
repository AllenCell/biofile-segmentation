"""
GPU-accelerated Colocalization Measurements.

This module provides CuPy-based GPU acceleration for colocalization analysis:
- Pearson correlation
- Manders coefficients
- Costes automated threshold
- Rank-weighted colocalization
- Overlap coefficient and K1/K2

Each function follows cp_measure's definition of the measurement (thresholds,
tie handling, empty and zero-total cases); only the summation order differs.
"""

import numpy as np

from .backend import (
    GPU_AVAILABLE,
    get_array_module_from_array,
    to_cpu,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp

# Import constants from original module
from cp_measure.core.measurecolocalization import (
    F_CORRELATION_FORMAT,
    F_COSTES_FORMAT,
    F_K_FORMAT,
    F_MANDERS_FORMAT,
    F_OVERLAP_FORMAT,
    F_RWC_FORMAT,
    F_SLOPE_FORMAT,
    M_FASTER,
)


def _extract_pixels_gpu(pixels_1: "cp.ndarray", pixels_2: "cp.ndarray", mask: "cp.ndarray"):
    """Extract pixels within mask on GPU."""
    fi = pixels_1[mask]
    si = pixels_2[mask]
    labels = mask.astype(cp.uint32)[mask]
    lrange = cp.arange(labels.max(), dtype=cp.int32) + 1
    return fi, si, labels, lrange


def _label_index(masks_gpu, unique_labels, *value_arrays):
    """Return (idx, *flattened values, n_labels) for segmented reductions.

    ``idx`` maps every labelled voxel to a dense 0..n-1 slot, so the whole
    object set can be reduced with ``bincount`` in one pass instead of looping.
    """
    xp = get_array_module_from_array(masks_gpu)
    flat = masks_gpu.ravel()
    keep = flat > 0
    lab = flat[keep]
    idx = xp.searchsorted(unique_labels, lab).astype(xp.int32)
    values = [arr.ravel()[keep] for arr in value_arrays]
    return (idx, *values, int(unique_labels.size))


def _segment_max(idx, values, n_labels):
    """Per-label maximum, as one scatter-max rather than a reduction per label."""
    xp = get_array_module_from_array(values)
    # NaN-safe initializer. ``values.min()`` is NaN as soon as ANY voxel is NaN,
    # and ``maximum.at`` propagates that NaN into EVERY label — so one bad voxel
    # would invalidate the maximum, and hence Manders/RWC, for the whole image.
    # ``nanmin`` keeps the NaN confined to the labels that actually contain one,
    # which is what the per-label ``max()`` loop this replaced did.
    fill = xp.nanmin(values) if values.size else 0
    out = xp.full(n_labels, fill, dtype=values.dtype)
    xp.maximum.at(out, idx, values)
    return out


def _segment_dense_rank(idx, values, counts, starts):
    """Dense rank of each value WITHIN its label, and each label's highest rank.

    cp_measure's RWC ranks a label's voxels by value with ties sharing a rank
    (0, 1, 1, 2, ...), so the rank counts distinct values below a voxel. One
    sort by (label, value) gives every label's run; a voxel starts a new rank
    when its value differs from the previous voxel of the same label.
    """
    xp = get_array_module_from_array(values)
    order = xp.lexsort(xp.stack([values, idx]))
    sorted_values = values[order]
    sorted_idx = idx[order]
    changed = xp.zeros(values.size, dtype=xp.int64)
    changed[1:] = (sorted_values[1:] != sorted_values[:-1]) & (sorted_idx[1:] == sorted_idx[:-1])
    run = xp.cumsum(changed)
    dense_sorted = run - run[starts[sorted_idx]]
    rank = xp.empty(values.size, dtype=xp.int64)
    rank[order] = dense_sorted
    return rank, dense_sorted[starts + counts - 1]


def _thresholded(idx, fi_all, si_all, n_labels, thr):
    """cp_measure's per-label threshold masks: voxels at or above thr% of the label's maximum."""
    max_fi = _segment_max(idx, fi_all, n_labels)
    max_si = _segment_max(idx, si_all, n_labels)
    above_fi = fi_all >= (thr / 100) * max_fi[idx]
    above_si = si_all >= (thr / 100) * max_si[idx]
    return above_fi, above_si, above_fi & above_si


def _ratio_where_combined(xp, any_combined, num, tot):
    """``num / tot`` for labels with a combined voxel, 0.0 for the rest.

    cp_measure returns 0.0 when no voxel passes both thresholds and otherwise
    divides unguarded, so a zero total gives NaN (or inf), not 0.0.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return xp.where(any_combined, num / tot, 0.0)


def get_correlation_pearson_gpu(
    pixels_1: np.ndarray, pixels_2: np.ndarray, masks: np.ndarray, use_gpu: bool | None = None
) -> dict[str, list]:
    """
    GPU-accelerated Pearson correlation and slope.

    Parameters
    ----------
    pixels_1, pixels_2 : numpy.ndarray
        Input images
    masks : numpy.ndarray
        Labeled mask
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary with correlation and slope values
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.core.measurecolocalization import get_correlation_pearson

        return get_correlation_pearson(pixels_1, pixels_2, masks)

    pixels_1_gpu = to_gpu(pixels_1)
    pixels_2_gpu = to_gpu(pixels_2)
    masks_gpu = to_gpu(masks)
    xp = get_array_module_from_array(masks_gpu)

    unique_labels = xp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    idx, f, s, n_labels = _label_index(masks_gpu, unique_labels, pixels_1_gpu, pixels_2_gpu)
    if n_labels == 0:
        return {F_CORRELATION_FORMAT: [], F_SLOPE_FORMAT: []}

    # numpy.corrcoef / numpy.cov, segmented: centre on the label mean first (two
    # passes), so bright low-contrast objects do not lose their variance to
    # cancellation, then divide in corrcoef's order and clip to [-1, 1].
    f = f.astype(xp.float64)
    s = s.astype(xp.float64)
    counts = xp.bincount(idx, minlength=n_labels).astype(xp.float64)
    fc = f - (xp.bincount(idx, weights=f, minlength=n_labels) / counts)[idx]
    sc = s - (xp.bincount(idx, weights=s, minlength=n_labels) / counts)[idx]
    dof = counts - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        cov_fs = xp.bincount(idx, weights=fc * sc, minlength=n_labels) / dof
        var_f = xp.bincount(idx, weights=fc * fc, minlength=n_labels) / dof
        var_s = xp.bincount(idx, weights=sc * sc, minlength=n_labels) / dof
        corr_arr = xp.clip(cov_fs / xp.sqrt(var_f) / xp.sqrt(var_s), -1, 1)
        slope_arr = cov_fs / var_f

    return {
        F_CORRELATION_FORMAT: [float(v) for v in to_cpu(corr_arr)],
        F_SLOPE_FORMAT: [float(v) for v in to_cpu(slope_arr)],
    }


def get_correlation_manders_fold_gpu(
    pixels_1: np.ndarray, pixels_2: np.ndarray, masks: np.ndarray, thr: int = 15, use_gpu: bool | None = None
) -> dict[str, list]:
    """
    GPU-accelerated Manders coefficients.

    Parameters
    ----------
    pixels_1, pixels_2 : numpy.ndarray
        Input images
    masks : numpy.ndarray
        Labeled mask
    thr : int
        Threshold percentage
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary with Manders coefficients
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.core.measurecolocalization import get_correlation_manders_fold

        return get_correlation_manders_fold(pixels_1, pixels_2, masks, thr)

    pixels_1_gpu = to_gpu(pixels_1)
    pixels_2_gpu = to_gpu(pixels_2)
    masks_gpu = to_gpu(masks)
    xp = get_array_module_from_array(masks_gpu)

    unique_labels = xp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]

    # Fully segmented: every object is handled in the same handful of kernels.
    #
    # The per-label loop ran ~8 reductions AND several float() host syncs per
    # object, so a small volume with a few dozen labels took seconds. The
    # `masks_gpu == label` scan was not the dominant cost — the syncs were.
    idx, fi_all, si_all, n_labels = _label_index(masks_gpu, unique_labels, pixels_1_gpu, pixels_2_gpu)
    if n_labels == 0:
        return {f"{F_MANDERS_FORMAT}_1": [], f"{F_MANDERS_FORMAT}_2": []}

    above_fi, above_si, combined = _thresholded(idx, fi_all, si_all, n_labels, thr)

    zero = xp.zeros((), dtype=fi_all.dtype)
    tot_fi = xp.bincount(idx, weights=xp.where(above_fi, fi_all, zero), minlength=n_labels)
    tot_si = xp.bincount(idx, weights=xp.where(above_si, si_all, zero), minlength=n_labels)
    num_fi = xp.bincount(idx, weights=xp.where(combined, fi_all, zero), minlength=n_labels)
    num_si = xp.bincount(idx, weights=xp.where(combined, si_all, zero), minlength=n_labels)

    any_combined = xp.bincount(idx, weights=combined.astype(xp.float64), minlength=n_labels) > 0
    M1 = _ratio_where_combined(xp, any_combined, num_fi, tot_fi)
    M2 = _ratio_where_combined(xp, any_combined, num_si, tot_si)

    return {
        f"{F_MANDERS_FORMAT}_1": [float(v) for v in to_cpu(M1)],
        f"{F_MANDERS_FORMAT}_2": [float(v) for v in to_cpu(M2)],
    }


def get_correlation_rwc_gpu(
    pixels_1: np.ndarray, pixels_2: np.ndarray, masks: np.ndarray, thr: int = 15, use_gpu: bool | None = None
) -> dict[str, list]:
    """
    GPU-accelerated Rank Weighted Colocalization.

    Parameters
    ----------
    pixels_1, pixels_2 : numpy.ndarray
        Input images
    masks : numpy.ndarray
        Labeled mask
    thr : int
        Threshold percentage
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary with RWC coefficients
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.core.measurecolocalization import get_correlation_rwc

        return get_correlation_rwc(pixels_1, pixels_2, masks, thr)

    pixels_1_gpu = to_gpu(pixels_1)
    pixels_2_gpu = to_gpu(pixels_2)
    masks_gpu = to_gpu(masks)
    xp = get_array_module_from_array(masks_gpu)

    unique_labels = xp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]

    # Same segmented treatment as manders, plus a per-label dense rank.
    # R = the larger of the two channels' highest rank, plus one.
    idx, fi_all, si_all, n_labels = _label_index(masks_gpu, unique_labels, pixels_1_gpu, pixels_2_gpu)
    if n_labels == 0:
        return {f"{F_RWC_FORMAT}_1": [], f"{F_RWC_FORMAT}_2": []}

    counts = xp.bincount(idx, minlength=n_labels)
    starts = xp.cumsum(counts) - counts

    rank_fi, top_fi = _segment_dense_rank(idx, fi_all, counts, starts)
    rank_si, top_si = _segment_dense_rank(idx, si_all, counts, starts)

    r_per_voxel = (xp.maximum(top_fi, top_si) + 1)[idx]
    weight = (r_per_voxel - xp.abs(rank_fi - rank_si)) * 1.0 / r_per_voxel

    above_fi, above_si, combined = _thresholded(idx, fi_all, si_all, n_labels, thr)

    zero = xp.zeros((), dtype=xp.float64)
    fi64 = fi_all.astype(xp.float64)
    si64 = si_all.astype(xp.float64)
    tot_fi = xp.bincount(idx, weights=xp.where(above_fi, fi64, zero), minlength=n_labels)
    tot_si = xp.bincount(idx, weights=xp.where(above_si, si64, zero), minlength=n_labels)
    num_fi = xp.bincount(idx, weights=xp.where(combined, fi64 * weight, zero), minlength=n_labels)
    num_si = xp.bincount(idx, weights=xp.where(combined, si64 * weight, zero), minlength=n_labels)

    any_combined = xp.bincount(idx, weights=combined.astype(xp.float64), minlength=n_labels) > 0
    RWC1 = _ratio_where_combined(xp, any_combined, num_fi, tot_fi)
    RWC2 = _ratio_where_combined(xp, any_combined, num_si, tot_si)

    return {
        f"{F_RWC_FORMAT}_1": [float(v) for v in to_cpu(RWC1)],
        f"{F_RWC_FORMAT}_2": [float(v) for v in to_cpu(RWC2)],
    }


def get_correlation_costes_gpu(
    pixels_1: np.ndarray,
    pixels_2: np.ndarray,
    masks: np.ndarray,
    fast_costes: str = M_FASTER,
    thr: int = 15,
    use_gpu: bool | None = None,
    scale: int | None = None,
) -> dict[str, list]:
    """
    Costes automated-threshold coefficients, computed exactly as cp_measure does.

    Each object runs cp_measure's own threshold search and coefficient formula
    on the host. The search is a sequential bisection per object with a host
    decision at every step, so it gains nothing from the GPU.

    Parameters
    ----------
    pixels_1, pixels_2 : numpy.ndarray or cupy.ndarray
        Input images, scaled to 0-1
    masks : numpy.ndarray or cupy.ndarray
        Labeled mask (contiguous labels 1..N)
    fast_costes : str
        cp_measure's threshold search method
    thr : int
        Unused, as in cp_measure (Costes picks its own threshold)
    use_gpu : bool, optional
        Ignored; accepted for the registry's common signature
    scale : int, optional
        Intensity scale of the source image (255 for 8-bit, 65535 for 16-bit):
        the search tests thresholds in steps of 1/scale. None infers it from
        ``pixels_1``'s dtype, as cp_measure does -- which is 1 for an image
        already scaled to 0-1, a one-step grid that would stop every search at
        a zero threshold, so a 0-1 float image needs its source's scale passed.

    Returns
    -------
    dict
        Dictionary with Costes coefficients

    Raises
    ------
    ValueError
        If the scale is below 2 -- a 0-1 float image with no ``scale`` given, or
        a float SOURCE image, whose ``cp_intensity_scale`` is 1. cp_measure 0.3
        refuses the same inputs (``scale_max``); there is no acquisition scale to
        recover for float data, so the pipeline fails the measurement instead of
        searching a one-step grid.
    """
    from cp_measure.core.measurecolocalization import _costes_pair, _iter_label_pixels, infer_scale

    pixels_1_cpu = to_cpu(pixels_1)
    pixels_2_cpu = to_cpu(pixels_2)
    masks_cpu = to_cpu(masks)
    if scale is None:
        scale = infer_scale(pixels_1_cpu)
    if scale < 2:
        # A float source has no quantization grid to search (the pipeline's
        # cp_intensity_scale reports 1 for it), and the old one-step search
        # returned coefficients that meant nothing. Fail where the user can act.
        raise ValueError(
            f"Costes needs the source image's intensity scale, got scale={scale}: a 0-1 float "
            "image carries none. Pass the scale it was normalized from (65535 for 16-bit, 255 for 8-bit), "
            "or leave Costes (cp_enable_costes) off for float source images."
        )

    c1: list[float] = []
    c2: list[float] = []
    for fi, si in _iter_label_pixels(pixels_1_cpu, pixels_2_cpu, masks_cpu):
        if fi is None or si is None or fi.size == 0:
            c1.append(0.0)
            c2.append(0.0)
            continue
        # cp_measure (0.3) runs the search in float64 whatever the image dtype.
        # Cast per object, so a float32 volume is not doubled in host memory.
        C1, C2 = _costes_pair(fi.astype(np.float64, copy=False), si.astype(np.float64, copy=False), scale, fast_costes)
        c1.append(C1)
        c2.append(C2)
    return {f"{F_COSTES_FORMAT}_1": c1, f"{F_COSTES_FORMAT}_2": c2}


def get_correlation_overlap_gpu(
    pixels_1: np.ndarray, pixels_2: np.ndarray, masks: np.ndarray, thr: int = 15, use_gpu: bool | None = None
) -> dict[str, list]:
    """
    Overlap coefficient and K1/K2, as cp_measure's ``get_correlation_overlap`` defines them.

    Runs on the GPU, or on NumPy with ``use_gpu=False`` -- not through
    cp_measure, whose version divides Python floats and raises
    ``ZeroDivisionError`` for an object whose thresholded voxels are all zero
    in one channel. This returns NaN there, the value its ``errstate`` guard
    intends.

    Parameters
    ----------
    pixels_1, pixels_2 : numpy.ndarray
        Input images
    masks : numpy.ndarray
        Labeled mask
    thr : int
        Threshold percentage
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary with the overlap coefficient and K1/K2
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    move = to_gpu if use_gpu else np.asarray
    pixels_1_gpu = move(pixels_1)
    pixels_2_gpu = move(pixels_2)
    masks_gpu = move(masks)
    xp = get_array_module_from_array(masks_gpu)

    unique_labels = xp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    idx, fi_all, si_all, n_labels = _label_index(masks_gpu, unique_labels, pixels_1_gpu, pixels_2_gpu)
    if n_labels == 0:
        return {F_OVERLAP_FORMAT: [], f"{F_K_FORMAT}_1": [], f"{F_K_FORMAT}_2": []}

    _, _, combined = _thresholded(idx, fi_all, si_all, n_labels, thr)

    zero = xp.zeros((), dtype=xp.float64)
    fi64 = xp.where(combined, fi_all.astype(xp.float64), zero)
    si64 = xp.where(combined, si_all.astype(xp.float64), zero)
    fpsq = xp.bincount(idx, weights=fi64 * fi64, minlength=n_labels)
    spsq = xp.bincount(idx, weights=si64 * si64, minlength=n_labels)
    prod = xp.bincount(idx, weights=fi64 * si64, minlength=n_labels)

    any_combined = xp.bincount(idx, weights=combined.astype(xp.float64), minlength=n_labels) > 0
    overlap = _ratio_where_combined(xp, any_combined, prod, xp.sqrt(fpsq * spsq))
    K1 = _ratio_where_combined(xp, any_combined, prod, fpsq)
    K2 = _ratio_where_combined(xp, any_combined, prod, spsq)

    return {
        F_OVERLAP_FORMAT: [float(v) for v in to_cpu(overlap)],
        f"{F_K_FORMAT}_1": [float(v) for v in to_cpu(K1)],
        f"{F_K_FORMAT}_2": [float(v) for v in to_cpu(K2)],
    }
