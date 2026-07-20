"""
GPU-accelerated Colocalization Measurements.

This module provides CuPy-based GPU acceleration for colocalization analysis:
- Pearson correlation
- Manders coefficients
- Costes automated threshold
- Rank-weighted colocalization
"""

import numpy as np

from .backend import (
    GPU_AVAILABLE,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp

# Import constants from original module
from cp_measure.core.measurecolocalization import (
    F_CORRELATION_FORMAT,
    F_COSTES_FORMAT,
    F_MANDERS_FORMAT,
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

    unique_labels = cp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    if unique_labels.size == 0:
        return {F_CORRELATION_FORMAT: [], F_SLOPE_FORMAT: []}

    flat_m = masks_gpu.ravel()
    fi = pixels_1_gpu.ravel().astype(cp.float64, copy=False)
    si = pixels_2_gpu.ravel().astype(cp.float64, copy=False)
    fg = flat_m > 0
    lab = flat_m[fg].astype(cp.int64, copy=False)
    f = fi[fg]
    s = si[fg]

    n_bins = int(cp.max(lab)) + 1
    counts = cp.bincount(lab, minlength=n_bins).astype(cp.float64)
    sum_f = cp.bincount(lab, weights=f, minlength=n_bins)
    sum_s = cp.bincount(lab, weights=s, minlength=n_bins)
    sum_f2 = cp.bincount(lab, weights=f * f, minlength=n_bins)
    sum_s2 = cp.bincount(lab, weights=s * s, minlength=n_bins)
    sum_fs = cp.bincount(lab, weights=f * s, minlength=n_bins)

    lbl = unique_labels.astype(cp.int64, copy=False)
    c = counts[lbl]
    num = c * sum_fs[lbl] - sum_f[lbl] * sum_s[lbl]
    den_f = c * sum_f2[lbl] - sum_f[lbl] ** 2
    den_s = c * sum_s2[lbl] - sum_s[lbl] ** 2
    denom = cp.sqrt(cp.maximum(den_f, 0.0) * cp.maximum(den_s, 0.0))
    corr_arr = cp.where((c >= 2) & (denom > 0), num / denom, cp.nan)

    var_f = cp.maximum(c * sum_f2[lbl] - sum_f[lbl] ** 2, 0.0)
    slope_arr = cp.where((c >= 2) & (var_f > 0), num / var_f, cp.nan)

    correlations = [float(v) for v in corr_arr.get()]
    slopes = [float(v) for v in slope_arr.get()]

    return {
        F_CORRELATION_FORMAT: correlations,
        F_SLOPE_FORMAT: slopes,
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

    unique_labels = cp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]

    M1_list = []
    M2_list = []

    for label in unique_labels:
        mask = masks_gpu == label
        fi = pixels_1_gpu[mask]
        si = pixels_2_gpu[mask]

        if len(fi) == 0:
            M1_list.append(0.0)
            M2_list.append(0.0)
            continue

        # Threshold as percentage of maximum
        tff = (thr / 100) * cp.max(fi)
        tss = (thr / 100) * cp.max(si)

        combined_thresh = (fi >= tff) & (si >= tss)

        if cp.any(combined_thresh):
            fi_thresh = fi[combined_thresh]
            si_thresh = si[combined_thresh]

            tot_fi = cp.sum(fi[fi >= tff])
            tot_si = cp.sum(si[si >= tss])

            M1 = float(cp.sum(fi_thresh) / tot_fi) if tot_fi > 0 else 0.0
            M2 = float(cp.sum(si_thresh) / tot_si) if tot_si > 0 else 0.0
        else:
            M1, M2 = 0.0, 0.0

        M1_list.append(M1)
        M2_list.append(M2)

    return {
        f"{F_MANDERS_FORMAT}_1": M1_list,
        f"{F_MANDERS_FORMAT}_2": M2_list,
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

    unique_labels = cp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]

    RWC1_list = []
    RWC2_list = []

    for label in unique_labels:
        mask = masks_gpu == label
        fi = pixels_1_gpu[mask]
        si = pixels_2_gpu[mask]

        if len(fi) == 0:
            RWC1_list.append(0.0)
            RWC2_list.append(0.0)
            continue

        # Thresholds
        tff = (thr / 100) * cp.max(fi)
        tss = (thr / 100) * cp.max(si)
        combined_thresh = (fi >= tff) & (si >= tss)

        if not cp.any(combined_thresh):
            RWC1_list.append(0.0)
            RWC2_list.append(0.0)
            continue

        # Compute ranks
        Rank1 = cp.argsort(cp.argsort(fi))
        Rank2 = cp.argsort(cp.argsort(si))

        # Weight based on rank difference
        R = max(int(cp.max(Rank1)), int(cp.max(Rank2))) + 1
        Di = cp.abs(Rank1 - Rank2)
        weight = (R - Di.astype(cp.float64)) / R

        fi_thresh = fi[combined_thresh]
        si_thresh = si[combined_thresh]
        weight_thresh = weight[combined_thresh]

        tot_fi = cp.sum(fi[fi >= tff])
        tot_si = cp.sum(si[si >= tss])

        RWC1 = float(cp.sum(fi_thresh * weight_thresh) / tot_fi) if tot_fi > 0 else 0.0
        RWC2 = float(cp.sum(si_thresh * weight_thresh) / tot_si) if tot_si > 0 else 0.0

        RWC1_list.append(RWC1)
        RWC2_list.append(RWC2)

    return {
        f"{F_RWC_FORMAT}_1": RWC1_list,
        f"{F_RWC_FORMAT}_2": RWC2_list,
    }


def get_correlation_costes_gpu(
    pixels_1: np.ndarray,
    pixels_2: np.ndarray,
    masks: np.ndarray,
    fast_costes: str = M_FASTER,
    thr: int = 15,
    use_gpu: bool | None = None,
) -> dict[str, list]:
    """
    GPU-accelerated Costes automated threshold correlation.

    Parameters
    ----------
    pixels_1, pixels_2 : numpy.ndarray
        Input images
    masks : numpy.ndarray
        Labeled mask
    fast_costes : str
        Method for threshold calculation
    thr : int
        Threshold percentage
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary with Costes coefficients
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.core.measurecolocalization import get_correlation_costes

        return get_correlation_costes(pixels_1, pixels_2, masks, fast_costes, thr)

    pixels_1_gpu = to_gpu(pixels_1)
    pixels_2_gpu = to_gpu(pixels_2)
    masks_gpu = to_gpu(masks)

    unique_labels = cp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]

    C1_list = []
    C2_list = []

    for label in unique_labels:
        mask = masks_gpu == label
        fi = pixels_1_gpu[mask]
        si = pixels_2_gpu[mask]

        if len(fi) < 3:
            C1_list.append(0.0)
            C2_list.append(0.0)
            continue

        # Infer scale
        if pixels_1.dtype in [np.uint8, np.int8]:
            scale = 255
        elif pixels_1.dtype in [np.uint16, np.int16]:
            scale = 65535
        else:
            scale = 1

        # Bisection method for Costes threshold (GPU-accelerated)
        thr_fi_c, thr_si_c = _bisection_costes_gpu(fi, si, scale)

        # Apply thresholds
        fi_above = fi > thr_fi_c
        si_above = si > thr_si_c
        combined_thresh = fi_above & si_above

        if not cp.any(combined_thresh):
            C1_list.append(0.0)
            C2_list.append(0.0)
            continue

        fi_thresh = fi[combined_thresh]
        si_thresh = si[combined_thresh]

        tot_fi = cp.sum(fi[fi_above]) if cp.any(fi_above) else 1.0
        tot_si = cp.sum(si[si_above]) if cp.any(si_above) else 1.0

        C1 = float(cp.sum(fi_thresh) / tot_fi)
        C2 = float(cp.sum(si_thresh) / tot_si)

        C1_list.append(C1)
        C2_list.append(C2)

    return {
        f"{F_COSTES_FORMAT}_1": C1_list,
        f"{F_COSTES_FORMAT}_2": C2_list,
    }


def _bisection_costes_gpu(fi: "cp.ndarray", si: "cp.ndarray", scale_max: int = 255):
    """GPU-accelerated bisection method for Costes threshold."""
    non_zero = (fi > 0) | (si > 0)

    if not cp.any(non_zero):
        return 0.0, 0.0

    xvar = cp.var(fi[non_zero], ddof=1)
    yvar = cp.var(si[non_zero], ddof=1)
    xmean = cp.mean(fi[non_zero])
    ymean = cp.mean(si[non_zero])

    z = fi[non_zero] + si[non_zero]
    zvar = cp.var(z, ddof=1)
    covar = 0.5 * (zvar - (xvar + yvar))

    denom = 2 * covar
    if abs(float(denom)) < 1e-10:
        return 0.0, 0.0

    num = (yvar - xvar) + cp.sqrt((yvar - xvar) ** 2 + 4 * covar**2)
    a = num / denom
    b = ymean - a * xmean

    # Bisection
    left = 1
    right = scale_max
    mid = int(((right - left) * 5 / 6) + left)
    lastmid = 0
    valid = 1

    while lastmid != mid:
        thr_fi_c = mid / scale_max
        thr_si_c = float(a * thr_fi_c + b)
        combt = (fi < thr_fi_c) | (si < thr_si_c)

        if cp.count_nonzero(combt) <= 2:
            left = mid - 1
        else:
            # Compute Pearson R
            fi_masked = fi[combt]
            si_masked = si[combt]

            fi_mean = cp.mean(fi_masked)
            si_mean = cp.mean(si_masked)
            fi_c = fi_masked - fi_mean
            si_c = si_masked - si_mean

            num = cp.sum(fi_c * si_c)
            denom = cp.sqrt(cp.sum(fi_c**2) * cp.sum(si_c**2))

            if denom > 0:
                costReg = float(num / denom)
            else:
                costReg = 0

            if costReg < 0:
                left = mid - 1
            else:
                right = mid + 1
                valid = mid

        lastmid = mid
        if right - left > 6:
            mid = int(((right - left) * 5 / 6) + left)
        else:
            mid = int(((right - left) / 2) + left)

    thr_fi_c = (valid - 1) / scale_max
    thr_si_c = float(a * thr_fi_c + b)

    return thr_fi_c, thr_si_c
