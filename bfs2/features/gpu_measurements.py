"""
GPU-accelerated label-based measurements using CuPy.

CRITICAL: GPU ALGORITHMS MUST NOT BE MODIFIED

This module contains GPU reduction kernels that have been carefully optimized
and validated. Any changes to the core algorithms will break output compatibility.

Features
--------
- GPU-accelerated measurements via CuPy bincount operations
- Memory gating: only allocates buffers for requested metrics
- Supports: voxels, int_mean, int_std, min, max, centroid, bbox
- Safe division helpers for CuPy arrays

Dependencies
------------
numpy : Array operations
cupy : GPU-accelerated computing (optional)

Setup
-----
This module uses CuPy's default memory pools. The whole process must stay on the
default pool (do NOT install a private pool via ``set_allocator``), otherwise
``get_default_memory_pool().free_all_blocks()`` cleanups elsewhere free the wrong
pool and leak VRAM. See ``measurement_pipeline._init_cupy``.

Notes
-----
Extracted from original cp_measure_extract_async_memaware_gpu_only_v2.py
lines 111-430. All GPU algorithms preserved EXACTLY as-is.

**DO NOT MODIFY CORE ALGORITHMS**
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

# Optional CuPy import
try:
    import cupy as cp

    _CUPY_AVAILABLE = True
except ImportError:
    _CUPY_AVAILABLE = False


# Supported GPU metrics
GPU_METRIC_KEYS = {"voxels", "int_mean", "int_std", "min", "max", "centroid", "bbox"}


def need_coords(metrics: Iterable[str]) -> bool:
    """
    Check if coordinate arrays (Z, Y, X) are needed for requested metrics.

    Parameters
    ----------
    metrics : iterable of str
        Requested metric names

    Returns
    -------
    bool
        True if 'centroid' or 'bbox' in metrics

    Notes
    -----
    Original: lines 313-315
    """
    ms = set(metrics)
    return ("centroid" in ms) or ("bbox" in ms)


def need_sums2(metrics: Iterable[str]) -> bool:
    """
    Check if sum-of-squares array is needed for requested metrics.

    Parameters
    ----------
    metrics : iterable of str
        Requested metric names

    Returns
    -------
    bool
        True if 'int_std' in metrics

    Notes
    -----
    Original: lines 317-318
    """
    return "int_std" in set(metrics)


def need_minmax(metrics: Iterable[str]) -> bool:
    """
    Check if min/max arrays are needed for requested metrics.

    Parameters
    ----------
    metrics : iterable of str
        Requested metric names

    Returns
    -------
    bool
        True if 'min' or 'max' in metrics

    Notes
    -----
    Original: lines 320-322
    """
    ms = set(metrics)
    return ("min" in ms) or ("max" in ms)


def weighted_centroid_with_geometric_fallback(
    weighted_coord_sums: np.ndarray,
    intensity_sums: np.ndarray,
    geometric_coord_sums: np.ndarray,
    voxel_counts: np.ndarray,
) -> np.ndarray:
    """
    Intensity-weighted centroid coordinate with a geometric-centroid fallback.

    For each label, returns ``Σ(coord·intensity) / Σintensity`` when the
    intensity sum is non-zero, otherwise the unweighted geometric centroid
    ``Σcoord / voxel_count``. When a label has zero voxels the result is 0.

    This mirrors the CuPy reduction in :func:`gpu_label_reductions` so the
    fallback semantics can be validated on CPU.

    Parameters
    ----------
    weighted_coord_sums : np.ndarray
        Per-label Σ(coord · intensity).
    intensity_sums : np.ndarray
        Per-label Σintensity.
    geometric_coord_sums : np.ndarray
        Per-label Σcoord (unweighted).
    voxel_counts : np.ndarray
        Per-label voxel counts.

    Returns
    -------
    np.ndarray
        Per-label centroid coordinate (float).
    """
    weighted_coord_sums = np.asarray(weighted_coord_sums, dtype=np.float64)
    intensity_sums = np.asarray(intensity_sums, dtype=np.float64)
    geometric_coord_sums = np.asarray(geometric_coord_sums, dtype=np.float64)
    voxel_counts = np.asarray(voxel_counts, dtype=np.float64)

    geo = np.where(voxel_counts != 0, geometric_coord_sums / np.where(voxel_counts != 0, voxel_counts, 1.0), 0.0)
    weighted = weighted_coord_sums / np.where(intensity_sums != 0, intensity_sums, 1.0)
    return np.where(intensity_sums != 0, weighted, geo)


def gpu_label_reductions(
    mask: np.ndarray, img: np.ndarray, labels_sorted: np.ndarray, metrics: list[str]
) -> dict[str, np.ndarray]:
    """
    Compute label-based measurements on GPU using CuPy bincount operations.

    CRITICAL: DO NOT MODIFY THIS ALGORITHM

    This function has been carefully optimized and validated. Changes will
    break output compatibility and may introduce numerical errors.

    Parameters
    ----------
    mask : np.ndarray
        Label mask with shape (Z, Y, X), integer dtype
        Labels can be arbitrary (non-sequential), but must match labels_sorted
    img : np.ndarray
        Intensity image with shape (Z, Y, X), any dtype
    labels_sorted : np.ndarray
        1D array of unique non-zero labels present in mask, sorted
        Used to map sequential indices 1..N to original label IDs
    metrics : list of str
        Requested metrics from: voxels, int_mean, int_std, min, max, centroid, bbox

    Returns
    -------
    dict of str -> np.ndarray
        Measurements for each label, keyed by metric name:
        - 'gpu_voxels' : int64, voxel counts
        - 'gpu_int_mean' : float32, intensity means
        - 'gpu_int_std' : float32, intensity std devs
        - 'gpu_int_min' : float32, intensity minimums
        - 'gpu_int_max' : float32, intensity maximums
        - 'gpu_centroid_z', 'gpu_centroid_y', 'gpu_centroid_x' : float32
        - 'gpu_bbox_zmin', 'gpu_bbox_zmax', etc. : float32

        All arrays have length N = len(labels_sorted).
        Results are in sequential order corresponding to labels_sorted.

    Notes
    -----
    Original: lines 324-430

    **Memory Gating**: Only allocates GPU buffers for requested metrics.
    For example:
    - Coordinate grids (Z, Y, X) only if centroid or bbox requested
    - sums2 only if int_std requested
    - min/max arrays only if min or max requested

    **Algorithm Details**:
    1. Transfer mask and image to GPU
    2. Conditionally allocate measurement arrays based on metrics
    3. Use cp.bincount for counts, sums, sums2
    4. Use cp.minimum.at / cp.maximum.at for min/max
    5. Extract results for sequential labels 1..N
    6. Transfer back to CPU as NumPy arrays

    **Safe Division**: Uses cp.where to avoid division by zero.

    Empty inputs (labels_sorted.size == 0) return empty dict.
    """
    if not _CUPY_AVAILABLE or labels_sorted.size == 0:
        return {}

    # Transfer to GPU
    lab = cp.asarray(mask.ravel(), dtype=cp.int32)
    val = cp.asarray(img.ravel(), dtype=cp.float32)

    if lab.size == 0:
        return {}

    Lmax = int(cp.max(lab).get())
    if Lmax == 0:
        return {}

    want = set(metrics)

    # Allocate counts if needed
    need_counts = ("voxels" in want) or ("int_mean" in want) or ("int_std" in want)
    counts_full = cp.bincount(lab, minlength=Lmax + 1) if need_counts else None

    # Allocate sums if needed
    need_sums = ("int_mean" in want) or ("int_std" in want) or ("centroid" in want)
    sums_full = cp.bincount(lab, weights=val, minlength=Lmax + 1) if need_sums else None
    sums2_full = cp.bincount(lab, weights=val * val, minlength=Lmax + 1) if need_sums2(want) else None

    # Allocate min/max if needed
    if need_minmax(want):
        vmin_full = cp.full((Lmax + 1,), cp.inf, dtype=cp.float32)
        vmax_full = cp.full((Lmax + 1,), -cp.inf, dtype=cp.float32)
        cp.minimum.at(vmin_full, lab, val)
        cp.maximum.at(vmax_full, lab, val)
    else:
        vmin_full = vmax_full = None

    # Coordinate-heavy metrics (centroid, bbox): operate on foreground flat indices
    # directly to avoid materializing full broadcasted Z/Y/X volumes.
    if need_coords(want):
        _, Y, X = mask.shape
        plane = Y * X

        fg = cp.nonzero(lab)[0]
        lf = lab[fg]

        fg_i64 = fg.astype(cp.int64, copy=False)
        zf_i = fg_i64 // plane
        rem_i = fg_i64 - zf_i * plane
        yf_i = rem_i // X
        xf_i = rem_i - yf_i * X

        zf = zf_i.astype(cp.float32, copy=False)
        yf = yf_i.astype(cp.float32, copy=False)
        xf = xf_i.astype(cp.float32, copy=False)

        if "centroid" in want:
            fg_val = val[fg]
            sumz_full = cp.bincount(lf, weights=fg_val * zf, minlength=Lmax + 1)
            sumy_full = cp.bincount(lf, weights=fg_val * yf, minlength=Lmax + 1)
            sumx_full = cp.bincount(lf, weights=fg_val * xf, minlength=Lmax + 1)
            # Unweighted (count-weighted) coordinate sums + voxel counts for the
            # geometric-centroid fallback used when an object's intensity sum is 0.
            geo_sumz_full = cp.bincount(lf, weights=zf, minlength=Lmax + 1)
            geo_sumy_full = cp.bincount(lf, weights=yf, minlength=Lmax + 1)
            geo_sumx_full = cp.bincount(lf, weights=xf, minlength=Lmax + 1)
            geo_counts_full = cp.bincount(lf, minlength=Lmax + 1).astype(cp.float32)
        else:
            sumz_full = sumy_full = sumx_full = None
            geo_sumz_full = geo_sumy_full = geo_sumx_full = None
            geo_counts_full = None

        if "bbox" in want:
            zmin_full = cp.full((Lmax + 1,), cp.inf, dtype=cp.float32)
            ymin_full = cp.full((Lmax + 1,), cp.inf, dtype=cp.float32)
            xmin_full = cp.full((Lmax + 1,), cp.inf, dtype=cp.float32)
            zmax_full = cp.full((Lmax + 1,), -cp.inf, dtype=cp.float32)
            ymax_full = cp.full((Lmax + 1,), -cp.inf, dtype=cp.float32)
            xmax_full = cp.full((Lmax + 1,), -cp.inf, dtype=cp.float32)

            cp.minimum.at(zmin_full, lf, zf)
            cp.maximum.at(zmax_full, lf, zf)
            cp.minimum.at(ymin_full, lf, yf)
            cp.maximum.at(ymax_full, lf, yf)
            cp.minimum.at(xmin_full, lf, xf)
            cp.maximum.at(xmax_full, lf, xf)
        else:
            zmin_full = ymin_full = xmin_full = None
            zmax_full = ymax_full = xmax_full = None

        del fg, lf, fg_i64, zf_i, rem_i, yf_i, xf_i, zf, yf, xf
    else:
        sumz_full = sumy_full = sumx_full = None
        geo_sumz_full = geo_sumy_full = geo_sumx_full = None
        geo_counts_full = None
        zmin_full = ymin_full = xmin_full = None
        zmax_full = ymax_full = xmax_full = None

    # Select results for sequential labels 1..N
    # (msk_seq is sequentially relabeled 1..N corresponding to labels_sorted)
    N = int(len(labels_sorted))
    labels_gpu = cp.arange(1, N + 1, dtype=cp.int32)
    out: dict[str, np.ndarray] = {}

    if "voxels" in want:
        out["gpu_voxels"] = counts_full[labels_gpu].get().astype(np.int64, copy=False)

    if "int_mean" in want:
        counts_l = counts_full[labels_gpu].astype(cp.float32)
        sums_l = sums_full[labels_gpu]
        # Safe division using cp.where
        mean_l = cp.where(counts_l != 0, sums_l / counts_l, cp.zeros_like(sums_l))
        out["gpu_int_mean"] = mean_l.get().astype(np.float32, copy=False)

    if "int_std" in want:
        counts_l = counts_full[labels_gpu].astype(cp.float32)
        sums_l = sums_full[labels_gpu]
        sums2_l = sums2_full[labels_gpu]
        # Safe division
        mean_l = cp.where(counts_l != 0, sums_l / counts_l, cp.zeros_like(sums_l))
        m2_l = cp.where(counts_l != 0, sums2_l / counts_l, cp.zeros_like(sums2_l))
        var_l = cp.maximum(m2_l - mean_l * mean_l, 0.0)
        out["gpu_int_std"] = cp.sqrt(var_l).get().astype(np.float32, copy=False)

    if "min" in want:
        out["gpu_int_min"] = vmin_full[labels_gpu].get().astype(np.float32, copy=False)

    if "max" in want:
        out["gpu_int_max"] = vmax_full[labels_gpu].get().astype(np.float32, copy=False)

    if "centroid" in want:
        sums_l = sums_full[labels_gpu]
        # Geometric (unweighted) centroid: Σcoord / voxel_count. Used as the
        # fallback when the intensity sum is 0 (matches the CPU path, which uses
        # the geometric centroid rather than a meaningless (0,0,0) corner).
        geo_counts_l = geo_counts_full[labels_gpu]
        nz = geo_counts_l != 0
        geo_z = cp.where(nz, geo_sumz_full[labels_gpu] / geo_counts_l, cp.zeros_like(sums_l))
        geo_y = cp.where(nz, geo_sumy_full[labels_gpu] / geo_counts_l, cp.zeros_like(sums_l))
        geo_x = cp.where(nz, geo_sumx_full[labels_gpu] / geo_counts_l, cp.zeros_like(sums_l))
        # Intensity-weighted centroid where sums_l != 0, else geometric fallback.
        wz = sums_l != 0
        cz = cp.where(wz, sumz_full[labels_gpu] / sums_l, geo_z)
        cy = cp.where(wz, sumy_full[labels_gpu] / sums_l, geo_y)
        cx = cp.where(wz, sumx_full[labels_gpu] / sums_l, geo_x)
        out["gpu_centroid_z"] = cz.get().astype(np.float32, copy=False)
        out["gpu_centroid_y"] = cy.get().astype(np.float32, copy=False)
        out["gpu_centroid_x"] = cx.get().astype(np.float32, copy=False)

    if "bbox" in want:
        out["gpu_bbox_zmin"] = zmin_full[labels_gpu].get().astype(np.float32, copy=False)
        out["gpu_bbox_zmax"] = zmax_full[labels_gpu].get().astype(np.float32, copy=False)
        out["gpu_bbox_ymin"] = ymin_full[labels_gpu].get().astype(np.float32, copy=False)
        out["gpu_bbox_ymax"] = ymax_full[labels_gpu].get().astype(np.float32, copy=False)
        out["gpu_bbox_xmin"] = xmin_full[labels_gpu].get().astype(np.float32, copy=False)
        out["gpu_bbox_xmax"] = xmax_full[labels_gpu].get().astype(np.float32, copy=False)

    return out
