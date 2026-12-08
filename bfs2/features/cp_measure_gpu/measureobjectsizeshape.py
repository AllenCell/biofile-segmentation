"""
GPU-accelerated Object Size and Shape Measurements.

This module provides CuPy-based GPU acceleration for size and shape measurements.
Key bottlenecks addressed:
- Distance transforms for radius calculations
- Zernike polynomial computations
- Moment calculations
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from math import factorial

import numpy as np

from .backend import (
    GPU_AVAILABLE,
    ensure_numpy,
    get_buffer,
    release_buffer,
    to_cpu,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage

# Import constants from original module
from cp_measure.core.measureobjectsizeshape import (
    F_AREA,
    F_BBOX_AREA,
    F_BBOX_VOLUME,
    F_CENTER_X,
    F_CENTER_Y,
    F_CENTER_Z,
    F_COMPACTNESS,
    F_CONVEX_AREA,
    F_ECCENTRICITY,
    F_EQUIVALENT_DIAMETER,
    F_EULER_NUMBER,
    F_EXTENT,
    F_FILLED_AREA,
    F_FORM_FACTOR,
    F_MAJOR_AXIS_LENGTH,
    F_MAX_X,
    F_MAX_Y,
    F_MAX_Z,
    F_MAXIMUM_RADIUS,
    F_MEAN_RADIUS,
    F_MEDIAN_RADIUS,
    F_MIN_X,
    F_MIN_Y,
    F_MIN_Z,
    F_MINOR_AXIS_LENGTH,
    F_ORIENTATION,
    F_PERIMETER,
    F_SOLIDITY,
    F_VOLUME,
    ZERNIKE_N,
)

F_SURFACE_AREA = "SurfaceArea"
F_SPHERICITY = "Sphericity"

# ---------------------------------------------------------------------------
# F19/F20: 3D euler_number / convex_area / solidity / filled_area on the full-GPU path.
#
#   * euler_number : the TRUE value, computed fully vectorized across all labels
#     at once (no per-object loop). Reproduces
#     ``skimage.measure.euler_number(image, connectivity=3)`` — the same
#     connectivity skimage regionprops uses for 3D — via a single sweep over the
#     8 corners of every 2x2x2 voxel block. Runs on cupy or numpy, so the GPU
#     and CPU backends agree by construction.
#   * convex_area / solidity / filled_area : skimage's values, object for object
#     (``convex_filled_3d``). Until they were added this path wrote the
#     bounding-box volume as ConvexArea, so Solidity was a copy of Extent, and
#     the plain volume as FilledArea, under the real columns' names.
#
# Euler LUT copied verbatim from ``skimage.measure._regionprops_utils``
# (Ohser et al. coefficients) so the result matches skimage bit-for-bit.

# Contributions to the 3D Euler number for each of the 256 2x2x2 voxel
# configurations, for 26-connectivity (skimage connectivity=3). Identical to
# ``skimage.measure._regionprops_utils.EULER_COEFS3D_26``.
_EULER_COEFS3D_26 = np.array(
    [
        0,
        1,
        1,
        0,
        1,
        0,
        -2,
        -1,
        1,
        -2,
        0,
        -1,
        0,
        -1,
        -1,
        0,
        1,
        0,
        -2,
        -1,
        -2,
        -1,
        -1,
        -2,
        -6,
        -3,
        -3,
        -2,
        -3,
        -2,
        0,
        -1,
        1,
        -2,
        0,
        -1,
        -6,
        -3,
        -3,
        -2,
        -2,
        -1,
        -1,
        -2,
        -3,
        0,
        -2,
        -1,
        0,
        -1,
        -1,
        0,
        -3,
        -2,
        0,
        -1,
        -3,
        0,
        -2,
        -1,
        0,
        1,
        1,
        0,
        1,
        -2,
        -6,
        -3,
        0,
        -1,
        -3,
        -2,
        -2,
        -1,
        -3,
        0,
        -1,
        -2,
        -2,
        -1,
        0,
        -1,
        -3,
        -2,
        -1,
        0,
        0,
        -1,
        -3,
        0,
        0,
        1,
        -2,
        -1,
        1,
        0,
        -2,
        -1,
        -3,
        0,
        -3,
        0,
        0,
        1,
        -1,
        4,
        0,
        3,
        0,
        3,
        1,
        2,
        -1,
        -2,
        -2,
        -1,
        -2,
        -1,
        1,
        0,
        0,
        3,
        1,
        2,
        1,
        2,
        2,
        1,
        1,
        -6,
        -2,
        -3,
        -2,
        -3,
        -1,
        0,
        0,
        -3,
        -1,
        -2,
        -1,
        -2,
        -2,
        -1,
        -2,
        -3,
        -1,
        0,
        -1,
        0,
        4,
        3,
        -3,
        0,
        0,
        1,
        0,
        1,
        3,
        2,
        0,
        -3,
        -1,
        -2,
        -3,
        0,
        0,
        1,
        -1,
        0,
        0,
        -1,
        -2,
        1,
        -1,
        0,
        -1,
        -2,
        -2,
        -1,
        0,
        1,
        3,
        2,
        -2,
        1,
        -1,
        0,
        1,
        2,
        2,
        1,
        0,
        -3,
        -3,
        0,
        -1,
        -2,
        0,
        1,
        -1,
        0,
        -2,
        1,
        0,
        -1,
        -1,
        0,
        -1,
        -2,
        0,
        1,
        -2,
        -1,
        3,
        2,
        -2,
        1,
        1,
        2,
        -1,
        0,
        2,
        1,
        -1,
        0,
        -2,
        1,
        -2,
        1,
        1,
        2,
        -2,
        3,
        -1,
        2,
        -1,
        2,
        0,
        1,
        0,
        -1,
        -1,
        0,
        -1,
        0,
        2,
        1,
        -1,
        2,
        0,
        1,
        0,
        1,
        1,
        0,
    ],
    dtype=np.int64,
)


# Relative position of each of the 8 corners of a 2x2x2 block, paired with the
# bit weight skimage's ``_EULER_CONFIG_3D`` convolution assigns to it. Sweeping
# these corners over all blocks reproduces that convolution's per-voxel config
# code, but vectorized across every label at once instead of per object.
_EULER_CORNER_WEIGHTS_3D = (
    ((0, 0, 0), 128),
    ((0, 0, 1), 32),
    ((0, 1, 0), 64),
    ((0, 1, 1), 16),
    ((1, 0, 0), 8),
    ((1, 0, 1), 2),
    ((1, 1, 0), 4),
    ((1, 1, 1), 1),
)


def _euler_number_3d_vectorized(masks, unique_labels, max_label, xp):
    """Per-label 3D Euler number (26-connectivity), fully vectorized.

    Reproduces ``skimage.measure.euler_number(image, connectivity=3)`` for every
    label simultaneously, with no per-object loop. The label volume is padded by
    one and swept over the 8 corners of every 2x2x2 voxel block (a constant 8
    iterations). For each block the per-label configuration code matches the
    weights of skimage's ``_EULER_CONFIG_3D`` convolution; each (block, label)
    pair is counted once (first-occurrence corner) and its LUT contribution is
    scatter-added to that label. Works on numpy or cupy via ``xp`` so the GPU
    and CPU results are identical by construction.

    Returns an ``xp`` float64 array aligned with ``unique_labels``.
    """
    n = int(len(unique_labels))
    if n == 0:
        return xp.zeros(0, dtype=xp.float64)

    coefs = xp.asarray(_EULER_COEFS3D_26)
    padded = xp.pad(masks, pad_width=1, mode="constant").astype(xp.int32, copy=False)
    sz, sy, sx = (d - 1 for d in padded.shape)

    # Corner views over all 2x2x2 blocks (slices, no copy), aligned by anchor.
    corners = [padded[rz : rz + sz, ry : ry + sy, rx : rx + sx] for (rz, ry, rx), _w in _EULER_CORNER_WEIGHTS_3D]
    weights = [w for _r, w in _EULER_CORNER_WEIGHTS_3D]

    euler_acc = xp.zeros(max_label + 1, dtype=xp.float64)

    for s in range(8):
        owner = corners[s]
        firstocc = owner > 0
        for t in range(s):
            firstocc &= owner != corners[t]
        if not bool(firstocc.any()):
            continue
        # Per-block configuration code for this owner label.
        code = xp.zeros(owner.shape, dtype=xp.int16)
        for c_arr, w in zip(corners, weights, strict=False):
            code += (c_arr == owner).astype(xp.int16) * xp.int16(w)
        contrib = coefs[code]
        euler_acc += xp.bincount(
            owner[firstocc],
            weights=contrib[firstocc],
            minlength=max_label + 1,
        )
        del firstocc, code, contrib

    euler = 0.125 * euler_acc[unique_labels]
    del padded, corners, euler_acc
    return euler


def _distance_transform_gpu(mask: "cp.ndarray") -> "cp.ndarray":
    """
    Compute Euclidean distance transform on GPU.

    Uses cupyx.scipy.ndimage.distance_transform_edt which is GPU-accelerated.

    Parameters
    ----------
    mask : cupy.ndarray
        Binary mask

    Returns
    -------
    cupy.ndarray
        Distance transform
    """
    return cp_ndimage.distance_transform_edt(mask)


def _compute_radius_stats_gpu(
    masks: "cp.ndarray", unique_labels: "cp.ndarray"
) -> tuple["cp.ndarray", "cp.ndarray", "cp.ndarray"]:
    """
    Compute maximum, mean, and median radius for each object on GPU.

    Optimized to minimize GPU→CPU syncs by batching all computations
    and transferring results only at the end.

    Parameters
    ----------
    masks : cupy.ndarray
        Label mask
    unique_labels : cupy.ndarray
        Array of unique label values

    Returns
    -------
    tuple
        (max_radius, mean_radius, median_radius) arrays
    """
    nobjects = len(unique_labels)
    # Use buffer pool for result arrays (reduces allocation overhead)
    max_radius = get_buffer((nobjects,), cp.float64)
    mean_radius = get_buffer((nobjects,), cp.float64)
    median_radius = get_buffer((nobjects,), cp.float64)
    max_radius.fill(0)
    mean_radius.fill(0)
    median_radius.fill(0)

    # Pre-compute bounding boxes for all labels using bincount (vectorized)
    # This is more efficient than calling cp.where for each label
    masks_flat = masks.ravel().astype(cp.int32, copy=False)
    max_label = int(masks_flat.max())

    # Create coordinate arrays for bbox computation (reuse across labels)
    if masks.ndim == 2:
        H, W = masks.shape
        y_coords = cp.arange(H, dtype=cp.float32)[:, None]
        x_coords = cp.arange(W, dtype=cp.float32)[None, :]
        y_flat = cp.broadcast_to(y_coords, (H, W)).ravel()
        x_flat = cp.broadcast_to(x_coords, (H, W)).ravel()

        # Compute bbox for all labels at once
        ymin_all = cp.full(max_label + 1, cp.inf, dtype=cp.float32)
        ymax_all = cp.full(max_label + 1, -cp.inf, dtype=cp.float32)
        xmin_all = cp.full(max_label + 1, cp.inf, dtype=cp.float32)
        xmax_all = cp.full(max_label + 1, -cp.inf, dtype=cp.float32)

        fg = masks_flat > 0
        fg_labels = masks_flat[fg]
        cp.minimum.at(ymin_all, fg_labels, y_flat[fg])
        cp.maximum.at(ymax_all, fg_labels, y_flat[fg])
        cp.minimum.at(xmin_all, fg_labels, x_flat[fg])
        cp.maximum.at(xmax_all, fg_labels, x_flat[fg])

        # Single batch GPU→CPU transfer (avoids per-object syncs)
        ymin_cpu = ymin_all.get()
        ymax_cpu = ymax_all.get()
        xmin_cpu = xmin_all.get()
        xmax_cpu = xmax_all.get()
        labels_cpu = unique_labels.get()

        for i, label in enumerate(labels_cpu):
            label_int = int(label)
            if ymin_cpu[label_int] == float("inf"):
                continue

            # Get pre-computed bbox (CPU-side, no GPU sync)
            y_min, y_max = int(ymin_cpu[label_int]), int(ymax_cpu[label_int]) + 1
            x_min, x_max = int(xmin_cpu[label_int]), int(xmax_cpu[label_int]) + 1

            # Extract ROI with padding
            y_start = max(0, y_min - 1)
            x_start = max(0, x_min - 1)
            y_end = min(H, y_max + 1)
            x_end = min(W, x_max + 1)

            obj_mask = masks[y_start:y_end, x_start:x_end] == label_int
            roi_padded = cp.pad(obj_mask, 1, mode="constant", constant_values=False)

            # Compute distance transform
            distances = _distance_transform_gpu(roi_padded)
            obj_distances = distances[roi_padded]

            if len(obj_distances) > 0:
                max_radius[i] = cp.max(obj_distances)
                mean_radius[i] = cp.mean(obj_distances)
                median_radius[i] = cp.median(obj_distances)
    else:
        # 3D case
        Z, H, W = masks.shape
        z_coords = cp.arange(Z, dtype=cp.float32)[:, None, None]
        y_coords = cp.arange(H, dtype=cp.float32)[None, :, None]
        x_coords = cp.arange(W, dtype=cp.float32)[None, None, :]

        z_flat = cp.broadcast_to(z_coords, (Z, H, W)).ravel()
        y_flat = cp.broadcast_to(y_coords, (Z, H, W)).ravel()
        x_flat = cp.broadcast_to(x_coords, (Z, H, W)).ravel()

        # Compute bbox for all labels at once
        zmin_all = cp.full(max_label + 1, cp.inf, dtype=cp.float32)
        zmax_all = cp.full(max_label + 1, -cp.inf, dtype=cp.float32)
        ymin_all = cp.full(max_label + 1, cp.inf, dtype=cp.float32)
        ymax_all = cp.full(max_label + 1, -cp.inf, dtype=cp.float32)
        xmin_all = cp.full(max_label + 1, cp.inf, dtype=cp.float32)
        xmax_all = cp.full(max_label + 1, -cp.inf, dtype=cp.float32)

        fg = masks_flat > 0
        fg_labels = masks_flat[fg]
        cp.minimum.at(zmin_all, fg_labels, z_flat[fg])
        cp.maximum.at(zmax_all, fg_labels, z_flat[fg])
        cp.minimum.at(ymin_all, fg_labels, y_flat[fg])
        cp.maximum.at(ymax_all, fg_labels, y_flat[fg])
        cp.minimum.at(xmin_all, fg_labels, x_flat[fg])
        cp.maximum.at(xmax_all, fg_labels, x_flat[fg])

        # Single batch GPU→CPU transfer (avoids per-object syncs)
        zmin_cpu = zmin_all.get()
        zmax_cpu = zmax_all.get()
        ymin_cpu = ymin_all.get()
        ymax_cpu = ymax_all.get()
        xmin_cpu = xmin_all.get()
        xmax_cpu = xmax_all.get()
        labels_cpu = unique_labels.get()

        for i, label in enumerate(labels_cpu):
            label_int = int(label)
            if zmin_cpu[label_int] == float("inf"):
                continue

            # Get pre-computed bbox (CPU-side, no GPU sync)
            z_min, z_max = int(zmin_cpu[label_int]), int(zmax_cpu[label_int]) + 1
            y_min, y_max = int(ymin_cpu[label_int]), int(ymax_cpu[label_int]) + 1
            x_min, x_max = int(xmin_cpu[label_int]), int(xmax_cpu[label_int]) + 1

            # Extract ROI with padding
            z_start = max(0, z_min - 1)
            y_start = max(0, y_min - 1)
            x_start = max(0, x_min - 1)
            z_end = min(Z, z_max + 1)
            y_end = min(H, y_max + 1)
            x_end = min(W, x_max + 1)

            obj_mask = masks[z_start:z_end, y_start:y_end, x_start:x_end] == label_int
            roi_padded = cp.pad(obj_mask, 1, mode="constant", constant_values=False)

            # Compute distance transform
            distances = _distance_transform_gpu(roi_padded)
            obj_distances = distances[roi_padded]

            if len(obj_distances) > 0:
                max_radius[i] = cp.max(obj_distances)
                mean_radius[i] = cp.mean(obj_distances)
                median_radius[i] = cp.median(obj_distances)

    # Copy results before releasing buffers (buffers will be reused)
    result_max = max_radius.copy()
    result_mean = mean_radius.copy()
    result_median = median_radius.copy()

    # Release buffers back to pool
    release_buffer(max_radius)
    release_buffer(mean_radius)
    release_buffer(median_radius)

    return result_max, result_mean, result_median


def _compute_zernike_for_projection(
    masks_2d: "cp.ndarray",
    unique_labels: "cp.ndarray",
    zernike_n: int = ZERNIKE_N,
) -> "cp.ndarray":
    """Compute Zernike shape features for a single 2D projection on GPU.

    Vectorized: processes all objects in parallel using scatter-based
    centroid/radius computation. Only the per-object polynomial evaluation
    loops (unavoidable due to variable pixel counts per object), but uses
    precomputed rho powers and batched GPU→CPU transfer.

    Memory-safe: never materializes (nobjects × npixels) matrices. Works
    on flat foreground coordinate arrays with label-based grouping.

    Parameters
    ----------
    masks_2d : cupy.ndarray
        2D label mask
    unique_labels : cupy.ndarray
        Array of unique foreground labels
    zernike_n : int
        Maximum Zernike order

    Returns
    -------
    cupy.ndarray
        Result matrix of shape (nobjects, n_polys)
    """
    nobjects = len(unique_labels)

    # Generate Zernike polynomial indices (n, m) where m >= 0 and (n-m) even
    zernike_indices: list[tuple[int, int]] = []
    for n in range(zernike_n + 1):
        for m in range(n % 2, n + 1, 2):
            zernike_indices.append((n, m))

    n_polys = len(zernike_indices)

    # Precompute radial polynomial coefficients on CPU (small factorial math)
    poly_coeffs: list[list[tuple[float, int]]] = []
    for n, m in zernike_indices:
        coeffs = []
        for k in range((n - m) // 2 + 1):
            coef = (
                (-1) ** k
                * factorial(n - k)
                / (factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k))
            )
            coeffs.append((float(coef), n - 2 * k))
        poly_coeffs.append(coeffs)

    result_matrix = cp.zeros((nobjects, n_polys), dtype=cp.float64)

    # Build label → object index map on GPU for O(1) lookup.
    # +1 because labels are 1-based; index 0 is unused.
    max_label = int(unique_labels.max()) + 1
    label_to_idx = cp.full(max_label, -1, dtype=cp.int32)
    label_to_idx[unique_labels] = cp.arange(nobjects, dtype=cp.int32)

    # Extract all foreground coordinates once
    all_ys, all_xs = cp.where(masks_2d > 0)
    if len(all_ys) == 0:
        return result_matrix

    all_labels = masks_2d[all_ys, all_xs]
    all_obj_idx = label_to_idx[all_labels]

    # Vectorized centroid computation via scatter-add
    all_ys_f = all_ys.astype(cp.float64)
    all_xs_f = all_xs.astype(cp.float64)
    counts = cp.zeros(nobjects, dtype=cp.float64)
    sum_y = cp.zeros(nobjects, dtype=cp.float64)
    sum_x = cp.zeros(nobjects, dtype=cp.float64)
    cp.add.at(counts, all_obj_idx, 1.0)
    cp.add.at(sum_y, all_obj_idx, all_ys_f)
    cp.add.at(sum_x, all_obj_idx, all_xs_f)

    # Avoid division by zero for empty objects
    safe_counts = cp.where(counts > 0, counts, 1.0)
    centroid_y = sum_y / safe_counts
    centroid_x = sum_x / safe_counts

    # Vectorized: compute normalized coords for all pixels at once
    dy = all_ys_f - centroid_y[all_obj_idx]
    dx = all_xs_f - centroid_x[all_obj_idx]
    dist = cp.sqrt(dy * dy + dx * dx)

    # Per-object max radius via scatter-max
    max_radius = cp.zeros(nobjects, dtype=cp.float64)
    cp.maximum.at(max_radius, all_obj_idx, dist)
    max_radius = cp.where(max_radius > 0, max_radius, 1.0)

    # Normalize all pixels to unit circle
    inv_radius = 1.0 / max_radius[all_obj_idx]
    y_norm = dy * inv_radius
    x_norm = dx * inv_radius
    rho = cp.sqrt(x_norm * x_norm + y_norm * y_norm)
    theta = cp.arctan2(y_norm, x_norm)

    # Filter to pixels inside unit circle (should be all, but guard)
    inside = rho <= 1.0
    if not cp.all(inside):
        rho = rho[inside]
        theta = theta[inside]
        all_obj_idx = all_obj_idx[inside]
        # Recompute counts for inside-only pixels
        counts = cp.zeros(nobjects, dtype=cp.float64)
        cp.add.at(counts, all_obj_idx, 1.0)
        safe_counts = cp.where(counts > 0, counts, 1.0)

    # Precompute rho powers (reused across all polynomials)
    rho_powers: dict[int, cp.ndarray] = {0: cp.ones_like(rho), 1: rho}
    for p in range(2, zernike_n + 1):
        rho_powers[p] = rho_powers[p - 1] * rho

    # Evaluate all polynomials — vectorized across all pixels, scatter-sum per object
    for poly_idx, (_n, m) in enumerate(zernike_indices):
        R = cp.zeros_like(rho)
        for coef, power in poly_coeffs[poly_idx]:
            R += coef * rho_powers[power]

        Z = R * cp.cos(m * theta)

        # Scatter-sum Z values per object, then divide by count
        poly_sum = cp.zeros(nobjects, dtype=cp.float64)
        cp.add.at(poly_sum, all_obj_idx, Z)
        result_matrix[:, poly_idx] = poly_sum / safe_counts

    return result_matrix


def _radial_poly_3d_coeffs(n: int, l_val: int) -> list[tuple[float, int]]:
    """Precompute 3D radial polynomial coefficients on CPU.

    Canterakis (1999) 3D radial polynomial, without the sqrt(2n+3) normalization
    (that factor is applied separately in the moment evaluation):

        R_nl(r) = sum_{s=0}^{(n-l)/2} c_s * r^{n-2s}

        c_s = (-1)^s * (n-s)! / (s! * ((n-l)/2-s)! * ((n+l)/2+1-s)!)
              * (2(n-s)+1) / (n+1)

    This is equivalent to the Novotni & Klein (2003) Eq. 5 formulation.
    """
    half = (n - l_val) // 2
    coeffs: list[tuple[float, int]] = []
    for s in range(half + 1):
        numer = (-1) ** s * factorial(n - s) * (2 * (n - s) + 1)
        denom = factorial(s) * factorial(half - s) * factorial((n + l_val) // 2 + 1 - s) * (n + 1)
        if denom != 0:
            coeffs.append((float(numer / denom), n - 2 * s))
    return coeffs


def _compute_zernike_3d_gpu(
    masks_3d: "cp.ndarray",
    unique_labels: "cp.ndarray",
    zernike_n: int = ZERNIKE_N,
) -> tuple["cp.ndarray", list[tuple[int, int, int]]]:
    """Compute 3D Zernike moments on GPU using spherical Zernike basis functions.

    Uses Canterakis (1999) 3D Zernike descriptors: Z_nl^m(r, θ, φ) = R_nl(r) * Y_l^m(θ, φ)
    where R_nl is a 3D radial polynomial on the unit ball and Y_l^m are real
    spherical harmonics.

    Vectorized: same scatter-based approach as the 2D version. All foreground
    voxels processed in flat arrays, no (nobjects × nvoxels) materialization.

    Parameters
    ----------
    masks_3d : cupy.ndarray
        3D label mask
    unique_labels : cupy.ndarray
        Array of unique foreground labels
    zernike_n : int
        Maximum Zernike order

    Returns
    -------
    tuple[cupy.ndarray, list[tuple[int, int, int]]]
        Result matrix (nobjects, n_moments) and list of (n, l, m) indices
    """
    nobjects = len(unique_labels)
    _F = cp.float32  # float32 halves GPU memory vs float64

    # Generate 3D Zernike indices: (n, l, m) where 0 <= l <= n, (n-l) even, 0 <= m <= l
    # Use m >= 0 only (real spherical harmonics combine ±m)
    zernike_indices: list[tuple[int, int, int]] = []
    for n in range(zernike_n + 1):
        for l_val in range(n % 2, n + 1, 2):  # (n-l) must be even
            for m in range(l_val + 1):
                zernike_indices.append((n, l_val, m))

    n_moments = len(zernike_indices)
    result_matrix = cp.zeros((nobjects, n_moments), dtype=_F)

    if nobjects == 0:
        return result_matrix, zernike_indices

    n_voxels = int((masks_3d > 0).sum())
    # 5 persistent arrays (rho, phi, cos_theta, sin_theta, obj_idx) × 4 bytes
    # + ~4 temporary arrays per moment × 4 bytes
    mem_estimate_gb = n_voxels * 4 * 9 / (1024**3)
    sys.stderr.write(
        f"[gpu-mem] zernike3d: {nobjects} objects, {n_voxels} voxels, est. peak ~{mem_estimate_gb:.1f}GB\n"
    )

    # Build label → index map
    max_label = int(unique_labels.max()) + 1
    label_to_idx = cp.full(max_label, -1, dtype=cp.int32)
    label_to_idx[unique_labels] = cp.arange(nobjects, dtype=cp.int32)

    # Extract all foreground voxel coordinates once
    all_zs, all_ys, all_xs = cp.where(masks_3d > 0)
    if len(all_zs) == 0:
        return result_matrix, zernike_indices

    all_labels = masks_3d[all_zs, all_ys, all_xs]
    all_obj_idx = label_to_idx[all_labels]
    del all_labels

    # Vectorized centroid via scatter-add (float32)
    all_zs_f = all_zs.astype(_F)
    all_ys_f = all_ys.astype(_F)
    all_xs_f = all_xs.astype(_F)
    del all_zs, all_ys, all_xs  # free int64 originals

    counts = cp.zeros(nobjects, dtype=_F)
    sum_z = cp.zeros(nobjects, dtype=_F)
    sum_y = cp.zeros(nobjects, dtype=_F)
    sum_x = cp.zeros(nobjects, dtype=_F)
    cp.add.at(counts, all_obj_idx, 1.0)
    cp.add.at(sum_z, all_obj_idx, all_zs_f)
    cp.add.at(sum_y, all_obj_idx, all_ys_f)
    cp.add.at(sum_x, all_obj_idx, all_xs_f)

    safe_counts = cp.where(counts > 0, counts, cp.float32(1.0))
    centroid_z = sum_z / safe_counts
    centroid_y = sum_y / safe_counts
    centroid_x = sum_x / safe_counts
    del sum_z, sum_y, sum_x

    # Normalized coordinates relative to centroid — compute spherical coords
    # in-place to minimize peak memory
    dz = all_zs_f - centroid_z[all_obj_idx]
    del all_zs_f
    dy = all_ys_f - centroid_y[all_obj_idx]
    del all_ys_f
    dx = all_xs_f - centroid_x[all_obj_idx]
    del all_xs_f, centroid_z, centroid_y, centroid_x

    dist = cp.sqrt(dz * dz + dy * dy + dx * dx)

    # Per-object max radius
    max_radius = cp.zeros(nobjects, dtype=_F)
    cp.maximum.at(max_radius, all_obj_idx, dist)
    max_radius = cp.where(max_radius > 0, max_radius, cp.float32(1.0))
    del dist

    inv_radius = 1.0 / max_radius[all_obj_idx]
    del max_radius
    dz *= inv_radius  # reuse dz/dy/dx as normalized coords
    dy *= inv_radius
    dx *= inv_radius
    del inv_radius

    # Spherical coordinates on unit ball
    rho = cp.sqrt(dx * dx + dy * dy + dz * dz)
    xy_dist = cp.sqrt(dx * dx + dy * dy)
    theta = cp.arctan2(xy_dist, dz)  # polar angle from z-axis [0, pi]
    phi = cp.arctan2(dy, dx)  # azimuthal angle [-pi, pi]
    del dz, dy, dx, xy_dist  # free normalized coords

    # Filter to voxels inside unit ball
    inside = rho <= 1.0
    if not cp.all(inside):
        rho = rho[inside]
        theta = theta[inside]
        phi = phi[inside]
        all_obj_idx = all_obj_idx[inside]
        counts = cp.zeros(nobjects, dtype=_F)
        cp.add.at(counts, all_obj_idx, 1.0)
        safe_counts = cp.where(counts > 0, counts, cp.float32(1.0))
    del inside

    cos_theta = cp.cos(theta)
    sin_theta = cp.sin(theta)
    del theta  # keep cos/sin, free theta

    # Precompute radial polynomial coefficients on CPU (small, no GPU memory)
    radial_coeffs_cache: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for n, l_val, _m in zernike_indices:
        if (n, l_val) not in radial_coeffs_cache:
            radial_coeffs_cache[(n, l_val)] = _radial_poly_3d_coeffs(n, l_val)

    def _compute_plm_inline(l_v: int, m_v: int, _ct: "cp.ndarray", _st: "cp.ndarray") -> "cp.ndarray":
        """Compute P_l^m(cos_theta) via recurrence WITHOUT caching.

        Recomputes from scratch each call to avoid storing ~55 GPU arrays
        (24+ GB for large masks). The recurrence is O(l) cheap multiplications
        per voxel — negligible vs. the I/O and scatter-add costs.
        """
        # Base case: P_m^m
        p_mm = cp.ones_like(_ct)
        for i in range(1, m_v + 1):
            p_mm = p_mm * (-(2 * i - 1)) * _st
        if l_v == m_v:
            return p_mm
        # P_{m+1}^m
        p_prev = _ct * (2 * m_v + 1) * p_mm
        del p_mm
        if l_v == m_v + 1:
            return p_prev
        # Recur upward: P_l^m from P_{l-1}^m and P_{l-2}^m
        p_prev2 = None  # will be set in first iteration
        for l_cur in range(m_v + 2, l_v + 1):
            if p_prev2 is None:
                # First iteration: p_prev2 = P_m^m (recompute cheaply)
                p_prev2 = cp.ones_like(_ct)
                for i in range(1, m_v + 1):
                    p_prev2 = p_prev2 * (-(2 * i - 1)) * _st
            p_next = ((2 * l_cur - 1) * _ct * p_prev - (l_cur + m_v - 1) * p_prev2) / (l_cur - m_v)
            p_prev2 = p_prev
            p_prev = p_next
        return p_prev

    # Evaluate all 3D Zernike moments — no rho_powers or plm caching.
    # Only 5 persistent GPU arrays: rho, phi, cos_theta, sin_theta, all_obj_idx.
    # Temporaries (R, plm, Y, Z) are reused per moment.
    for moment_idx, (n, l_val, m) in enumerate(zernike_indices):
        # 3D radial polynomial R_nl(rho) — compute rho^power inline
        R = cp.zeros_like(rho)
        for coef, power in radial_coeffs_cache[(n, l_val)]:
            if power == 0:
                R += _F(coef)
            elif power == 1:
                R += _F(coef) * rho
            else:
                R += _F(coef) * (rho**power)

        # Real spherical harmonic Y_l^m(theta, phi)
        plm = _compute_plm_inline(l_val, m, cos_theta, sin_theta)
        norm = _F(np.sqrt((2 * l_val + 1) * factorial(l_val - m) / (factorial(l_val + m) + 1e-300)))
        if m == 0:
            basis = norm * plm * R
        else:
            basis = _F(norm * np.sqrt(2.0)) * plm * cp.cos(m * phi) * R
        del plm, R

        # Overall normalization: sqrt(2n+3) for 3D Zernike, fused with scatter-sum
        scale = _F(np.sqrt(2 * n + 3))
        poly_sum = cp.zeros(nobjects, dtype=_F)
        cp.add.at(poly_sum, all_obj_idx, scale * basis)
        del basis
        result_matrix[:, moment_idx] = poly_sum / safe_counts

    # Free persistent GPU arrays
    del all_obj_idx, label_to_idx, rho, phi, cos_theta, sin_theta
    cp.get_default_memory_pool().free_all_blocks()

    return result_matrix, zernike_indices


def _normalize_spacing_3d(spacing: tuple | None) -> tuple[float, float, float]:
    """Normalize spacing tuple to positive (z, y, x) values."""
    if not spacing or len(spacing) != 3:
        return (1.0, 1.0, 1.0)
    try:
        z, y, x = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
    except Exception:
        return (1.0, 1.0, 1.0)
    if z <= 0 or y <= 0 or x <= 0:
        return (1.0, 1.0, 1.0)
    return (z, y, x)


def _compute_surface_area_3d_gpu(
    masks_gpu: "cp.ndarray",
    labels_fg: "cp.ndarray",
    fg: "cp.ndarray",
    max_label: int,
    spacing: tuple[float, float, float],
) -> "cp.ndarray":
    """Approximate per-object surface area on GPU via exposed voxel faces."""
    z_spacing, y_spacing, x_spacing = spacing
    area_xy = np.float32(y_spacing * x_spacing)  # faces normal to Z axis
    area_xz = np.float32(x_spacing * z_spacing)  # faces normal to Y axis
    area_yz = np.float32(y_spacing * z_spacing)  # faces normal to X axis

    padded = cp.pad(masks_gpu, 1, mode="constant", constant_values=0)
    center = padded[1:-1, 1:-1, 1:-1]

    exposed = cp.zeros(center.shape, dtype=cp.float32)
    exposed += cp.where((center > 0) & (padded[:-2, 1:-1, 1:-1] != center), area_xy, 0.0)
    exposed += cp.where((center > 0) & (padded[2:, 1:-1, 1:-1] != center), area_xy, 0.0)
    exposed += cp.where((center > 0) & (padded[1:-1, :-2, 1:-1] != center), area_xz, 0.0)
    exposed += cp.where((center > 0) & (padded[1:-1, 2:, 1:-1] != center), area_xz, 0.0)
    exposed += cp.where((center > 0) & (padded[1:-1, 1:-1, :-2] != center), area_yz, 0.0)
    exposed += cp.where((center > 0) & (padded[1:-1, 1:-1, 2:] != center), area_yz, 0.0)

    surface_all = cp.bincount(
        labels_fg,
        weights=exposed[fg].astype(cp.float64),
        minlength=max_label + 1,
    ).astype(cp.float64)
    return surface_all


def _compute_sizeshape_3d_gpu(
    masks_gpu: "cp.ndarray",
    spacing: tuple | None = None,
    timing_logs: bool = False,
    timing_prefix: str = "",
    include_moments: bool = False,
    include_filled: bool = True,
) -> dict:
    """Compute 3D size/shape metrics fully on GPU."""
    from bfs2.features.cp_measure_gpu.convex_filled_3d import count_in_hulls, filled_areas, hull_candidates, hull_set

    def _log(stage: str, t0: float, extra: str = "") -> None:
        if timing_logs:
            suffix = f" {extra}" if extra else ""
            sys.stderr.write(
                f"[timing] CP{timing_prefix} sizeshape::{stage}: {time.perf_counter() - t0:.4f}s{suffix}\n"
            )

    t_total = time.perf_counter()
    masks_gpu = masks_gpu.astype(cp.int32, copy=False)
    fg = masks_gpu > 0
    labels_fg = masks_gpu[fg]

    if labels_fg.size == 0:
        return {}

    t0 = time.perf_counter()
    unique_labels = cp.unique(labels_fg)
    unique_labels = unique_labels[unique_labels > 0]
    max_label = int(labels_fg.max())
    nobjects = int(unique_labels.size)
    _log("unique_labels", t0, f"objects={nobjects}")

    t0 = time.perf_counter()
    counts_all = cp.bincount(labels_fg, minlength=max_label + 1).astype(cp.float64)
    volume = counts_all[unique_labels]
    _log("volume", t0)

    t0 = time.perf_counter()
    Z, H, W = masks_gpu.shape
    # Per-plane accumulation. The previous version built cp.flatnonzero over the
    # whole volume plus four per-voxel int64 coordinate arrays -- about 7.5 GB of
    # live temporaries on a 483 M-voxel stack, and flatnonzero alone needs a
    # full-volume int64 scratch (3.9 GB), which is what exhausted a 48 GB card
    # (#654). Nothing downstream needs per-voxel coordinates: every consumer is a
    # per-label reduction, so they are accumulated a plane at a time and the
    # working set becomes one image instead of one volume.

    zmin_all = cp.full(max_label + 1, cp.inf, dtype=cp.float32)
    zmax_all = cp.full(max_label + 1, -cp.inf, dtype=cp.float32)
    ymin_all = cp.full(max_label + 1, cp.inf, dtype=cp.float32)
    ymax_all = cp.full(max_label + 1, -cp.inf, dtype=cp.float32)
    xmin_all = cp.full(max_label + 1, cp.inf, dtype=cp.float32)
    xmax_all = cp.full(max_label + 1, -cp.inf, dtype=cp.float32)

    # Extents and coordinate sums in ONE pass over z, so no per-voxel coordinate
    # array for the volume is ever created. cp.minimum.at/maximum.at are also
    # scatter-reduce kernels that serialise on duplicate indices; over a plane
    # they operate on ~500 k entries rather than 105 M.
    sum_z_all = cp.zeros(max_label + 1, dtype=cp.float64)
    sum_y_all = cp.zeros(max_label + 1, dtype=cp.float64)
    sum_x_all = cp.zeros(max_label + 1, dtype=cp.float64)
    # Second moments accumulate in the same pass; computing them later would
    # mean rebuilding the coordinates this loop exists to avoid.
    sum_zz_all = cp.zeros(max_label + 1, dtype=cp.float64)
    sum_yy_all = cp.zeros(max_label + 1, dtype=cp.float64)
    sum_xx_all = cp.zeros(max_label + 1, dtype=cp.float64)
    sum_zy_all = cp.zeros(max_label + 1, dtype=cp.float64)
    sum_zx_all = cp.zeros(max_label + 1, dtype=cp.float64)
    sum_yx_all = cp.zeros(max_label + 1, dtype=cp.float64)
    y_row = cp.arange(H, dtype=cp.float32).reshape(H, 1)
    x_col = cp.arange(W, dtype=cp.float32).reshape(1, W)
    for z in range(Z):
        plane = masks_gpu[z]
        sel = plane > 0
        if not bool(sel.any()):
            continue
        lab_p = plane[sel]
        yf_p = cp.broadcast_to(y_row, plane.shape)[sel]
        xf_p = cp.broadcast_to(x_col, plane.shape)[sel]
        zf_p = cp.full(lab_p.shape, float(z), dtype=cp.float32)

        cp.minimum.at(zmin_all, lab_p, zf_p)
        cp.maximum.at(zmax_all, lab_p, zf_p)
        cp.minimum.at(ymin_all, lab_p, yf_p)
        cp.maximum.at(ymax_all, lab_p, yf_p)
        cp.minimum.at(xmin_all, lab_p, xf_p)
        cp.maximum.at(xmax_all, lab_p, xf_p)

        # The moments are taken in float64. A float32 product of two coordinates above
        # 4096 needs more than its 24-bit mantissa, and the rounding survives the
        # E[y^2] - cy^2 subtraction below: an object at y = 10000 lost 28% of its
        # minor axis.
        zd, yd, xd = (a.astype(cp.float64) for a in (zf_p, yf_p, xf_p))
        sum_z_all += cp.bincount(lab_p, weights=zd, minlength=max_label + 1)
        sum_y_all += cp.bincount(lab_p, weights=yd, minlength=max_label + 1)
        sum_x_all += cp.bincount(lab_p, weights=xd, minlength=max_label + 1)
        sum_zz_all += cp.bincount(lab_p, weights=zd * zd, minlength=max_label + 1)
        sum_yy_all += cp.bincount(lab_p, weights=yd * yd, minlength=max_label + 1)
        sum_xx_all += cp.bincount(lab_p, weights=xd * xd, minlength=max_label + 1)
        sum_zy_all += cp.bincount(lab_p, weights=zd * yd, minlength=max_label + 1)
        sum_zx_all += cp.bincount(lab_p, weights=zd * xd, minlength=max_label + 1)
        sum_yx_all += cp.bincount(lab_p, weights=yd * xd, minlength=max_label + 1)

    zmin = zmin_all[unique_labels].astype(cp.float64)
    zmax = zmax_all[unique_labels].astype(cp.float64)
    ymin = ymin_all[unique_labels].astype(cp.float64)
    ymax = ymax_all[unique_labels].astype(cp.float64)
    xmin = xmin_all[unique_labels].astype(cp.float64)
    xmax = xmax_all[unique_labels].astype(cp.float64)

    # regionprops bbox max is exclusive; convert max index -> exclusive bound
    zmax_excl = zmax + 1.0
    ymax_excl = ymax + 1.0
    xmax_excl = xmax + 1.0
    bbox_volume = (zmax_excl - zmin) * (ymax_excl - ymin) * (xmax_excl - xmin)
    extent = volume / cp.maximum(bbox_volume, 1.0)
    _log("bbox_and_extent", t0)

    t0 = time.perf_counter()
    # Centroids from the sums accumulated in the pass above.
    centroid_z = sum_z_all[unique_labels] / cp.maximum(volume, 1.0)
    centroid_y = sum_y_all[unique_labels] / cp.maximum(volume, 1.0)
    centroid_x = sum_x_all[unique_labels] / cp.maximum(volume, 1.0)

    # Second-order central moments for axis lengths

    ex2 = sum_xx_all[unique_labels] / cp.maximum(volume, 1.0)
    ey2 = sum_yy_all[unique_labels] / cp.maximum(volume, 1.0)
    ez2 = sum_zz_all[unique_labels] / cp.maximum(volume, 1.0)
    exy = sum_yx_all[unique_labels] / cp.maximum(volume, 1.0)
    exz = sum_zx_all[unique_labels] / cp.maximum(volume, 1.0)
    eyz = sum_zy_all[unique_labels] / cp.maximum(volume, 1.0)

    cxx = cp.maximum(ex2 - centroid_x * centroid_x, 0.0)
    cyy = cp.maximum(ey2 - centroid_y * centroid_y, 0.0)
    czz = cp.maximum(ez2 - centroid_z * centroid_z, 0.0)
    cxy = exy - centroid_x * centroid_y
    cxz = exz - centroid_x * centroid_z
    cyz = eyz - centroid_y * centroid_z

    cov = cp.empty((nobjects, 3, 3), dtype=cp.float64)
    cov[:, 0, 0] = czz
    cov[:, 0, 1] = cyz
    cov[:, 0, 2] = cxz
    cov[:, 1, 0] = cyz
    cov[:, 1, 1] = cyy
    cov[:, 1, 2] = cxy
    cov[:, 2, 0] = cxz
    cov[:, 2, 1] = cxy
    cov[:, 2, 2] = cxx

    eigvals = cp.maximum(cp.linalg.eigvalsh(cov), 0.0)
    # Equivalent ellipsoid axis lengths from covariance eigenvalues
    major_axis = 2.0 * cp.sqrt(5.0 * eigvals[:, 2])
    minor_axis = 2.0 * cp.sqrt(5.0 * eigvals[:, 0])
    _log("centroid_and_axes", t0)

    # The convex hulls are built by qhull on the host from a few hundred candidate
    # vertices per object. qhull releases the GIL, so that runs in a worker thread while
    # the GPU computes surface area, Euler number and filled area, and is joined just
    # before it is needed. It starts only here: the per-plane loop above is bound by
    # Python kernel launches, and a thread contending for the GIL during it tripled its
    # time (0.8 s -> 2.5-3.4 s on a 305 x 1271 x 1263 stack).
    t0 = time.perf_counter()
    candidates = hull_candidates(masks_gpu, cp)
    hull_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sizeshape-hulls")
    hulls = hull_pool.submit(hull_set, *candidates, cp.asnumpy(unique_labels))
    hull_pool.shutdown(wait=False)
    _log("hull_candidates", t0, f"points={len(candidates[0])}")

    t0 = time.perf_counter()
    spacing_zyx = _normalize_spacing_3d(spacing)
    surface_all = _compute_surface_area_3d_gpu(
        masks_gpu=masks_gpu,
        labels_fg=labels_fg,
        fg=fg,
        max_label=max_label,
        spacing=spacing_zyx,
    )
    surface_area = surface_all[unique_labels]
    _log("surface_area", t0)

    t0 = time.perf_counter()
    eq_diameter = cp.power((6.0 * volume) / np.pi, 1.0 / 3.0)
    euler_number = _euler_number_3d_vectorized(masks_gpu, unique_labels, max_label, cp)
    _log("euler", t0, f"objects={nobjects}")

    if include_filled:
        t0 = time.perf_counter()
        filled_area = filled_areas(masks_gpu, unique_labels, volume, cp)
        _log("filled_area", t0)

    t0 = time.perf_counter()
    convex_area = count_in_hulls(hulls.result(), cp)
    # skimage reports a flat object's convex area as 0, so its solidity is inf
    solidity = volume / convex_area
    _log("convex_area", t0, "(waits for the host hulls)")

    t0 = time.perf_counter()
    voxel_volume = spacing_zyx[0] * spacing_zyx[1] * spacing_zyx[2]
    volume_for_sphericity = volume * voxel_volume
    sphericity_num = (np.pi ** (1.0 / 3.0)) * cp.power(6.0 * volume_for_sphericity, 2.0 / 3.0)
    sphericity = cp.where(surface_area > 0, sphericity_num / surface_area, 0.0)
    _log("derived_metrics", t0)

    if include_moments:
        # The 192 moment/inertia features cp_measure's CPU path returns and the
        # GPU path historically did not (#654). Gated because they roughly
        # triple the size/shape cost and most analyses never read them; with the
        # gate on, the two paths emit the same feature set.
        t_mom = time.perf_counter()
        from bfs2.features.cp_measure_gpu.sizeshape_moments import compute_moments_3d

        moment_features = compute_moments_3d(masks_gpu, (zmin_all, ymin_all, xmin_all), unique_labels, max_label, cp)
        _log("moments", t_mom, f"features={len(moment_features)}")
    else:
        moment_features = {}

    results = {
        F_VOLUME: volume,
        F_BBOX_VOLUME: bbox_volume,
        F_CONVEX_AREA: convex_area,
        F_EQUIVALENT_DIAMETER: eq_diameter,
        F_MAJOR_AXIS_LENGTH: major_axis,
        F_MINOR_AXIS_LENGTH: minor_axis,
        F_EXTENT: extent,
        F_EULER_NUMBER: euler_number,
        F_SOLIDITY: solidity,
        F_CENTER_X: centroid_x,
        F_CENTER_Y: centroid_y,
        F_CENTER_Z: centroid_z,
        F_MIN_X: xmin,
        F_MAX_X: xmax_excl,
        F_MIN_Y: ymin,
        F_MAX_Y: ymax_excl,
        F_MIN_Z: zmin,
        F_MAX_Z: zmax_excl,
        F_SURFACE_AREA: surface_area,
        F_SPHERICITY: sphericity,
    }

    if include_filled:
        results[F_FILLED_AREA] = filled_area

    # Add µm centroids only when real calibration is available
    # (_normalize_spacing_3d returns (1,1,1) when spacing is missing/invalid)
    sz, sy, sx = spacing_zyx
    _has_calibration = not (sz == 1.0 and sy == 1.0 and sx == 1.0)
    if _has_calibration:
        results["Center_X_um"] = centroid_x * sx
        results["Center_Y_um"] = centroid_y * sy
        results["Center_Z_um"] = centroid_z * sz

    results.update(moment_features)

    _log("total_gpu_3d", t_total, f"objects={nobjects}")
    return results


def _normalize_cpu_fallback(results_cpu: dict, spacing: tuple | None, *, is_3d: bool, include_moments: bool) -> dict:
    """Make a CPU result carry exactly the columns the GPU path would have returned.

    Every CPU branch goes through here -- the forced ``use_gpu=False`` path and the
    OOM fallback alike -- because which one runs depends on configuration and on how
    much VRAM happened to be free, and a schema that varies with either is the bug
    #654 is about.

    Three differences have to be reconciled, all 3D-only (the 2D path already matches):

    * cp_measure has no ``Sphericity`` and no micron centroids; the GPU path adds both.
    * cp_measure ALWAYS returns the 192 moment features; the GPU path emits them only
      when ``include_moments`` is set, so they are dropped here when it is not.
    * spacing is normalized first, so an uncalibrated ``(0, 0, 0)`` behaves like the
      GPU path's unit spacing rather than yielding a zero sphericity.
    """
    if not is_3d:
        return results_cpu
    _add_gpu_only_features_to_cpu(results_cpu, _normalize_spacing_3d(spacing))
    if not include_moments:
        from bfs2.features.cp_measure_gpu.sizeshape_moments import moment_feature_names

        for name in moment_feature_names():
            results_cpu.pop(name, None)
    return results_cpu


def _add_gpu_only_features_to_cpu(results_cpu: dict, spacing: tuple | None) -> None:
    """Give the CPU fallback the columns the GPU path adds, so the two schemas match.

    cp_measure has no Sphericity and no micron centroids; ``_compute_sizeshape_3d_gpu``
    emits both. Without this the fallback returns a DIFFERENT column set for the same
    masks and settings, and which one you get depends on how much GPU memory happened to
    be free (#654).

    The micron centroids are added only when spacing is real calibration, mirroring the
    GPU path's ``_has_calibration`` guard — with (1, 1, 1) the GPU omits them too.
    """
    results_cpu[F_SPHERICITY] = _sphericity_from_cpu(results_cpu, spacing)

    sz, sy, sx = _normalize_spacing_3d(spacing)
    if sz == 1.0 and sy == 1.0 and sx == 1.0:
        return  # uncalibrated: the GPU path omits the µm centroids as well
    for axis, scale in (("X", sx), ("Y", sy), ("Z", sz)):
        key = f"Center_{axis}"
        if key in results_cpu:
            results_cpu[f"Center_{axis}_um"] = np.asarray(results_cpu[key], dtype=float) * scale


def _sphericity_from_cpu(results_cpu: dict, spacing: tuple | None) -> np.ndarray:
    """Sphericity for the CPU fallback, matching :func:`_compute_sizeshape_3d_gpu` exactly.

    cp_measure returns ``Volume`` as a raw VOXEL COUNT (unscaled by spacing) but
    ``SurfaceArea`` in physical units, so the volume must be multiplied by the voxel
    volume before the ratio -- the same conversion the GPU path applies. Zero where
    surface area is zero, as on the GPU side.
    """
    voxel_volume = float(np.prod(spacing)) if spacing is not None else 1.0
    volume = np.asarray(results_cpu["Volume"], dtype=float) * voxel_volume
    surface_area = np.asarray(results_cpu["SurfaceArea"], dtype=float)
    num = (np.pi ** (1.0 / 3.0)) * np.power(6.0 * volume, 2.0 / 3.0)
    return np.where(surface_area > 0, num / np.where(surface_area > 0, surface_area, 1.0), 0.0)


def get_sizeshape_gpu(
    masks: np.ndarray,
    pixels: np.ndarray,
    calculate_advanced: bool = True,
    new_features: bool = True,
    spacing: tuple | None = None,
    use_gpu: bool | None = None,
    timing_label: str | None = None,
    timing_logs: bool = False,
    include_moments: bool = False,
) -> dict:
    """
    GPU-accelerated size and shape measurements.

    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask array
    pixels : numpy.ndarray
        Grayscale image
    calculate_advanced : bool
        Calculate advanced moment features
    new_features : bool
        Calculate additional features
    spacing : tuple, optional
        Voxel spacing for 3D
    use_gpu : bool, optional
        Force GPU (True) or CPU (False) mode. If None, auto-detect.
    timing_label : str, optional
        Context label for timing logs.
    timing_logs : bool, optional
        Emit detailed timing logs for internal stages.

    Returns
    -------
    dict
        Dictionary of size and shape measurements
    """
    timing_prefix = f" [{timing_label}]" if timing_label else ""

    def _log_timing(stage: str, started_at: float, extra: str = "") -> None:
        if timing_logs:
            suffix = f" {extra}" if extra else ""
            sys.stderr.write(
                f"[timing] CP{timing_prefix} sizeshape::{stage}: {time.perf_counter() - started_at:.4f}s{suffix}\n"
            )

    t_total = time.perf_counter()

    # Determine whether to use GPU
    requested_mode = use_gpu
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        # Fall back to CPU implementation
        t_stage = time.perf_counter()
        from cp_measure.core.measureobjectsizeshape import get_sizeshape

        results_cpu = get_sizeshape(masks, pixels, calculate_advanced, new_features, spacing)
        results_cpu = _normalize_cpu_fallback(
            results_cpu, spacing, is_3d=np.asarray(masks).ndim == 3, include_moments=include_moments
        )
        reason = "forced_cpu" if requested_mode is False else "gpu_unavailable"
        _log_timing("cpu_fallback", t_stage, f"reason={reason}")
        _log_timing("total", t_total)
        return results_cpu

    # GPU implementation
    t_stage = time.perf_counter()
    masks_gpu = to_gpu(masks)
    pixels_gpu = to_gpu(pixels)
    _log_timing("to_gpu", t_stage)

    t_stage = time.perf_counter()
    unique_labels = cp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    nobjects = len(unique_labels)
    _log_timing("unique_labels", t_stage)

    if nobjects == 0:
        _log_timing("total", t_total, "objects=0")
        return {}

    is_2d = masks_gpu.ndim == 2
    if not is_2d:
        t_stage = time.perf_counter()
        try:
            results_3d = _compute_sizeshape_3d_gpu(
                masks_gpu=masks_gpu,
                spacing=spacing,
                timing_logs=timing_logs,
                timing_prefix=timing_prefix,
                include_moments=include_moments,
                include_filled=new_features,
            )
            if not calculate_advanced:
                results_3d.pop(F_SOLIDITY, None)
            _log_timing("gpu_3d_path", t_stage, f"objects={nobjects}")
            _log_timing("total", t_total, f"objects={nobjects} ndim={masks_gpu.ndim}")
            return ensure_numpy(results_3d)
        except Exception as e:
            _log_timing("gpu_3d_error", t_stage, f"error={type(e).__name__}")
            # A destroyed CUDA context must still abort the process: the wrapper's own
            # check only sees the RuntimeError raised below.
            from bfs2.features.cp_measure_wrapper import _abort_if_fatal_cuda

            _abort_if_fatal_cuda(e, context="sizeshape_3d_gpu")
            # No silent per-timepoint CPU fallback: it was visible only in an opt-in
            # timing line, and it filled this timepoint's columns from cp_measure's CPU
            # implementation while every other timepoint came from the GPU one, so one
            # column silently mixed two implementations.
            raise RuntimeError(
                f"GPU 3D size/shape measurement failed ({type(e).__name__}: {e}). Free GPU memory "
                f"(lower feat_gpu_slots) and re-run, or set cp_use_gpu=False to measure every "
                f"timepoint with cp_measure's CPU implementation."
            ) from e

    results = {}

    # Compute radius statistics on GPU (major speedup)
    t_stage = time.perf_counter()
    max_radius, mean_radius, median_radius = _compute_radius_stats_gpu(masks_gpu, unique_labels)
    _log_timing("radius_stats_gpu", t_stage, f"objects={nobjects}")

    results[F_MAXIMUM_RADIUS] = to_cpu(max_radius)
    results[F_MEAN_RADIUS] = to_cpu(mean_radius)
    results[F_MEDIAN_RADIUS] = to_cpu(median_radius)

    # Use CPU for regionprops (complex operations)
    import skimage.measure

    t_stage = time.perf_counter()
    masks_cpu = to_cpu(masks_gpu)
    pixels_cpu = to_cpu(pixels_gpu)
    _log_timing("to_cpu_regionprops_inputs", t_stage)

    desired_properties = [
        "area",
        "area_bbox",
        "area_convex",
        "equivalent_diameter_area",
        "bbox",
        "centroid",
        "euler_number",
        "extent",
        "axis_major_length",
        "axis_minor_length",
    ]

    desired_properties += ["eccentricity", "orientation", "perimeter", "solidity"]
    if new_features:
        desired_properties += ["area_filled", "perimeter_crofton"]
    if calculate_advanced:
        desired_properties += [
            "inertia_tensor",
            "inertia_tensor_eigvals",
            "moments",
            "moments_hu",
            "moments_central",
            "moments_normalized",
        ]

    t_stage = time.perf_counter()
    props = skimage.measure.regionprops_table(masks_cpu, pixels_cpu, properties=desired_properties)
    _log_timing("regionprops_table", t_stage, f"properties={len(desired_properties)} objects={nobjects}")

    # Basic 2D properties
    results[F_AREA] = props["area"]
    results[F_PERIMETER] = props["perimeter"]
    results[F_ECCENTRICITY] = props["eccentricity"]
    results[F_ORIENTATION] = props["orientation"] * (180 / np.pi)
    results[F_SOLIDITY] = props["solidity"]
    results[F_BBOX_AREA] = props["area_bbox"]

    # Form factor and compactness
    formfactor = 4.0 * np.pi * props["area"] / props["perimeter"] ** 2
    denom = np.maximum(4.0 * np.pi * props["area"], 1)
    compactness = props["perimeter"] ** 2 / denom

    results[F_FORM_FACTOR] = formfactor
    results[F_COMPACTNESS] = compactness

    # Common properties
    results[F_CONVEX_AREA] = props["area_convex"]
    results[F_EQUIVALENT_DIAMETER] = props["equivalent_diameter_area"]
    results[F_MAJOR_AXIS_LENGTH] = props["axis_major_length"]
    results[F_MINOR_AXIS_LENGTH] = props["axis_minor_length"]
    results[F_EXTENT] = props["extent"]
    results[F_EULER_NUMBER] = props["euler_number"]

    # Centroid and bounding box (2D)
    results[F_CENTER_X] = props["centroid-1"]
    results[F_CENTER_Y] = props["centroid-0"]
    results[F_MIN_X] = props["bbox-1"]
    results[F_MAX_X] = props["bbox-3"]
    results[F_MIN_Y] = props["bbox-0"]
    results[F_MAX_Y] = props["bbox-2"]

    # New features
    if new_features:
        results[F_FILLED_AREA] = props.get("area_filled", np.zeros(nobjects))
        results["PerimeterCrofton"] = props.get("perimeter_crofton", np.zeros(nobjects))

    # Advanced moments (2D only for now)
    if calculate_advanced:
        for i in range(4):
            for j in range(4):
                if f"moments-{i}-{j}" in props:
                    results[f"SpatialMoment_{i}_{j}"] = props[f"moments-{i}-{j}"]
                if f"moments_central-{i}-{j}" in props:
                    results[f"CentralMoment_{i}_{j}"] = props[f"moments_central-{i}-{j}"]
                if f"moments_normalized-{i}-{j}" in props:
                    results[f"NormalizedMoment_{i}_{j}"] = props[f"moments_normalized-{i}-{j}"]

        for i in range(7):
            if f"moments_hu-{i}" in props:
                results[f"HuMoment_{i}"] = props[f"moments_hu-{i}"]

        for i in range(2):
            for j in range(2):
                if f"inertia_tensor-{i}-{j}" in props:
                    results[f"InertiaTensor_{i}_{j}"] = props[f"inertia_tensor-{i}-{j}"]

        for i in range(2):
            if f"inertia_tensor_eigvals-{i}" in props:
                results[f"InertiaTensorEigenvalues_{i}"] = props[f"inertia_tensor_eigvals-{i}"]

    _log_timing("total", t_total, f"objects={nobjects} ndim={masks_gpu.ndim}")
    return ensure_numpy(results)


def get_zernike_gpu(
    masks: np.ndarray,
    pixels: np.ndarray,
    zernike_numbers: int = ZERNIKE_N,
    use_gpu: bool | None = None,
    zernike_3d_mode: str = "projections",
) -> dict:
    """
    GPU-accelerated Zernike shape features with 3D support.

    For 3D masks, two modes are available:
    - "projections" (default): projects to XY/YZ/XZ planes and computes 2D
      Zernike on each (fast, matches ferret approach)
    - "full3d": computes true 3D Zernike moments using spherical Zernike
      basis functions (Canterakis 1999). More descriptive for 3D shape but
      computationally heavier.

    For 2D masks, the mode parameter is ignored (standard 2D Zernike).

    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask array (2D or 3D)
    pixels : numpy.ndarray
        Grayscale image (same shape as masks)
    zernike_numbers : int
        Maximum Zernike order
    use_gpu : bool, optional
        Force GPU (True) or CPU (False) mode
    zernike_3d_mode : str
        "projections" for 2D projections, "full3d" for true 3D Zernike moments.
        Only applies to 3D masks. Default: "projections".

    Returns
    -------
    dict
        Dictionary of Zernike features.
        2D: Zernike_{n}_{m} keys
        3D projections: Zernike_{n}_{m}_XY/YZ/XZ keys
        3D full: Zernike3D_{n}_{l}_{m} keys
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    is_3d = masks.ndim == 3

    # Full 3D Zernike path (GPU only — no CPU fallback for 3D moments)
    if is_3d and zernike_3d_mode == "full3d":
        if not use_gpu:
            raise ValueError("full3d Zernike mode requires GPU (use_gpu=True or GPU available)")
        masks_gpu = to_gpu(masks)
        unique_labels = cp.unique(masks_gpu)
        unique_labels = unique_labels[unique_labels > 0]
        if len(unique_labels) == 0:
            return {}
        result_matrix, zernike_indices = _compute_zernike_3d_gpu(masks_gpu, unique_labels, zernike_numbers)
        result_cpu = result_matrix.get()
        del masks_gpu, result_matrix, unique_labels
        cp.get_default_memory_pool().free_all_blocks()
        results: dict = {}
        for idx, (n, l_val, m) in enumerate(zernike_indices):
            results[f"Zernike3D_{n}_{l_val}_{m}"] = result_cpu[:, idx]
        return results

    # 2D projection path (default for 3D, only path for 2D)
    unique_labels_cpu: np.ndarray | None = None
    if is_3d and use_gpu:
        masks_gpu = to_gpu(masks)
        unique_labels = cp.unique(masks_gpu)
        unique_labels = unique_labels[unique_labels > 0]
        projections = [
            ("XY", to_cpu(cp.max(masks_gpu, axis=0))),
            ("YZ", to_cpu(cp.max(masks_gpu, axis=2))),
            ("XZ", to_cpu(cp.max(masks_gpu, axis=1))),
        ]
        del masks_gpu
    elif is_3d:
        unique_labels_cpu = np.unique(masks)
        unique_labels_cpu = unique_labels_cpu[unique_labels_cpu > 0]
        projections = [
            ("XY", np.max(masks, axis=0)),
            ("YZ", np.max(masks, axis=2)),
            ("XZ", np.max(masks, axis=1)),
        ]
    else:
        masks_2d = masks if isinstance(masks, np.ndarray) else to_cpu(masks)
        projections = [("XY", masks_2d)]

    # CPU fallback for 2D / projection mode
    if not use_gpu:
        from cp_measure.core.measureobjectsizeshape import get_zernike

        if not is_3d:
            return get_zernike(projections[0][1], pixels, zernike_numbers)
        results = {}
        if unique_labels_cpu is None:
            unique_labels_cpu = np.unique(masks)
            unique_labels_cpu = unique_labels_cpu[unique_labels_cpu > 0]
        for plane_name, proj in projections:
            plane_labels = np.unique(proj)
            plane_labels = plane_labels[plane_labels > 0]
            label_to_idx = {int(label): idx for idx, label in enumerate(unique_labels_cpu.tolist())}
            proj_relabeled = np.zeros_like(proj, dtype=np.int32)
            for relabeled_idx, label in enumerate(plane_labels.tolist(), start=1):
                proj_relabeled[proj == label] = relabeled_idx
            plane_results = get_zernike(
                proj_relabeled,
                np.max(pixels, axis={"XY": 0, "YZ": 2, "XZ": 1}[plane_name]),
                zernike_numbers,
            )
            for k, v in plane_results.items():
                aligned = np.zeros(len(unique_labels_cpu), dtype=np.asarray(v).dtype)
                for src_idx, label in enumerate(plane_labels.tolist()):
                    dst_idx = label_to_idx.get(int(label))
                    if dst_idx is not None and src_idx < len(v):
                        aligned[dst_idx] = v[src_idx]
                results[f"{k}_{plane_name}"] = aligned
        return results

    # GPU projection path
    if is_3d:
        unique_labels = unique_labels.astype(cp.int32, copy=False)
    else:
        masks_gpu = to_gpu(masks)
        unique_labels = cp.unique(masks_gpu)
        unique_labels = unique_labels[unique_labels > 0]
        del masks_gpu

    nobjects = len(unique_labels)
    if nobjects == 0:
        return {}

    results = {}
    for plane_name, proj in projections:
        proj_gpu = to_gpu(proj)
        result_matrix = _compute_zernike_for_projection(proj_gpu, unique_labels, zernike_numbers)
        result_cpu = result_matrix.get()
        del proj_gpu, result_matrix

        # zernike_nm, not zernike_indices: the full-3D branch above binds that
        # name to _compute_zernike_3d_gpu's (n, l, m) TRIPLES, while these are
        # (n, m) pairs. One name for both shapes is what made the unpack below
        # unverifiable.
        zernike_nm: list[tuple[int, int]] = []
        for n in range(zernike_numbers + 1):
            for m in range(n % 2, n + 1, 2):
                zernike_nm.append((n, m))

        suffix = f"_{plane_name}" if is_3d else ""
        for poly_idx, (n, m) in enumerate(zernike_nm):
            results[f"Zernike_{n}_{m}{suffix}"] = result_cpu[:, poly_idx]

    return results


def _compute_feret_for_projection(
    projection: np.ndarray,
    unique_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute min/max Feret diameters for a 2D label projection on CPU.

    Uses convex hull + rotating calipers for each object.

    Parameters
    ----------
    projection : numpy.ndarray
        2D labeled mask (projected from 3D)
    unique_labels : numpy.ndarray
        Array of unique label values (CPU)

    Returns
    -------
    tuple
        (min_feret, max_feret) arrays of shape (nobjects,)
    """
    from scipy.spatial import ConvexHull

    nobjects = len(unique_labels)
    min_feret = np.zeros(nobjects, dtype=np.float64)
    max_feret = np.zeros(nobjects, dtype=np.float64)

    # Every label's pixel coordinates from one stable sort of the foreground, in the
    # C order np.argwhere(projection == label) returned: that full-projection compare
    # per object was O(objects x pixels).
    flat = np.flatnonzero(projection)
    flat_labels = projection.ravel()[flat]
    order = np.argsort(flat_labels, kind="stable")
    flat, flat_labels = flat[order], flat_labels[order]
    all_coords = np.stack(np.unravel_index(flat, projection.shape), axis=1)
    first = np.searchsorted(flat_labels, unique_labels, side="left")
    last = np.searchsorted(flat_labels, unique_labels, side="right")

    for i, _label in enumerate(unique_labels):
        coords = all_coords[first[i] : last[i]]

        if len(coords) < 3:
            if len(coords) == 2:
                dist = np.linalg.norm(coords[0].astype(float) - coords[1].astype(float))
                min_feret[i] = dist
                max_feret[i] = dist
            elif len(coords) == 1:
                min_feret[i] = 1.0
                max_feret[i] = 1.0
            continue

        try:
            hull = ConvexHull(coords)
            hull_pts = coords[hull.vertices].astype(np.float64)
        except Exception:
            # Degenerate hull (collinear points)
            dists = np.sqrt(np.sum((coords[:, None] - coords[None, :]) ** 2, axis=2))
            max_feret[i] = np.max(dists)
            min_feret[i] = max_feret[i]
            continue

        # Rotating calipers for min/max Feret
        n = len(hull_pts)
        if n < 2:
            min_feret[i] = 1.0
            max_feret[i] = 1.0
            continue

        # Compute all edge-to-edge distances for max Feret
        dists = np.sqrt(np.sum((hull_pts[:, None] - hull_pts[None, :]) ** 2, axis=2))
        max_feret[i] = np.max(dists)

        # Compute min Feret as minimum width across all edge directions
        min_width = np.inf
        for j in range(n):
            # Edge vector
            edge = hull_pts[(j + 1) % n] - hull_pts[j]
            edge_len = np.linalg.norm(edge)
            if edge_len == 0:
                continue
            # Normal to edge
            normal = np.array([-edge[1], edge[0]]) / edge_len
            # Project all hull points onto normal
            projections = hull_pts @ normal
            width = np.max(projections) - np.min(projections)
            min_width = min(min_width, width)

        min_feret[i] = min_width if np.isfinite(min_width) else max_feret[i]

    return min_feret, max_feret


def get_ferret_gpu(
    masks: np.ndarray,
    pixels: np.ndarray,
    use_gpu: bool | None = None,
) -> dict:
    """
    GPU-accelerated Feret diameter measurements with 3D projection support.

    For 3D masks, projects to XY, YZ, and XZ planes and computes Feret
    diameters on each projection. For 2D masks, computes XY only.

    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask array (2D or 3D)
    pixels : numpy.ndarray
        Grayscale image
    use_gpu : bool, optional
        Force GPU (True) or CPU (False) mode

    Returns
    -------
    dict
        Dictionary with Feret diameter columns.
        2D: MinFeretDiameter_XY, MaxFeretDiameter_XY
        3D: MinFeretDiameter_XY/YZ/XZ, MaxFeretDiameter_XY/YZ/XZ
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    # Get unique labels
    if use_gpu:
        masks_gpu = to_gpu(masks)
        unique_labels_gpu = cp.unique(masks_gpu)
        unique_labels_gpu = unique_labels_gpu[unique_labels_gpu > 0]
        nobjects = len(unique_labels_gpu)

        if nobjects == 0:
            return {}

        unique_labels_cpu = to_cpu(unique_labels_gpu)
    else:
        unique_labels_cpu = np.unique(masks)
        unique_labels_cpu = unique_labels_cpu[unique_labels_cpu > 0]
        nobjects = len(unique_labels_cpu)

        if nobjects == 0:
            return {}

    is_3d = masks.ndim == 3
    results = {}

    if is_3d and use_gpu:
        # Project 3D mask to 2D for each plane using GPU max projection
        masks_gpu = to_gpu(masks)

        # XY projection: collapse Z axis (axis=0)
        proj_xy = to_cpu(cp.max(masks_gpu, axis=0))
        # YZ projection: collapse X axis (axis=2)
        proj_yz = to_cpu(cp.max(masks_gpu, axis=2))
        # XZ projection: collapse Y axis (axis=1)
        proj_xz = to_cpu(cp.max(masks_gpu, axis=1))

        projections = [("XY", proj_xy), ("YZ", proj_yz), ("XZ", proj_xz)]
    elif is_3d:
        # 3D without GPU - use numpy for projections
        proj_xy = np.max(masks, axis=0)
        proj_yz = np.max(masks, axis=2)
        proj_xz = np.max(masks, axis=1)
        projections = [("XY", proj_xy), ("YZ", proj_yz), ("XZ", proj_xz)]
    else:
        # 2D input: only XY
        masks_cpu = masks if isinstance(masks, np.ndarray) else to_cpu(masks)
        projections = [("XY", masks_cpu)]

    for plane_name, proj in projections:
        min_f, max_f = _compute_feret_for_projection(proj, unique_labels_cpu)
        results[f"MinFeretDiameter_{plane_name}"] = min_f
        results[f"MaxFeretDiameter_{plane_name}"] = max_f

    return results
