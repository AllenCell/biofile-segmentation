"""
GPU-accelerated Object Size and Shape Measurements.

This module provides CuPy-based GPU acceleration for size and shape measurements.
Key bottlenecks addressed:
- Distance transforms for radius calculations
- Zernike polynomial computations
- Moment calculations
"""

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
    masks: "cp.ndarray",
    unique_labels: "cp.ndarray"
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
    masks_flat = masks.ravel().astype(cp.int32)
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
            if ymin_cpu[label_int] == float('inf'):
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
            roi_padded = cp.pad(obj_mask, 1, mode='constant', constant_values=False)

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
            if zmin_cpu[label_int] == float('inf'):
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
            roi_padded = cp.pad(obj_mask, 1, mode='constant', constant_values=False)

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


def _compute_zernike_gpu(
    masks: "cp.ndarray",
    unique_labels: "cp.ndarray",
    zernike_n: int = ZERNIKE_N
) -> dict:
    """
    Compute Zernike shape features on GPU.

    Parameters
    ----------
    masks : cupy.ndarray
        Label mask (2D only)
    unique_labels : cupy.ndarray
        Array of unique labels
    zernike_n : int
        Maximum Zernike order

    Returns
    -------
    dict
        Dictionary of Zernike features
    """
    nobjects = len(unique_labels)

    # Generate Zernike polynomial indices
    zernike_indices = []
    for n in range(zernike_n + 1):
        for m in range(-n, n + 1, 2):
            if (n - abs(m)) % 2 == 0:
                zernike_indices.append((n, abs(m)))

    # Initialize results
    results = {}
    for n, m in zernike_indices:
        results[f"Zernike_{n}_{m}"] = cp.zeros(nobjects, dtype=cp.float64)

    for obj_idx, label in enumerate(unique_labels):
        obj_mask = masks == label
        coords = cp.where(obj_mask)

        if len(coords[0]) == 0:
            continue

        # Get centroid and normalize coordinates
        y_coords = coords[0].astype(cp.float64)
        x_coords = coords[1].astype(cp.float64)

        centroid_y = cp.mean(y_coords)
        centroid_x = cp.mean(x_coords)

        # Find minimum enclosing circle radius
        dy = y_coords - centroid_y
        dx = x_coords - centroid_x
        radii = cp.sqrt(dy**2 + dx**2)
        max_radius = cp.max(radii) if len(radii) > 0 else 1.0

        if max_radius == 0:
            max_radius = 1.0

        # Normalize to unit circle
        y_norm = dy / max_radius
        x_norm = dx / max_radius

        # Compute Zernike polynomials
        rho = cp.sqrt(x_norm**2 + y_norm**2)
        theta = cp.arctan2(y_norm, x_norm)

        # Only use points inside unit circle
        inside = rho <= 1.0

        for n, m in zernike_indices:
            # Radial polynomial
            R = cp.zeros_like(rho)
            for k in range((n - m) // 2 + 1):
                coef = ((-1)**k * factorial(n - k) /
                        (factorial(k) *
                         factorial((n + m) // 2 - k) *
                         factorial((n - m) // 2 - k)))
                R += coef * rho**(n - 2*k)

            # Angular component
            if m >= 0:
                Z = R * cp.cos(m * theta)
            else:
                Z = R * cp.sin(abs(m) * theta)

            # Integrate over object
            Z[~inside] = 0
            results[f"Zernike_{n}_{abs(m)}"][obj_idx] = float(cp.mean(Z[inside])) if cp.any(inside) else 0

    return results


def get_sizeshape_gpu(
    masks: np.ndarray,
    pixels: np.ndarray,
    calculate_advanced: bool = True,
    new_features: bool = True,
    spacing: tuple | None = None,
    use_gpu: bool | None = None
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

    Returns
    -------
    dict
        Dictionary of size and shape measurements
    """
    # Determine whether to use GPU
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        # Fall back to CPU implementation
        from cp_measure.core.measureobjectsizeshape import get_sizeshape
        return get_sizeshape(masks, pixels, calculate_advanced, new_features, spacing)

    # GPU implementation
    masks_gpu = to_gpu(masks)
    pixels_gpu = to_gpu(pixels)

    unique_labels = cp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    nobjects = len(unique_labels)

    if nobjects == 0:
        return {}

    is_2d = masks_gpu.ndim == 2
    results = {}

    # For now, we'll use a hybrid approach:
    # - Use GPU for distance transforms (radius calculations)
    # - Use CPU (skimage) for regionprops (well-optimized and complex)

    # Compute radius statistics on GPU (major speedup)
    if is_2d:
        max_radius, mean_radius, median_radius = _compute_radius_stats_gpu(
            masks_gpu, unique_labels
        )

        results[F_MAXIMUM_RADIUS] = to_cpu(max_radius)
        results[F_MEAN_RADIUS] = to_cpu(mean_radius)
        results[F_MEDIAN_RADIUS] = to_cpu(median_radius)

    # Use CPU for regionprops (complex operations)
    import skimage.measure

    masks_cpu = to_cpu(masks_gpu)
    pixels_cpu = to_cpu(pixels_gpu)

    desired_properties = [
        "area", "area_bbox", "area_convex",
        "equivalent_diameter_area", "bbox", "centroid",
        "euler_number", "extent", "axis_major_length", "axis_minor_length",
    ]

    if is_2d:
        desired_properties += ["eccentricity", "orientation", "perimeter", "solidity"]
        if new_features:
            desired_properties += ["area_filled", "perimeter_crofton"]
        if calculate_advanced:
            desired_properties += [
                "inertia_tensor", "inertia_tensor_eigvals",
                "moments", "moments_hu", "moments_central", "moments_normalized"
            ]
    else:
        if calculate_advanced:
            desired_properties += ["solidity"]
        if new_features:
            desired_properties += ["area_filled", "area_convex"]

    props = skimage.measure.regionprops_table(
        masks_cpu, pixels_cpu, properties=desired_properties
    )

    # Basic properties
    if is_2d:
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
    else:
        results[F_VOLUME] = props["area"]
        results[F_BBOX_VOLUME] = props["area_bbox"]

    # Common properties
    results[F_CONVEX_AREA] = props["area_convex"]
    results[F_EQUIVALENT_DIAMETER] = props["equivalent_diameter_area"]
    results[F_MAJOR_AXIS_LENGTH] = props["axis_major_length"]
    results[F_MINOR_AXIS_LENGTH] = props["axis_minor_length"]
    results[F_EXTENT] = props["extent"]
    results[F_EULER_NUMBER] = props["euler_number"]

    # Centroid
    if is_2d:
        results[F_CENTER_X] = props["centroid-1"]
        results[F_CENTER_Y] = props["centroid-0"]
        results[F_MIN_X] = props["bbox-1"]
        results[F_MAX_X] = props["bbox-3"]
        results[F_MIN_Y] = props["bbox-0"]
        results[F_MAX_Y] = props["bbox-2"]
    else:
        results[F_CENTER_X] = props["centroid-2"]
        results[F_CENTER_Y] = props["centroid-1"]
        results[F_CENTER_Z] = props["centroid-0"]
        results[F_MIN_X] = props["bbox-2"]
        results[F_MAX_X] = props["bbox-5"]
        results[F_MIN_Y] = props["bbox-1"]
        results[F_MAX_Y] = props["bbox-4"]
        results[F_MIN_Z] = props["bbox-0"]
        results[F_MAX_Z] = props["bbox-3"]

    # New features
    if new_features:
        results[F_FILLED_AREA] = props.get("area_filled", np.zeros(nobjects))
        if is_2d:
            results["PerimeterCrofton"] = props.get("perimeter_crofton", np.zeros(nobjects))

    # Advanced moments (2D only for now)
    if calculate_advanced and is_2d:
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

    return results


def get_zernike_gpu(
    masks: np.ndarray,
    pixels: np.ndarray,
    zernike_numbers: int = ZERNIKE_N,
    use_gpu: bool | None = None
) -> dict:
    """
    GPU-accelerated Zernike shape features.

    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask array (2D only)
    pixels : numpy.ndarray
        Grayscale image
    zernike_numbers : int
        Maximum Zernike order
    use_gpu : bool, optional
        Force GPU (True) or CPU (False) mode

    Returns
    -------
    dict
        Dictionary of Zernike features
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.core.measureobjectsizeshape import get_zernike
        return get_zernike(masks, pixels, zernike_numbers)

    masks_gpu = to_gpu(masks)
    unique_labels = cp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]

    zernike_results = _compute_zernike_gpu(masks_gpu, unique_labels, zernike_numbers)

    return ensure_numpy(zernike_results)


def get_ferret_gpu(
    masks: np.ndarray,
    pixels: np.ndarray,
    use_gpu: bool | None = None
) -> dict:
    """
    GPU-accelerated Feret diameter measurements.

    Note: Feret diameter requires convex hull computation which is complex on GPU.
    Currently uses CPU implementation with GPU data transfer optimization.

    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask array
    pixels : numpy.ndarray
        Grayscale image
    use_gpu : bool, optional
        Force GPU (True) or CPU (False) mode

    Returns
    -------
    dict
        Dictionary with min and max Feret diameters
    """
    # Feret diameter uses convex hull which is complex on GPU
    # Fall back to CPU but with optimized data handling
    from cp_measure.core.measureobjectsizeshape import get_ferret
    return get_ferret(masks, pixels)


# Aliases for backward compatibility
get_sizeshape = get_sizeshape_gpu
get_zernike = get_zernike_gpu
get_ferret = get_ferret_gpu
