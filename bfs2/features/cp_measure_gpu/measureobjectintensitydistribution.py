"""
GPU-accelerated Object Intensity Distribution Measurements.

This module provides CuPy-based GPU acceleration for:
- Radial distribution of intensity
- Radial Zernike features
"""

import numpy as np

from .backend import (
    GPU_AVAILABLE,
    ensure_numpy,
    to_cpu,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage

# Import constants from original module
from cp_measure.core.measureobjectintensitydistribution import (
    M_CATEGORY,
    MF_FRAC_AT_D,
    MF_MEAN_FRAC,
    MF_RADIAL_CV,
    OF_FRAC_AT_D,
    OF_MEAN_FRAC,
    OF_RADIAL_CV,
)


def _require_2d(labels: np.ndarray, feature: str) -> None:
    """Reject non-2D input for the 2D-only radial measurements.

    N07/N08: both radial measurements are defined on a single plane. The GPU
    Zernike implementation used to read ``coords[0]``/``coords[1]`` as y/x, so
    on a ``(Z, Y, X)`` volume it silently substituted Z for y and Y for x and
    dropped X entirely -- wrong numbers, no error. The radial-distribution
    implementation builds a 2-axis ``mgrid`` and always died with a bare
    ``IndexError`` that the caller logged as "measurement failed".

    Upstream ``cp_measure`` does not support 3D here either: measured against the
    installed build, ``get_radial_zernikes`` and ``get_radial_distribution`` both
    return an empty dict on a ``(Z, Y, X)`` mask. There is therefore no reference
    implementation a 3D result could be matched against, and no answer to fall
    back to -- so fail loudly and say what to do instead, rather than returning
    columns nobody can validate or silently emitting none.
    """
    if labels.ndim != 2:
        raise NotImplementedError(
            f"{feature} is a 2D-only measurement but got a {labels.ndim}D mask of shape "
            f"{labels.shape}. cp_measure has no 3D definition for it. Either disable this "
            f"feature for 3D data, or call it per Z-plane (e.g. labels[z], pixels[z])."
        )


def _distance_to_edge_gpu(labels: "cp.ndarray") -> "cp.ndarray":
    """
    Compute distance to edge for each pixel within labeled regions.

    Parameters
    ----------
    labels : cupy.ndarray
        Labeled regions

    Returns
    -------
    cupy.ndarray
        Distance to nearest edge
    """
    # Create binary mask
    binary = labels > 0

    # Distance transform from background
    d_to_edge = cp_ndimage.distance_transform_edt(binary)

    return d_to_edge


def _find_centers_gpu(labels: "cp.ndarray", d_to_edge: "cp.ndarray", unique_labels: "cp.ndarray"):
    """
    Find the center (farthest from edge) for each labeled region.

    Parameters
    ----------
    labels : cupy.ndarray
        Labeled regions
    d_to_edge : cupy.ndarray
        Distance to edge array
    unique_labels : cupy.ndarray
        Unique label values

    Returns
    -------
    tuple
        (i_centers, j_centers) coordinate arrays
    """
    nobjects = len(unique_labels)
    i_centers = cp.zeros(nobjects, dtype=cp.int32)
    j_centers = cp.zeros(nobjects, dtype=cp.int32)

    for idx, label in enumerate(unique_labels):
        mask = labels == label
        if not cp.any(mask):
            continue

        # Find maximum distance within this label
        masked_dist = d_to_edge.copy()
        masked_dist[~mask] = -1

        max_idx = cp.argmax(masked_dist)
        i_centers[idx] = max_idx // labels.shape[1]
        j_centers[idx] = max_idx % labels.shape[1]

    return i_centers, j_centers


def get_radial_distribution_gpu(
    labels: np.ndarray,
    pixels: np.ndarray,
    scaled: bool = True,
    bin_count: int = 4,
    maximum_radius: int = 100,
    use_gpu: bool | None = None,
) -> dict[str, np.ndarray]:
    """
    GPU-accelerated radial distribution measurements.

    Parameters
    ----------
    labels : numpy.ndarray
        Labeled regions
    pixels : numpy.ndarray
        Intensity image
    scaled : bool
        Whether to scale bins by object size
    bin_count : int
        Number of radial bins
    maximum_radius : int
        Maximum radius for unscaled bins
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary of radial distribution measurements
    """
    _require_2d(labels, "radial_distribution")

    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.core.measureobjectintensitydistribution import get_radial_distribution

        return get_radial_distribution(labels, pixels, scaled, bin_count, maximum_radius)

    # GPU implementation
    if labels.dtype == bool:
        labels = labels.astype(np.int32)

    labels_gpu = to_gpu(labels)
    pixels_gpu = to_gpu(pixels)

    unique_labels = cp.unique(labels_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    nobjects = len(unique_labels)

    if nobjects == 0:
        return {}

    # Compute distance to edge
    d_to_edge = _distance_to_edge_gpu(labels_gpu)

    # Find centers (farthest from edge)
    i_centers, j_centers = _find_centers_gpu(labels_gpu, d_to_edge, unique_labels)

    # Create coordinate grids
    i_grid, j_grid = cp.mgrid[0 : labels_gpu.shape[0], 0 : labels_gpu.shape[1]]

    # Initialize arrays for distance from center
    d_from_center = cp.zeros_like(labels_gpu, dtype=cp.float64)

    # Compute distance from center for each pixel
    for idx, label in enumerate(unique_labels):
        mask = labels_gpu == label
        if not cp.any(mask):
            continue

        di = i_grid[mask] - i_centers[idx]
        dj = j_grid[mask] - j_centers[idx]
        d_from_center[mask] = cp.sqrt(di.astype(cp.float64) ** 2 + dj.astype(cp.float64) ** 2)

    # Compute normalized distance
    good_mask = labels_gpu > 0
    normalized_distance = cp.zeros_like(labels_gpu, dtype=cp.float64)

    if scaled:
        total_distance = d_from_center + d_to_edge
        normalized_distance[good_mask] = d_from_center[good_mask] / (total_distance[good_mask] + 0.001)
    else:
        normalized_distance[good_mask] = d_from_center[good_mask] / maximum_radius

    # Compute bin indices
    bin_indexes = (normalized_distance * bin_count).astype(cp.int32)
    bin_indexes[bin_indexes > bin_count] = bin_count

    # Initialize result arrays
    fraction_at_distance = cp.zeros((nobjects, bin_count + 1), dtype=cp.float64)
    mean_pixel_fraction = cp.zeros((nobjects, bin_count + 1), dtype=cp.float64)
    radial_cv = cp.zeros((nobjects, bin_count + 1), dtype=cp.float64)

    # Compute histograms for each object
    for obj_idx, label in enumerate(unique_labels):
        obj_mask = labels_gpu == label
        if not cp.any(obj_mask):
            continue

        obj_pixels = pixels_gpu[obj_mask]
        obj_bins = bin_indexes[obj_mask]

        total_intensity = cp.sum(obj_pixels)
        total_pixels = len(obj_pixels)

        for b in range(bin_count + 1):
            bin_mask = obj_bins == b
            if not cp.any(bin_mask):
                continue

            bin_intensity = cp.sum(obj_pixels[bin_mask])
            bin_pixels = cp.sum(bin_mask)

            fraction_at_distance[obj_idx, b] = bin_intensity / total_intensity if total_intensity > 0 else 0
            fraction_at_bin = bin_pixels / total_pixels if total_pixels > 0 else 0
            mean_pixel_fraction[obj_idx, b] = fraction_at_distance[obj_idx, b] / (fraction_at_bin + 1e-10)

            # Radial CV (coefficient of variation across 8 wedges)
            # Simplified implementation
            if bin_pixels > 0:
                bin_values = obj_pixels[bin_mask]
                if len(bin_values) > 1:
                    radial_cv[obj_idx, b] = float(cp.std(bin_values) / (cp.mean(bin_values) + 1e-10))

    # Build result dictionary
    results = {}
    n_bins = bin_count + (0 if scaled else 1)

    for b in range(n_bins):
        if b == bin_count:
            # Overflow bin
            results[OF_FRAC_AT_D] = to_cpu(fraction_at_distance[:, b])
            results[OF_MEAN_FRAC] = to_cpu(mean_pixel_fraction[:, b])
            results[OF_RADIAL_CV] = to_cpu(radial_cv[:, b])
        else:
            results[MF_FRAC_AT_D % (b + 1, bin_count)] = to_cpu(fraction_at_distance[:, b])
            results[MF_MEAN_FRAC % (b + 1, bin_count)] = to_cpu(mean_pixel_fraction[:, b])
            results[MF_RADIAL_CV % (b + 1, bin_count)] = to_cpu(radial_cv[:, b])

    return results


def get_radial_zernikes_gpu(
    labels: np.ndarray, pixels: np.ndarray, zernike_degree: int = 9, use_gpu: bool | None = None
) -> dict[str, np.ndarray]:
    """
    GPU-accelerated radial Zernike features.

    Parameters
    ----------
    labels : numpy.ndarray
        Labeled regions
    pixels : numpy.ndarray
        Intensity image
    zernike_degree : int
        Maximum Zernike degree
    use_gpu : bool, optional
        Force GPU mode

    Returns
    -------
    dict
        Dictionary of Zernike magnitude and phase measurements
    """
    _require_2d(labels, "radial_zernikes")

    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.core.measureobjectintensitydistribution import get_radial_zernikes

        return get_radial_zernikes(labels, pixels, zernike_degree)

    labels_gpu = to_gpu(labels)
    pixels_gpu = to_gpu(pixels)

    unique_labels = cp.unique(labels_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    nobjects = len(unique_labels)

    if nobjects == 0:
        return {}

    # Generate Zernike indices
    zernike_indices = []
    for n in range(zernike_degree + 1):
        for m in range(-n, n + 1, 2):
            if (n - abs(m)) % 2 == 0:
                zernike_indices.append((n, abs(m)))

    # Initialize results
    results = {}
    for n, m in zernike_indices:
        results[f"{M_CATEGORY}_ZernikeMagnitude_{n}_{m}"] = cp.zeros(nobjects, dtype=cp.float64)
        results[f"{M_CATEGORY}_ZernikePhase_{n}_{m}"] = cp.zeros(nobjects, dtype=cp.float64)

    for obj_idx, label in enumerate(unique_labels):
        obj_mask = labels_gpu == label
        coords = cp.where(obj_mask)

        if len(coords[0]) == 0:
            continue

        y_coords = coords[0].astype(cp.float64)
        x_coords = coords[1].astype(cp.float64)
        obj_pixels = pixels_gpu[obj_mask]

        # Find center and normalize
        centroid_y = cp.mean(y_coords)
        centroid_x = cp.mean(x_coords)

        dy = y_coords - centroid_y
        dx = x_coords - centroid_x
        radii = cp.sqrt(dy**2 + dx**2)
        max_radius = cp.max(radii) if len(radii) > 0 else 1.0

        if max_radius == 0:
            max_radius = 1.0

        y_norm = dy / max_radius
        x_norm = dx / max_radius
        rho = cp.sqrt(x_norm**2 + y_norm**2)
        theta = cp.arctan2(y_norm, x_norm)

        inside = rho <= 1.0
        area = cp.sum(inside)

        if area == 0:
            continue

        for n, m in zernike_indices:
            # Radial polynomial (simplified)
            R = cp.zeros_like(rho)
            for k in range((n - m) // 2 + 1):
                # Factorial computation
                def factorial(x):
                    result = 1
                    for i in range(2, x + 1):
                        result *= i
                    return result

                coef = (
                    (-1) ** k
                    * factorial(n - k)
                    / (factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k))
                )
                R += coef * rho ** (n - 2 * k)

            # Complex Zernike
            Z_real = R * cp.cos(m * theta)
            Z_imag = R * cp.sin(m * theta)

            # Weight by intensity
            vr = cp.sum(obj_pixels[inside] * Z_real[inside])
            vi = cp.sum(obj_pixels[inside] * Z_imag[inside])

            magnitude = cp.sqrt(vr**2 + vi**2) / area
            phase = cp.arctan2(vr, vi)

            results[f"{M_CATEGORY}_ZernikeMagnitude_{n}_{m}"][obj_idx] = magnitude
            results[f"{M_CATEGORY}_ZernikePhase_{n}_{m}"][obj_idx] = phase

    return ensure_numpy(results)
