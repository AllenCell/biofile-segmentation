"""
GPU-accelerated Object Intensity Measurements.

This module provides CuPy-based GPU acceleration for intensity measurements.
All functions gracefully fall back to CPU implementations when GPU is unavailable.
"""

import numpy as np

from .backend import (
    GPU_AVAILABLE,
    ensure_numpy,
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
    values: "cp.ndarray",
    labels: "cp.ndarray",
    unique_labels: "cp.ndarray",
    fractions: list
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
                    results[f][i] = (
                        sorted_values[lower_idx] * (1 - frac) +
                        sorted_values[upper_idx] * frac
                    )

    return results


def get_intensity_gpu(
    masks: np.ndarray,
    pixels: np.ndarray,
    use_gpu: bool | None = None
) -> dict:
    """
    GPU-accelerated intensity measurements.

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

    # GPU implementation
    masks_gpu = to_gpu(masks)
    pixels_gpu = to_gpu(pixels)

    # Handle 2D vs 3D
    is_2d = pixels_gpu.ndim == 2
    if is_2d:
        pixels_gpu = pixels_gpu.reshape(1, *pixels_gpu.shape)
        masks_gpu = masks_gpu.reshape(1, *masks_gpu.shape)

    unique_labels = cp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    nobjects = len(unique_labels)

    if nobjects == 0:
        # Return empty arrays
        return _empty_intensity_result()

    # Initialize result arrays
    integrated_intensity = cp.zeros(nobjects)
    mean_intensity = cp.zeros(nobjects)
    std_intensity = cp.zeros(nobjects)
    min_intensity = cp.zeros(nobjects)
    max_intensity = cp.zeros(nobjects)
    integrated_intensity_edge = cp.zeros(nobjects)
    mean_intensity_edge = cp.zeros(nobjects)
    std_intensity_edge = cp.zeros(nobjects)
    min_intensity_edge = cp.zeros(nobjects)
    max_intensity_edge = cp.zeros(nobjects)
    mass_displacement = cp.zeros(nobjects)
    lower_quartile_intensity = cp.zeros(nobjects)
    median_intensity = cp.zeros(nobjects)
    mad_intensity = cp.zeros(nobjects)
    upper_quartile_intensity = cp.zeros(nobjects)
    cmi_x = cp.zeros(nobjects)
    cmi_y = cp.zeros(nobjects)
    cmi_z = cp.zeros(nobjects)
    max_x = cp.zeros(nobjects)
    max_y = cp.zeros(nobjects)
    max_z = cp.zeros(nobjects)

    # Create valid mask (non-NaN, non-Inf)
    valid_mask = cp.isfinite(pixels_gpu) & (masks_gpu > 0)

    # Create coordinate grids
    mesh_z, mesh_y, mesh_x = cp.mgrid[
        0:pixels_gpu.shape[0],
        0:pixels_gpu.shape[1],
        0:pixels_gpu.shape[2]
    ]

    # Find boundaries for edge measurements
    boundaries = _find_boundaries_gpu(masks_gpu)

    # Process each label
    for i, label in enumerate(unique_labels):
        label_mask = (masks_gpu == label) & valid_mask
        edge_mask = boundaries & (masks_gpu == label)

        if not cp.any(label_mask):
            continue

        label_pixels = pixels_gpu[label_mask]
        n_pixels = len(label_pixels)

        # Basic intensity statistics
        integrated_intensity[i] = cp.sum(label_pixels)
        mean_intensity[i] = integrated_intensity[i] / n_pixels
        std_intensity[i] = cp.std(label_pixels)
        min_intensity[i] = cp.min(label_pixels)
        max_intensity[i] = cp.max(label_pixels)

        # Edge statistics
        if cp.any(edge_mask):
            edge_pixels = pixels_gpu[edge_mask]
            n_edge = len(edge_pixels)
            integrated_intensity_edge[i] = cp.sum(edge_pixels)
            mean_intensity_edge[i] = integrated_intensity_edge[i] / n_edge
            std_intensity_edge[i] = cp.std(edge_pixels)
            min_intensity_edge[i] = cp.min(edge_pixels)
            max_intensity_edge[i] = cp.max(edge_pixels)

        # Center of mass (intensity-weighted)
        label_x = mesh_x[label_mask]
        label_y = mesh_y[label_mask]
        label_z = mesh_z[label_mask]

        total_intensity = integrated_intensity[i]
        if total_intensity > 0:
            cmi_x[i] = cp.sum(label_x * label_pixels) / total_intensity
            cmi_y[i] = cp.sum(label_y * label_pixels) / total_intensity
            cmi_z[i] = cp.sum(label_z * label_pixels) / total_intensity

        # Geometric center
        cm_x = cp.mean(label_x)
        cm_y = cp.mean(label_y)
        cm_z = cp.mean(label_z)

        # Mass displacement
        mass_displacement[i] = cp.sqrt(
            (cm_x - cmi_x[i])**2 + (cm_y - cmi_y[i])**2 + (cm_z - cmi_z[i])**2
        )

        # Maximum intensity position
        max_idx = cp.argmax(label_pixels)
        max_x[i] = label_x[max_idx]
        max_y[i] = label_y[max_idx]
        max_z[i] = label_z[max_idx]

        # Quartiles
        sorted_pixels = cp.sort(label_pixels)
        n = len(sorted_pixels)

        for frac, dest in [
            (0.25, lower_quartile_intensity),
            (0.50, median_intensity),
            (0.75, upper_quartile_intensity)
        ]:
            idx = frac * (n - 1)
            lower_idx = int(idx)
            upper_idx = min(lower_idx + 1, n - 1)
            weight = idx - lower_idx
            dest[i] = sorted_pixels[lower_idx] * (1 - weight) + sorted_pixels[upper_idx] * weight

        # MAD (Median Absolute Deviation)
        mad_values = cp.abs(label_pixels - median_intensity[i])
        mad_sorted = cp.sort(mad_values)
        mid_idx = n // 2
        mad_intensity[i] = mad_sorted[mid_idx]

    # Build result dictionary and convert to numpy
    result = {
        f"{INTENSITY}_{INTEGRATED_INTENSITY}": integrated_intensity,
        f"{INTENSITY}_{MEAN_INTENSITY}": mean_intensity,
        f"{INTENSITY}_{STD_INTENSITY}": std_intensity,
        f"{INTENSITY}_{MIN_INTENSITY}": min_intensity,
        f"{INTENSITY}_{MAX_INTENSITY}": max_intensity,
        f"{INTENSITY}_{INTEGRATED_INTENSITY_EDGE}": integrated_intensity_edge,
        f"{INTENSITY}_{MEAN_INTENSITY_EDGE}": mean_intensity_edge,
        f"{INTENSITY}_{STD_INTENSITY_EDGE}": std_intensity_edge,
        f"{INTENSITY}_{MIN_INTENSITY_EDGE}": min_intensity_edge,
        f"{INTENSITY}_{MAX_INTENSITY_EDGE}": max_intensity_edge,
        f"{INTENSITY}_{MASS_DISPLACEMENT}": mass_displacement,
        f"{INTENSITY}_{LOWER_QUARTILE_INTENSITY}": lower_quartile_intensity,
        f"{INTENSITY}_{MEDIAN_INTENSITY}": median_intensity,
        f"{INTENSITY}_{MAD_INTENSITY}": mad_intensity,
        f"{INTENSITY}_{UPPER_QUARTILE_INTENSITY}": upper_quartile_intensity,
        f"{C_LOCATION}_{LOC_CMI_X}": cmi_x,
        f"{C_LOCATION}_{LOC_CMI_Y}": cmi_y,
        f"{C_LOCATION}_{LOC_CMI_Z}": cmi_z,
        f"{C_LOCATION}_{LOC_MAX_X}": max_x,
        f"{C_LOCATION}_{LOC_MAX_Y}": max_y,
        f"{C_LOCATION}_{LOC_MAX_Z}": max_z,
    }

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
