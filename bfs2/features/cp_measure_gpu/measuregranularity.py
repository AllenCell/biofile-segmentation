"""
GPU-accelerated Granularity Measurements.

This module provides CuPy-based GPU acceleration for granularity/texture measurements.
Key speedups from:
- GPU morphological operations (erosion, dilation, reconstruction)
- Batched per-object processing
"""


import numpy as np

from .backend import (
    GPU_AVAILABLE,
    to_cpu,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage


def _morphological_reconstruction_gpu(
    marker: "cp.ndarray",
    mask: "cp.ndarray",
    footprint: "cp.ndarray",
    max_iterations: int = 1000
) -> "cp.ndarray":
    """
    GPU-accelerated morphological reconstruction by dilation.

    Parameters
    ----------
    marker : cupy.ndarray
        Starting image (eroded)
    mask : cupy.ndarray
        Original image (constraint)
    footprint : cupy.ndarray
        Structuring element
    max_iterations : int
        Maximum iterations for convergence

    Returns
    -------
    cupy.ndarray
        Reconstructed image
    """
    result = marker.copy()

    for _ in range(max_iterations):
        prev = result.copy()

        # Dilate
        dilated = cp_ndimage.grey_dilation(result, footprint=footprint)

        # Take minimum with mask (constraint)
        result = cp.minimum(dilated, mask)

        # Check convergence
        if cp.allclose(result, prev):
            break

    return result


def _grey_erosion_gpu(
    image: "cp.ndarray",
    footprint: "cp.ndarray"
) -> "cp.ndarray":
    """GPU-accelerated grey erosion."""
    return cp_ndimage.grey_erosion(image, footprint=footprint)


def _grey_dilation_gpu(
    image: "cp.ndarray",
    footprint: "cp.ndarray"
) -> "cp.ndarray":
    """GPU-accelerated grey dilation."""
    return cp_ndimage.grey_dilation(image, footprint=footprint)


def _grey_opening_gpu(
    image: "cp.ndarray",
    footprint: "cp.ndarray"
) -> "cp.ndarray":
    """GPU-accelerated grey opening (erosion followed by dilation)."""
    eroded = cp_ndimage.grey_erosion(image, footprint=footprint)
    return cp_ndimage.grey_dilation(eroded, footprint=footprint)


def get_granularity_gpu(
    mask: np.ndarray,
    pixels: np.ndarray,
    subsample_size: float = 0.25,
    image_sample_size: float = 0.25,
    element_size: int = 10,
    granular_spectrum_length: int = 16,
    use_gpu: bool | None = None
) -> dict[str, np.ndarray]:
    """
    GPU-accelerated granularity measurements.

    Parameters
    ----------
    mask : numpy.ndarray
        Labeled mask array
    pixels : numpy.ndarray
        Grayscale image
    subsample_size : float
        Subsampling factor (not currently used)
    image_sample_size : float
        Subsampling for background removal
    element_size : int
        Radius of structuring element
    granular_spectrum_length : int
        Number of granularity measurements
    use_gpu : bool, optional
        Force GPU (True) or CPU (False) mode

    Returns
    -------
    dict
        Dictionary of granularity measurements
    """
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        from cp_measure.core.measuregranularity import get_granularity
        return get_granularity(mask, pixels, subsample_size, image_sample_size,
                               element_size, granular_spectrum_length)

    # GPU implementation
    mask_gpu = to_gpu(mask.copy())
    pixels_gpu = to_gpu(pixels.copy())

    is_2d = pixels_gpu.ndim == 2

    # Create structuring element
    if is_2d:
        # Disk structuring element
        y, x = cp.ogrid[-element_size:element_size+1, -element_size:element_size+1]
        footprint_bg = (x*x + y*y <= element_size*element_size).astype(cp.bool_)

        y1, x1 = cp.ogrid[-1:2, -1:2]
        footprint_small = (x1*x1 + y1*y1 <= 1).astype(cp.bool_)
    else:
        # Ball structuring element
        z, y, x = cp.ogrid[-element_size:element_size+1,
                           -element_size:element_size+1,
                           -element_size:element_size+1]
        footprint_bg = (x*x + y*y + z*z <= element_size*element_size).astype(cp.bool_)

        z1, y1, x1 = cp.ogrid[-1:2, -1:2, -1:2]
        footprint_small = (x1*x1 + y1*y1 + z1*z1 <= 1).astype(cp.bool_)

    # Background removal using opening
    back_pixels_mask = cp.zeros_like(pixels_gpu)
    back_pixels_mask[mask_gpu > 0] = pixels_gpu[mask_gpu > 0]

    # Opening = erosion + dilation
    back_pixels = _grey_erosion_gpu(back_pixels_mask, footprint_bg)
    back_pixels_mask = cp.zeros_like(back_pixels)
    back_pixels_mask[mask_gpu > 0] = back_pixels[mask_gpu > 0]
    back_pixels = _grey_dilation_gpu(back_pixels_mask, footprint_bg)

    # Subtract background
    pixels_gpu = pixels_gpu - back_pixels
    pixels_gpu[pixels_gpu < 0] = 0

    # Get unique labels
    unique_labels = cp.unique(mask_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    nobjects = len(unique_labels)

    if nobjects == 0:
        return {}

    # Compute starting mean for each label
    label_range = cp.arange(1, cp.max(mask_gpu) + 1)

    # Compute per-label means using labeled statistics
    start_mean = cp.zeros(len(label_range), dtype=cp.float64)
    for i, label in enumerate(label_range):
        label_mask = mask_gpu == label
        if cp.any(label_mask):
            start_mean[i] = cp.mean(pixels_gpu[label_mask])

    start_mean = cp.maximum(start_mean, cp.finfo(cp.float64).eps)
    current_mean = start_mean.copy()

    # Iterative erosion and reconstruction
    ero = pixels_gpu.copy()
    results = {}

    for granularity_id in range(1, granular_spectrum_length + 1):
        # Erosion
        ero = _grey_erosion_gpu(ero, footprint_small)

        # Reconstruction
        rec = _morphological_reconstruction_gpu(ero, pixels_gpu, footprint_small)

        # Compute new means for each label
        new_mean = cp.zeros(len(label_range), dtype=cp.float64)
        for i, label in enumerate(label_range):
            label_mask = mask_gpu == label
            if cp.any(label_mask):
                new_mean[i] = cp.mean(rec[label_mask])

        # Granularity spectrum
        gss = (current_mean - new_mean) * 100 / start_mean

        results[f"Granularity_{granularity_id}"] = to_cpu(gss)

        # Update current_mean for next iteration
        current_mean = new_mean

    return results


# Alias for backward compatibility
get_granularity = get_granularity_gpu
