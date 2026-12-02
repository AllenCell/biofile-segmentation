"""
GPU-accelerated Granularity Measurements.

This module provides CuPy-based GPU acceleration for granularity/texture measurements.
Key speedups from:
- GPU morphological operations (erosion, dilation, reconstruction)
- Batched per-object processing

The image is subsampled exactly as cp_measure's ``get_granularity`` does it
(``subsample_size``, then ``image_sample_size`` for the background), and the
per-object means are taken at the original scale. Three things still differ
from cp_measure: the background opening only sees object voxels, the starting
mean is taken from the background-subtracted image, and reconstruction stops
when an iteration changes nothing within ``allclose``.
"""

import numpy as np

from .backend import (
    GPU_AVAILABLE,
    get_array_module_from_array,
    get_scipy_module,
    to_cpu,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp

# Original-scale voxels restored per map_coordinates call when taking the
# per-object means: bounds the coordinate grid (ndim x 8 bytes per voxel).
_RESTORE_SLAB_VOXELS = 1 << 22


def _morphological_reconstruction_gpu(
    marker: "cp.ndarray", mask: "cp.ndarray", footprint: "cp.ndarray", max_iterations: int = 1000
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
    xp = get_array_module_from_array(marker)
    ndi, _ = get_scipy_module(marker)
    result = marker.copy()

    for _ in range(max_iterations):
        prev = result.copy()

        # Dilate
        dilated = ndi.grey_dilation(result, footprint=footprint)

        # Take minimum with mask (constraint)
        result = xp.minimum(dilated, mask)

        # Check convergence
        if xp.allclose(result, prev):
            break

    return result


def _grey_erosion_gpu(image: "cp.ndarray", footprint: "cp.ndarray") -> "cp.ndarray":
    """GPU-accelerated grey erosion."""
    return get_scipy_module(image)[0].grey_erosion(image, footprint=footprint)


def _grey_dilation_gpu(image: "cp.ndarray", footprint: "cp.ndarray") -> "cp.ndarray":
    """GPU-accelerated grey dilation."""
    return get_scipy_module(image)[0].grey_dilation(image, footprint=footprint)


def _sample_grid(xp, shape, divisor: float):
    """cp_measure's sampling grid: ``mgrid[0:shape].astype(float) / divisor``.

    ``shape`` may hold floats (cp_measure's background shape); mgrid then
    rounds each stop up, exactly as NumPy does for cp_measure.
    """
    return xp.mgrid[tuple(slice(0, n) for n in shape)].astype(float) / divisor


def _restore_grid(xp, start: int, stop: int, shape, scales):
    """Rows ``start:stop`` of ``mgrid[0:shape].astype(float)``, each axis times its scale."""
    grid = xp.mgrid[(slice(start, stop), *(slice(0, n) for n in shape[1:]))].astype(float)
    for axis, scale in enumerate(scales):
        grid[axis] *= scale
    return grid


def get_granularity_gpu(
    mask: np.ndarray,
    pixels: np.ndarray,
    subsample_size: float = 0.25,
    image_sample_size: float = 0.25,
    element_size: int = 10,
    granular_spectrum_length: int = 16,
    use_gpu: bool | None = None,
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
        Subsampling factor for the granular spectrum (cp_measure's); 1 keeps
        the full resolution
    image_sample_size : float
        Further subsampling for the background estimate (cp_measure's)
    element_size : int
        Radius of the background structuring element, in subsampled voxels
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

        return get_granularity(mask, pixels, subsample_size, image_sample_size, element_size, granular_spectrum_length)

    # GPU implementation — avoid full-volume copies; to_gpu owns the upload.
    mask_gpu = to_gpu(mask)
    pixels_gpu = to_gpu(pixels)
    if pixels_gpu.ndim == 3 and pixels_gpu.shape[0] == 1:
        # A 2-D image stored as one plane: measure it as 2-D, as cp_measure measures
        # a 2-D image (given the plane as 3-D, cp_measure returns NaN for every object).
        mask_gpu = mask_gpu[0]
        pixels_gpu = pixels_gpu[0]
    xp = get_array_module_from_array(pixels_gpu)
    ndi, _ = get_scipy_module(pixels_gpu)

    is_2d = pixels_gpu.ndim == 2

    unique_labels = xp.unique(mask_gpu)
    nobjects = int((unique_labels > 0).sum())
    if nobjects == 0:
        return {}
    max_label = int(xp.max(mask_gpu))

    # --- Subsample image and mask (cp_measure) ---
    orig_shape = np.array(pixels_gpu.shape)
    new_shape = (orig_shape * subsample_size).astype(int) if subsample_size < 1 else orig_shape.copy()
    if (new_shape < 2).any():
        # cp_measure: bilinear interpolation needs 2 samples per axis.
        return {f"Granularity_{i}": np.full(max_label, np.nan) for i in range(1, granular_spectrum_length + 1)}
    if subsample_size < 1:
        grid = _sample_grid(xp, new_shape, subsample_size)
        pixels_gpu = ndi.map_coordinates(pixels_gpu, grid, order=1)
        mask_sub = ndi.map_coordinates(mask_gpu, grid, order=0).astype(mask_gpu.dtype)
        del grid
    else:
        pixels_gpu = pixels_gpu.copy()
        mask_sub = mask_gpu

    # Create structuring element
    if is_2d:
        # Disk structuring element
        y, x = xp.ogrid[-element_size : element_size + 1, -element_size : element_size + 1]
        footprint_bg = (x * x + y * y <= element_size * element_size).astype(xp.bool_)

        y1, x1 = xp.ogrid[-1:2, -1:2]
        footprint_small = (x1 * x1 + y1 * y1 <= 1).astype(xp.bool_)
    else:
        # Ball structuring element
        z, y, x = xp.ogrid[
            -element_size : element_size + 1, -element_size : element_size + 1, -element_size : element_size + 1
        ]
        footprint_bg = (x * x + y * y + z * z <= element_size * element_size).astype(xp.bool_)

        z1, y1, x1 = xp.ogrid[-1:2, -1:2, -1:2]
        footprint_small = (x1 * x1 + y1 * y1 + z1 * z1 <= 1).astype(xp.bool_)

    # --- Background: opening over the object voxels, on cp_measure's coarser grid ---
    if image_sample_size < 1:
        back_shape = new_shape * image_sample_size
        # cp_measure's 3-D branch samples the background with subsample_size over
        # new_shape (its 2-D branch uses image_sample_size over back_shape).
        grid = _sample_grid(xp, back_shape, image_sample_size) if is_2d else _sample_grid(xp, new_shape, subsample_size)
        back_pixels = ndi.map_coordinates(pixels_gpu, grid, order=1)
        back_mask = ndi.map_coordinates(mask_sub, grid, order=0) > 0
        del grid
    else:
        back_shape = new_shape
        back_pixels = pixels_gpu
        back_mask = mask_sub > 0

    # Opening = erosion + dilation
    back_pixels_mask = xp.zeros_like(back_pixels)
    back_pixels_mask[back_mask] = back_pixels[back_mask]
    back_pixels = _grey_erosion_gpu(back_pixels_mask, footprint_bg)
    back_pixels_mask = xp.zeros_like(back_pixels)
    back_pixels_mask[back_mask] = back_pixels[back_mask]
    back_pixels = _grey_dilation_gpu(back_pixels_mask, footprint_bg)
    del back_pixels_mask, back_mask

    if image_sample_size < 1:
        # Back to the subsampled grid, mapping only onto back_pixels' index range.
        scales = [(back_shape[d] - 1) / (new_shape[d] - 1) for d in range(len(new_shape))]
        back_pixels = ndi.map_coordinates(back_pixels, _restore_grid(xp, 0, new_shape[0], new_shape, scales), order=1)

    # Subtract background
    pixels_gpu = pixels_gpu - back_pixels
    pixels_gpu[pixels_gpu < 0] = 0
    del back_pixels

    flat_mask = mask_gpu.ravel()
    counts = xp.bincount(flat_mask, minlength=max_label + 1)[1:]

    def _labeled_means(values_gpu: "cp.ndarray") -> "cp.ndarray":
        """Per-object means at the ORIGINAL scale (cp_measure: map_coordinates order 1, then ndimage.mean)."""
        if values_gpu.shape == mask_gpu.shape:
            sums = xp.bincount(flat_mask, weights=values_gpu.ravel(), minlength=max_label + 1)
        else:
            scales = [float(new_shape[d] - 1) / float(orig_shape[d] - 1) for d in range(len(orig_shape))]
            rows = max(1, _RESTORE_SLAB_VOXELS // int(np.prod(orig_shape[1:])))
            sums = xp.zeros(max_label + 1, dtype=xp.float64)
            for r0 in range(0, int(orig_shape[0]), rows):
                r1 = min(r0 + rows, int(orig_shape[0]))
                restored = ndi.map_coordinates(values_gpu, _restore_grid(xp, r0, r1, orig_shape, scales), order=1)
                sums += xp.bincount(mask_gpu[r0:r1].ravel(), weights=restored.ravel(), minlength=max_label + 1)
        return sums[1:] / xp.maximum(counts, 1)

    start_mean = _labeled_means(pixels_gpu)
    start_mean = xp.maximum(start_mean, xp.finfo(xp.float64).eps)
    current_mean = start_mean.copy()

    # Iterative erosion and reconstruction
    ero = pixels_gpu.copy()
    results = {}

    for granularity_id in range(1, granular_spectrum_length + 1):
        # Erosion
        ero = _grey_erosion_gpu(ero, footprint_small)

        # Reconstruction
        rec = _morphological_reconstruction_gpu(ero, pixels_gpu, footprint_small)

        new_mean = _labeled_means(rec)

        # Granularity spectrum
        gss = (current_mean - new_mean) * 100 / start_mean

        results[f"Granularity_{granularity_id}"] = to_cpu(gss)

        # Update current_mean for next iteration
        current_mean = new_mean

    return results
