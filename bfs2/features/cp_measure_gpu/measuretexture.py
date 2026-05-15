"""
GPU-accelerated Texture Measurements (Haralick Features).

This module provides CuPy-based GPU acceleration for texture measurements,
including custom CUDA kernels for GLCM computation which is the main bottleneck.
"""

import numpy as np

from .backend import (
    GPU_AVAILABLE,
    to_cpu,
    to_gpu,
)

if GPU_AVAILABLE:
    import cupy as cp

# Import constants from original module
from cp_measure.core.measuretexture import F_HARALICK

# Direction vectors for GLCM computation
# 2D: 4 directions
DIRECTIONS_2D = [(0, 1), (1, 1), (1, 0), (1, -1)]
# 3D: 13 directions
DIRECTIONS_3D = [
    (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, -1, 0),
    (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
    (1, -1, 1), (1, 0, -1), (0, 1, -1), (1, 1, -1), (1, -1, -1)
]


if GPU_AVAILABLE:
    # CUDA kernel for GLCM computation
    _glcm_2d_kernel = cp.RawKernel(r'''
    extern "C" __global__
    void compute_glcm_2d(
        const unsigned char* image,
        const int* mask,
        int* glcm,
        const int width,
        const int height,
        const int dx,
        const int dy,
        const int levels
    ) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;

        // Bounds check
        if (x >= width || y >= height) return;

        int nx = x + dx;
        int ny = y + dy;

        // Neighbor bounds check
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) return;

        int idx = y * width + x;
        int nidx = ny * width + nx;

        // Check mask - both pixels must be in the mask
        if (mask[idx] == 0 || mask[nidx] == 0) return;
        if (mask[idx] != mask[nidx]) return;  // Same label only

        int val1 = image[idx];
        int val2 = image[nidx];

        // Atomic add to GLCM
        atomicAdd(&glcm[val1 * levels + val2], 1);
    }
    ''', 'compute_glcm_2d')

    # CUDA kernel for computing Haralick features from GLCM
    _haralick_kernel = cp.RawKernel(r'''
    extern "C" __global__
    void compute_haralick(
        const double* glcm_normalized,
        double* features,
        const int levels
    ) {
        // This kernel computes one feature per thread block
        int feature_idx = blockIdx.x;
        int tid = threadIdx.x;
        int stride = blockDim.x;

        __shared__ double s_data[256];
        s_data[tid] = 0.0;
        __syncthreads();

        double local_sum = 0.0;

        // Each thread processes multiple GLCM elements
        for (int idx = tid; idx < levels * levels; idx += stride) {
            int i = idx / levels;
            int j = idx % levels;
            double p = glcm_normalized[idx];

            if (p <= 0.0) continue;

            switch(feature_idx) {
                case 0:  // Angular Second Moment
                    local_sum += p * p;
                    break;
                case 1:  // Contrast
                    local_sum += (double)((i - j) * (i - j)) * p;
                    break;
                case 4:  // Inverse Difference Moment
                    local_sum += p / (1.0 + (double)((i - j) * (i - j)));
                    break;
                case 8:  // Entropy
                    local_sum -= p * log(p + 1e-10);
                    break;
            }
        }

        // Reduction
        s_data[tid] = local_sum;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                s_data[tid] += s_data[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            features[feature_idx] = s_data[0];
        }
    }
    ''', 'compute_haralick')


def _compute_glcm_gpu(
    image: "cp.ndarray",
    mask: "cp.ndarray",
    dx: int,
    dy: int,
    dz: int = 0,
    levels: int = 256
) -> "cp.ndarray":
    """
    Compute Gray-Level Co-occurrence Matrix on GPU for a single direction.

    Parameters
    ----------
    image : cupy.ndarray
        Input image (uint8)
    mask : cupy.ndarray
        Label mask
    dx, dy, dz : int
        Direction offsets
    levels : int
        Number of gray levels

    Returns
    -------
    cupy.ndarray
        GLCM matrix of shape (levels, levels)
    """
    glcm = cp.zeros((levels, levels), dtype=cp.int32)

    if image.ndim == 2:
        height, width = image.shape
        block = (16, 16)
        grid = ((width + block[0] - 1) // block[0],
                (height + block[1] - 1) // block[1])

        _glcm_2d_kernel(
            grid, block,
            (image.ravel(), mask.ravel().astype(cp.int32), glcm,
             width, height, dx, dy, levels)
        )
    else:
        # 3D implementation using Python loops (can be optimized with kernel)
        depth, height, width = image.shape
        for z in range(max(0, -dz), min(depth, depth - dz)):
            for y in range(max(0, -dy), min(height, height - dy)):
                for x in range(max(0, -dx), min(width, width - dx)):
                    nz, ny, nx = z + dz, y + dy, x + dx
                    if mask[z, y, x] > 0 and mask[nz, ny, nx] == mask[z, y, x]:
                        val1 = int(image[z, y, x])
                        val2 = int(image[nz, ny, nx])
                        glcm[val1, val2] += 1

    return glcm


def _compute_haralick_features_gpu(glcm: "cp.ndarray") -> "cp.ndarray":
    """
    Compute Haralick texture features from GLCM on GPU.

    Parameters
    ----------
    glcm : cupy.ndarray
        GLCM matrix of shape (levels, levels)

    Returns
    -------
    cupy.ndarray
        Array of 13 Haralick features
    """
    # Normalize GLCM to probabilities
    glcm_sum = cp.sum(glcm)
    if glcm_sum == 0:
        return cp.full(13, cp.nan, dtype=cp.float64)

    p = glcm.astype(cp.float64) / glcm_sum
    levels = glcm.shape[0]

    # Create index matrices for vectorized computation
    i_idx = cp.arange(levels, dtype=cp.float64)[:, cp.newaxis]
    j_idx = cp.arange(levels, dtype=cp.float64)[cp.newaxis, :]

    # Marginal probabilities
    px = cp.sum(p, axis=1)
    py = cp.sum(p, axis=0)

    # Means and standard deviations
    mu_x = cp.sum(i_idx.ravel() * px)
    mu_y = cp.sum(j_idx.ravel() * py)
    sigma_x = cp.sqrt(cp.sum((i_idx.ravel() - mu_x)**2 * px))
    sigma_y = cp.sqrt(cp.sum((j_idx.ravel() - mu_y)**2 * py))

    features = cp.zeros(13, dtype=cp.float64)

    # 0: Angular Second Moment (Energy)
    features[0] = cp.sum(p ** 2)

    # 1: Contrast
    features[1] = cp.sum((i_idx - j_idx) ** 2 * p)

    # 2: Correlation
    if sigma_x > 0 and sigma_y > 0:
        features[2] = cp.sum((i_idx - mu_x) * (j_idx - mu_y) * p) / (sigma_x * sigma_y)
    else:
        features[2] = 0

    # 3: Variance (Sum of Squares)
    features[3] = cp.sum((i_idx - mu_x) ** 2 * p)

    # 4: Inverse Difference Moment (Homogeneity)
    features[4] = cp.sum(p / (1.0 + (i_idx - j_idx) ** 2))

    # Sum and difference distributions
    # p_x+y and p_x-y
    pxy_sum = cp.zeros(2 * levels - 1, dtype=cp.float64)
    pxy_diff = cp.zeros(levels, dtype=cp.float64)

    for k in range(2 * levels - 1):
        for i in range(levels):
            j = k - i
            if 0 <= j < levels:
                pxy_sum[k] += p[i, j]

    for k in range(levels):
        for i in range(levels):
            j = i - k
            if 0 <= j < levels:
                pxy_diff[k] += p[i, j]
            j = i + k
            if 0 <= j < levels:
                pxy_diff[k] += p[i, j]

    # 5: Sum Average
    sum_indices = cp.arange(2 * levels - 1, dtype=cp.float64)
    features[5] = cp.sum(sum_indices * pxy_sum)

    # 6: Sum Variance
    features[6] = cp.sum((sum_indices - features[5]) ** 2 * pxy_sum)

    # 7: Sum Entropy
    pxy_sum_nz = pxy_sum[pxy_sum > 0]
    features[7] = -cp.sum(pxy_sum_nz * cp.log(pxy_sum_nz + 1e-10))

    # 8: Entropy
    p_nz = p[p > 0]
    features[8] = -cp.sum(p_nz * cp.log(p_nz + 1e-10))

    # 9: Difference Variance
    diff_indices = cp.arange(levels, dtype=cp.float64)
    diff_mean = cp.sum(diff_indices * pxy_diff)
    features[9] = cp.sum((diff_indices - diff_mean) ** 2 * pxy_diff)

    # 10: Difference Entropy
    pxy_diff_nz = pxy_diff[pxy_diff > 0]
    features[10] = -cp.sum(pxy_diff_nz * cp.log(pxy_diff_nz + 1e-10))

    # 11-12: Information Measures of Correlation
    hxy = features[8]
    hx = -cp.sum(px[px > 0] * cp.log(px[px > 0] + 1e-10))
    hy = -cp.sum(py[py > 0] * cp.log(py[py > 0] + 1e-10))

    # HXY1
    pxy_product = px[:, cp.newaxis] * py[cp.newaxis, :]
    hxy1 = -cp.sum(p[p > 0] * cp.log(pxy_product[p > 0] + 1e-10))

    # HXY2
    pxy_product_nz = pxy_product[pxy_product > 0]
    hxy2 = -cp.sum(pxy_product_nz * cp.log(pxy_product_nz + 1e-10))

    max_hxy = max(float(hx), float(hy))
    if max_hxy > 0:
        features[11] = (hxy - hxy1) / max_hxy
    else:
        features[11] = 0

    exp_val = -2.0 * (hxy2 - hxy)
    if exp_val < 0:
        features[12] = cp.sqrt(1.0 - cp.exp(exp_val))
    else:
        features[12] = 0

    return features


def get_texture_gpu(
    masks: np.ndarray,
    pixels: np.ndarray,
    scale: int = 3,
    gray_levels: int = 256,
    use_gpu: bool | None = None
) -> dict:
    """
    GPU-accelerated texture (Haralick) measurements.

    Parameters
    ----------
    masks : numpy.ndarray
        Labeled mask array
    pixels : numpy.ndarray
        Grayscale image
    scale : int
        Distance for GLCM computation
    gray_levels : int
        Number of gray levels (2-256)
    use_gpu : bool, optional
        Force GPU (True) or CPU (False) mode. If None, auto-detect.

    Returns
    -------
    dict
        Dictionary of texture measurements
    """
    # Determine whether to use GPU
    if use_gpu is None:
        use_gpu = GPU_AVAILABLE
    elif use_gpu and not GPU_AVAILABLE:
        raise RuntimeError("GPU requested but not available")

    if not use_gpu:
        # Fall back to CPU implementation
        from cp_measure.core.measuretexture import get_texture
        return get_texture(masks, pixels, scale, gray_levels)

    # GPU implementation
    masks_gpu = to_gpu(masks)
    pixels_gpu = to_gpu(pixels)

    unique_labels = cp.unique(masks_gpu)
    unique_labels = unique_labels[unique_labels > 0]
    nobjects = len(unique_labels)

    if nobjects == 0:
        return {}

    # Determine directions based on dimensionality
    is_3d = pixels_gpu.ndim > 2
    directions = DIRECTIONS_3D if is_3d else DIRECTIONS_2D
    n_directions = len(directions)

    # Convert to uint8 for GLCM
    if pixels_gpu.dtype != cp.uint8:
        # Normalize and convert
        pmin, pmax = cp.min(pixels_gpu), cp.max(pixels_gpu)
        if pmax > pmin:
            pixels_uint8 = ((pixels_gpu - pmin) / (pmax - pmin) * 255).astype(cp.uint8)
        else:
            pixels_uint8 = cp.zeros_like(pixels_gpu, dtype=cp.uint8)
    else:
        pixels_uint8 = pixels_gpu

    # Rescale to gray_levels if needed
    if gray_levels != 256:
        pixels_uint8 = (pixels_uint8.astype(cp.float32) / 255 * (gray_levels - 1)).astype(cp.uint8)

    # Initialize features array: (n_directions, 13, nobjects)
    features = cp.empty((n_directions, 13, nobjects), dtype=cp.float64)

    # Process each object
    for obj_idx, label in enumerate(unique_labels):
        label_mask = masks_gpu == label

        # Get bounding box for efficiency
        if is_3d:
            coords = cp.where(label_mask)
            if len(coords[0]) == 0:
                features[:, :, obj_idx] = cp.nan
                continue
            z_min, z_max = int(cp.min(coords[0])), int(cp.max(coords[0])) + 1
            y_min, y_max = int(cp.min(coords[1])), int(cp.max(coords[1])) + 1
            x_min, x_max = int(cp.min(coords[2])), int(cp.max(coords[2])) + 1

            # Pad for scale
            z_min = max(0, z_min - scale)
            y_min = max(0, y_min - scale)
            x_min = max(0, x_min - scale)
            z_max = min(pixels_gpu.shape[0], z_max + scale)
            y_max = min(pixels_gpu.shape[1], y_max + scale)
            x_max = min(pixels_gpu.shape[2], x_max + scale)

            roi_pixels = pixels_uint8[z_min:z_max, y_min:y_max, x_min:x_max]
            roi_mask = label_mask[z_min:z_max, y_min:y_max, x_min:x_max]
        else:
            coords = cp.where(label_mask)
            if len(coords[0]) == 0:
                features[:, :, obj_idx] = cp.nan
                continue
            y_min, y_max = int(cp.min(coords[0])), int(cp.max(coords[0])) + 1
            x_min, x_max = int(cp.min(coords[1])), int(cp.max(coords[1])) + 1

            # Pad for scale
            y_min = max(0, y_min - scale)
            x_min = max(0, x_min - scale)
            y_max = min(pixels_gpu.shape[0], y_max + scale)
            x_max = min(pixels_gpu.shape[1], x_max + scale)

            roi_pixels = pixels_uint8[y_min:y_max, x_min:x_max]
            roi_mask = label_mask[y_min:y_max, x_min:x_max]

        # Apply mask to pixels
        roi_pixels_masked = roi_pixels.copy()
        roi_pixels_masked[~roi_mask] = 0

        # Compute GLCM for each direction
        for dir_idx, direction in enumerate(directions):
            if is_3d:
                dz, dy, dx = direction
            else:
                dy, dx = direction
                dz = 0

            # Scale the direction
            dx *= scale
            dy *= scale
            dz *= scale

            try:
                glcm = _compute_glcm_gpu(roi_pixels_masked, roi_mask.astype(cp.int32),
                                          dx, dy, dz, gray_levels)
                features[dir_idx, :, obj_idx] = _compute_haralick_features_gpu(glcm)
            except Exception:
                features[dir_idx, :, obj_idx] = cp.nan

    # Build result dictionary
    results = {}
    for dir_idx in range(n_directions):
        for feat_idx, feat_name in enumerate(F_HARALICK):
            key = f"{feat_name}_{scale:d}_{dir_idx:02d}_{gray_levels:d}"
            results[key] = to_cpu(features[dir_idx, feat_idx, :])

    return results


# Alias for backward compatibility
get_texture = get_texture_gpu
