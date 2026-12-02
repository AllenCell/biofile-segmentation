"""
GPU-accelerated Texture Measurements (Haralick Features).

This module provides CuPy-based GPU acceleration for texture measurements,
including custom CUDA kernels for GLCM computation which is the main bottleneck.
"""

import numpy as np

from .backend import (
    GPU_AVAILABLE,
    ensure_numpy,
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
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (1, -1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
    (1, -1, 1),
    (1, 0, -1),
    (0, 1, -1),
    (1, 1, -1),
    (1, -1, -1),
]

# Objects per Haralick batch. The features are computed on consecutive 512-object
# slices exactly as before, so their float reductions see the same batches and give the
# same values whatever the GLCM pass size below.
_GLCM_CHUNK_SIZE = 512
# Device bytes for one GLCM pass's batch (int32 counts, gray_levels**2 per object). Every
# pass reads the whole volume 13 times (3D), so a pass of 512 objects meant
# 13 * N / 512 full-volume kernels: ~25,000 at 10**6 objects. At the 3D default of 64
# gray levels this budget holds 65,536 objects per pass.
_GLCM_BATCH_BYTES = 1 << 30


def _glcm_objects_per_pass(nobjects: int, gray_levels: int) -> int:
    """Objects whose GLCMs one pass over the volume accumulates: a multiple of 512 in budget."""
    per_object = gray_levels * gray_levels * 4
    fit = max(1, _GLCM_BATCH_BYTES // per_object)
    # Multiple of the Haralick batch, so the slices below start where they always did.
    size = max(_GLCM_CHUNK_SIZE, (fit // _GLCM_CHUNK_SIZE) * _GLCM_CHUNK_SIZE)
    # The kernels index the batch with 32-bit ints.
    size = min(size, (2**31 - 1) // (gray_levels * gray_levels))
    return max(1, min(nobjects, size))


if GPU_AVAILABLE:
    # CUDA kernel for GLCM computation
    _glcm_2d_kernel = cp.RawKernel(
        r"""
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

        // 64-bit arithmetic: flat index `y * width + x` can exceed INT_MAX on
        // large 2D images (H*W > 2^31 ≈ 2.15 G). Without the cast the product
        // silently wraps and the kernel reads/writes garbage memory, which CUDA
        // reports as cudaErrorIllegalAddress and poisons the whole context.
        long long idx = (long long)y * width + x;
        long long nidx = (long long)ny * width + nx;

        // Check mask - both pixels must be in the mask
        if (mask[idx] == 0 || mask[nidx] == 0) return;
        if (mask[idx] != mask[nidx]) return;  // Same label only

        int val1 = image[idx];
        int val2 = image[nidx];

        // Atomic add to GLCM
        atomicAdd(&glcm[val1 * levels + val2], 1);
    }
    """,
        "compute_glcm_2d",
    )

    # CUDA kernel for computing Haralick features from GLCM
    _haralick_kernel = cp.RawKernel(
        r"""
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
    """,
        "compute_haralick",
    )


if GPU_AVAILABLE:
    # CUDA kernel for 3D GLCM computation (vectorized - much faster than Python loops)
    _glcm_3d_kernel = cp.RawKernel(
        r"""
    extern "C" __global__
    void compute_glcm_3d(
        const unsigned char* image,
        const int* mask,
        int* glcm,
        const int width,
        const int height,
        const int depth,
        const int dx,
        const int dy,
        const int dz,
        const int levels
    ) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        int z = blockIdx.z * blockDim.z + threadIdx.z;

        // Bounds check
        if (x >= width || y >= height || z >= depth) return;

        int nx = x + dx;
        int ny = y + dy;
        int nz = z + dz;

        // Neighbor bounds check
        if (nx < 0 || nx >= width || ny < 0 || ny >= height || nz < 0 || nz >= depth) return;

        // 64-bit flat index: `z * height * width` hits ~2.5 G on multi-channel
        // 3D microscopy volumes and overflows signed int32, yielding negative
        // offsets and cudaErrorIllegalAddress. Cast the leading factor to
        // long long so the whole chain stays in 64-bit.
        long long idx = (long long)z * height * width + (long long)y * width + x;
        long long nidx = (long long)nz * height * width + (long long)ny * width + nx;

        // Check mask - both pixels must be in the mask and same label
        if (mask[idx] == 0 || mask[nidx] == 0) return;
        if (mask[idx] != mask[nidx]) return;

        int val1 = image[idx];
        int val2 = image[nidx];

        // Atomic add to GLCM
        atomicAdd(&glcm[val1 * levels + val2], 1);
    }
    """,
        "compute_glcm_3d",
    )

    # =========================================================================
    # BATCHED GLCM KERNELS - Process ALL labels in a single kernel launch
    # Output: glcm_batch[label_idx, gray_level_i, gray_level_j]
    # =========================================================================
    _glcm_2d_batched_kernel = cp.RawKernel(
        r"""
    extern "C" __global__
    void compute_glcm_2d_batched(
        const unsigned char* image,
        const int* labels,
        int* glcm_batch,
        const int* label_map,
        const int width,
        const int height,
        const int dx,
        const int dy,
        const int levels,
        const int n_labels
    ) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;

        if (x >= width || y >= height) return;

        int nx = x + dx;
        int ny = y + dy;

        if (nx < 0 || nx >= width || ny < 0 || ny >= height) return;

        // See 2D non-batched kernel: 64-bit flat index to stay correct on
        // H*W > 2^31.
        long long idx = (long long)y * width + x;
        long long nidx = (long long)ny * width + nx;

        int label1 = labels[idx];
        int label2 = labels[nidx];

        // Only count if both pixels in same non-zero label
        if (label1 <= 0 || label1 != label2) return;

        // Map label to index (label_map converts label value to 0-based index)
        int label_idx = label_map[label1];
        if (label_idx < 0 || label_idx >= n_labels) return;

        int val1 = image[idx];
        int val2 = image[nidx];

        // Atomic add to this label's GLCM slice
        // Layout: glcm_batch[label_idx * levels * levels + val1 * levels + val2]
        // Safe in int32: n_labels * 65536 is well under 2^31 for realistic n_labels (<32k).
        int glcm_offset = label_idx * levels * levels + val1 * levels + val2;
        atomicAdd(&glcm_batch[glcm_offset], 1);
    }
    """,
        "compute_glcm_2d_batched",
    )

    _glcm_3d_batched_kernel = cp.RawKernel(
        r"""
    extern "C" __global__
    void compute_glcm_3d_batched(
        const unsigned char* image,
        const int* labels,
        int* glcm_batch,
        const int* label_map,
        const int width,
        const int height,
        const int depth,
        const int dx,
        const int dy,
        const int dz,
        const int levels,
        const int n_labels
    ) {
        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;
        int z = blockIdx.z * blockDim.z + threadIdx.z;

        if (x >= width || y >= height || z >= depth) return;

        int nx = x + dx;
        int ny = y + dy;
        int nz = z + dz;

        if (nx < 0 || nx >= width || ny < 0 || ny >= height || nz < 0 || nz >= depth) return;

        // See 3D non-batched kernel: 64-bit flat index — `z * H * W` overflows
        // signed int32 at ~2.15 G voxels.
        long long idx = (long long)z * height * width + (long long)y * width + x;
        long long nidx = (long long)nz * height * width + (long long)ny * width + nx;

        int label1 = labels[idx];
        int label2 = labels[nidx];

        // Only count if both pixels in same non-zero label
        if (label1 <= 0 || label1 != label2) return;

        // Map label to index
        int label_idx = label_map[label1];
        if (label_idx < 0 || label_idx >= n_labels) return;

        int val1 = image[idx];
        int val2 = image[nidx];

        // Atomic add to this label's GLCM slice
        int glcm_offset = label_idx * levels * levels + val1 * levels + val2;
        atomicAdd(&glcm_batch[glcm_offset], 1);
    }
    """,
        "compute_glcm_3d_batched",
    )


def _accumulate_glcm_batch(
    glcm_batch: "cp.ndarray",
    pixels_flat: "cp.ndarray",
    masks_flat: "cp.ndarray",
    label_map: "cp.ndarray",
    is_3d: bool,
    width: int,
    height: int,
    depth: int,
    dx_s: int,
    dy_s: int,
    dz_s: int,
    gray_levels: int,
    chunk_n: int,
) -> None:
    """Zero-fill and populate ``glcm_batch`` for one direction via the batched kernel.

    Routing the kernel launch through this helper keeps ``get_texture_gpu`` free
    of GPU-only call details and lets tests monkeypatch the kernels with numpy
    stubs. ``label_map`` maps a label value to its slice index ``0..chunk_n-1``
    (``-1`` for labels outside the current chunk), so each object's GLCM is
    computed independently of how objects are chunked.
    """
    glcm_batch.fill(0)
    if is_3d:
        # block_3d, not block: the 2-D arm below binds `block` to a PAIR.
        block_3d = (8, 8, 8)
        grid_3d = (
            (width + block_3d[0] - 1) // block_3d[0],
            (height + block_3d[1] - 1) // block_3d[1],
            (depth + block_3d[2] - 1) // block_3d[2],
        )
        _glcm_3d_batched_kernel(
            grid_3d,
            block_3d,
            (
                pixels_flat,
                masks_flat,
                glcm_batch,
                label_map,
                width,
                height,
                depth,
                dx_s,
                dy_s,
                dz_s,
                gray_levels,
                chunk_n,
            ),
        )
    else:
        block = (16, 16)
        grid = ((width + block[0] - 1) // block[0], (height + block[1] - 1) // block[1])
        _glcm_2d_batched_kernel(
            grid,
            block,
            (
                pixels_flat,
                masks_flat,
                glcm_batch,
                label_map,
                width,
                height,
                dx_s,
                dy_s,
                gray_levels,
                chunk_n,
            ),
        )


def _compute_glcm_gpu(
    image: "cp.ndarray", mask: "cp.ndarray", dx: int, dy: int, dz: int = 0, levels: int = 256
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
        grid = ((width + block[0] - 1) // block[0], (height + block[1] - 1) // block[1])

        _glcm_2d_kernel(
            grid,
            block,
            (image.ravel(), mask.ravel().astype(cp.int32, copy=False), glcm, width, height, dx, dy, levels),
        )
    else:
        # 3D implementation using CUDA kernel (vectorized)
        depth, height, width = image.shape
        # block_3d, not block: the 2-D branch above binds `block` to a PAIR, so
        # reusing the name made block[2] an out-of-range index to the checker.
        block_3d = (8, 8, 8)
        grid_3d = (
            (width + block_3d[0] - 1) // block_3d[0],
            (height + block_3d[1] - 1) // block_3d[1],
            (depth + block_3d[2] - 1) // block_3d[2],
        )

        _glcm_3d_kernel(
            grid_3d,
            block_3d,
            (
                image.ravel(),
                mask.ravel().astype(cp.int32, copy=False),
                glcm,
                width,
                height,
                depth,
                dx,
                dy,
                dz,
                levels,
            ),
        )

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
    sigma_x = cp.sqrt(cp.sum((i_idx.ravel() - mu_x) ** 2 * px))
    sigma_y = cp.sqrt(cp.sum((j_idx.ravel() - mu_y) ** 2 * py))

    features = cp.zeros(13, dtype=cp.float64)

    # 0: Angular Second Moment (Energy)
    features[0] = cp.sum(p**2)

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

    # Sum and difference distributions (vectorized via bincount)
    i_range_idx = cp.arange(levels)
    # pxy_sum: anti-diagonal sums where i+j=k
    sum_idx = (i_range_idx[:, None] + i_range_idx[None, :]).ravel()
    p_flat = p.ravel()
    pxy_sum = cp.bincount(sum_idx, weights=p_flat, minlength=2 * levels - 1)

    # pxy_diff: diagonal-distance sums where |i-j|=k
    diff_idx = cp.abs(i_range_idx[:, None] - i_range_idx[None, :]).ravel()
    pxy_diff = cp.bincount(diff_idx, weights=p_flat, minlength=levels)
    # k=0: reference counts diagonal twice; bincount counts once → double it
    pxy_diff[0] *= 2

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


def _compute_haralick_batched(glcm_batch: "cp.ndarray", nobjects: int, levels: int) -> "cp.ndarray":
    """
    Compute Haralick features for ALL objects from batched GLCM.

    Parameters
    ----------
    glcm_batch : cupy.ndarray
        Batched GLCM of shape (nobjects, levels, levels)
    nobjects : int
        Number of objects
    levels : int
        Number of gray levels

    Returns
    -------
    cupy.ndarray
        Features array of shape (13, nobjects)
    """
    features = cp.zeros((13, nobjects), dtype=cp.float64)

    # Normalize each GLCM to probabilities
    glcm_sums = cp.sum(glcm_batch, axis=(1, 2), keepdims=True)  # (nobjects, 1, 1)
    # Avoid division by zero
    glcm_sums = cp.maximum(glcm_sums, 1e-10)
    p = glcm_batch.astype(cp.float64) / glcm_sums  # (nobjects, levels, levels)

    # Mark objects with no GLCM entries as NaN
    empty_mask = glcm_sums.squeeze() < 1

    # Create index matrices (broadcast across objects)
    i_idx = cp.arange(levels, dtype=cp.float64)[None, :, None]  # (1, levels, 1)
    j_idx = cp.arange(levels, dtype=cp.float64)[None, None, :]  # (1, 1, levels)

    # Marginal probabilities: (nobjects, levels)
    px = cp.sum(p, axis=2)  # Sum over j
    py = cp.sum(p, axis=1)  # Sum over i

    # Means: (nobjects,)
    i_range = cp.arange(levels, dtype=cp.float64)
    mu_x = cp.sum(px * i_range[None, :], axis=1)
    mu_y = cp.sum(py * i_range[None, :], axis=1)

    # Standard deviations: (nobjects,)
    sigma_x = cp.sqrt(cp.sum(px * (i_range[None, :] - mu_x[:, None]) ** 2, axis=1))
    sigma_y = cp.sqrt(cp.sum(py * (i_range[None, :] - mu_y[:, None]) ** 2, axis=1))

    # 0: Angular Second Moment (Energy)
    features[0] = cp.sum(p**2, axis=(1, 2))

    # 1: Contrast
    diff_sq = (i_idx - j_idx) ** 2  # (1, levels, levels)
    features[1] = cp.sum(diff_sq * p, axis=(1, 2))

    # 2: Correlation
    sigma_prod = sigma_x * sigma_y
    sigma_prod = cp.where(sigma_prod > 0, sigma_prod, 1.0)  # Avoid div by zero
    cov = cp.sum((i_idx - mu_x[:, None, None]) * (j_idx - mu_y[:, None, None]) * p, axis=(1, 2))
    features[2] = cov / sigma_prod
    features[2] = cp.where(sigma_x * sigma_y > 0, features[2], 0)

    # 3: Variance (Sum of Squares)
    features[3] = cp.sum((i_idx - mu_x[:, None, None]) ** 2 * p, axis=(1, 2))

    # 4: Inverse Difference Moment (Homogeneity)
    features[4] = cp.sum(p / (1.0 + diff_sq), axis=(1, 2))

    # 8: Entropy (compute early, needed for other features)
    p_safe = cp.where(p > 0, p, 1.0)  # Avoid log(0)
    log_p = cp.where(p > 0, cp.log(p_safe), 0)
    features[8] = -cp.sum(p * log_p, axis=(1, 2))

    # Compute pxy_sum (anti-diagonal sums): shape (nobjects, 2*levels-1)
    # pxy_sum[n, k] = sum_{i+j=k} p[n, i, j]
    # Fully vectorized via mapping matrix: pxy_sum = p_flat @ sum_map
    # sum_map is (levels*levels, 2*levels-1) one-hot matrix where
    # sum_map[i*levels+j, i+j] = 1
    i_range_idx = cp.arange(levels)
    p_flat = p.reshape(nobjects, levels * levels)  # (nobjects, levels*levels)
    n_sum_bins = 2 * levels - 1

    sum_idx = (i_range_idx[:, None] + i_range_idx[None, :]).ravel()  # (levels*levels,)
    flat_indices = cp.arange(levels * levels)
    sum_map = cp.zeros((levels * levels, n_sum_bins), dtype=cp.float64)
    sum_map[flat_indices, sum_idx] = 1.0
    pxy_sum = p_flat @ sum_map  # (nobjects, 2*levels-1)

    # Compute pxy_diff (diagonal-distance sums): shape (nobjects, levels)
    # pxy_diff[n, k] = sum_{|i-j|=k} p[n, i, j]  (with k=0 counted twice for compat)
    # Fully vectorized: pxy_diff = p_flat @ diff_map
    diff_idx = cp.abs(i_range_idx[:, None] - i_range_idx[None, :]).ravel()
    diff_map = cp.zeros((levels * levels, levels), dtype=cp.float64)
    diff_map[flat_indices, diff_idx] = 1.0
    pxy_diff = p_flat @ diff_map  # (nobjects, levels)
    # For k=0, the reference sums the diagonal twice (both loop lines contribute
    # p[i,i]), but bincount only counts it once. Double the k=0 entry to match.
    # For k>0, bincount already sums both (i,i+k) and (i+k,i) pairs, matching
    # the reference behavior exactly.
    pxy_diff[:, 0] *= 2

    # 5: Sum Average
    sum_indices = cp.arange(2 * levels - 1, dtype=cp.float64)[None, :]
    features[5] = cp.sum(sum_indices * pxy_sum, axis=1)

    # 6: Sum Variance
    features[6] = cp.sum((sum_indices - features[5][:, None]) ** 2 * pxy_sum, axis=1)

    # 7: Sum Entropy
    pxy_sum_safe = cp.where(pxy_sum > 0, pxy_sum, 1.0)
    log_pxy_sum = cp.where(pxy_sum > 0, cp.log(pxy_sum_safe), 0)
    features[7] = -cp.sum(pxy_sum * log_pxy_sum, axis=1)

    # 9: Difference Variance
    diff_indices = cp.arange(levels, dtype=cp.float64)[None, :]
    diff_mean = cp.sum(diff_indices * pxy_diff, axis=1)
    features[9] = cp.sum((diff_indices - diff_mean[:, None]) ** 2 * pxy_diff, axis=1)

    # 10: Difference Entropy
    pxy_diff_safe = cp.where(pxy_diff > 0, pxy_diff, 1.0)
    log_pxy_diff = cp.where(pxy_diff > 0, cp.log(pxy_diff_safe), 0)
    features[10] = -cp.sum(pxy_diff * log_pxy_diff, axis=1)

    # 11-12: Information Measures of Correlation
    eps = 1e-10
    # HX and HY (marginal entropies)
    px_safe = cp.where(px > 0, px, 1.0)
    log_px = cp.where(px > 0, cp.log(px_safe + eps), 0)
    hx = -cp.sum(px * log_px, axis=1)  # (nobjects,)

    py_safe = cp.where(py > 0, py, 1.0)
    log_py = cp.where(py > 0, cp.log(py_safe + eps), 0)
    hy = -cp.sum(py * log_py, axis=1)  # (nobjects,)

    # HXY1: -sum_ij p(i,j) * log(px(i) * py(j))
    pxy_product = px[:, :, None] * py[:, None, :]  # (nobjects, levels, levels)
    pxy_prod_safe = cp.where(pxy_product > 0, pxy_product, 1.0)
    log_pxy_prod = cp.where(pxy_product > 0, cp.log(pxy_prod_safe + eps), 0)
    hxy1 = -cp.sum(p * log_pxy_prod, axis=(1, 2))

    # HXY2: -sum_ij px(i)*py(j) * log(px(i)*py(j))
    hxy2 = -cp.sum(pxy_product * log_pxy_prod, axis=(1, 2))

    # IMC1
    max_hxy = cp.maximum(hx, hy)
    features[11] = cp.where(max_hxy > 0, (features[8] - hxy1) / max_hxy, 0)

    # IMC2
    exp_val = -2.0 * (hxy2 - features[8])
    features[12] = cp.where(exp_val < 0, cp.sqrt(1.0 - cp.exp(exp_val)), 0)

    # Set empty objects to NaN
    features[:, empty_mask] = cp.nan

    return features


def get_texture_gpu(
    masks: np.ndarray, pixels: np.ndarray, scale: int = 3, gray_levels: int = 256, use_gpu: bool | None = None
) -> dict:
    """
    GPU-accelerated texture (Haralick) measurements using BATCHED processing.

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

    # Determine directions based on dimensionality
    is_3d = pixels_gpu.ndim > 2
    directions = DIRECTIONS_3D if is_3d else DIRECTIONS_2D
    n_directions = len(directions)

    if nobjects == 0:
        # Return empty arrays with proper structure
        results = {}
        for dir_idx in range(n_directions):
            for _feat_idx, feat_name in enumerate(F_HARALICK):
                key = f"{feat_name}_{scale:d}_{dir_idx:02d}_{gray_levels:d}"
                results[key] = np.array([], dtype=np.float64)
        return results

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

    # ====================================================================
    # BATCHED GLCM COMPUTATION, CHUNKED OVER OBJECTS
    # One kernel launch per (object pass × direction); the GLCM batch tensor
    # is bounded by _GLCM_BATCH_BYTES instead of nobjects (10k × 256² int32
    # ≈ 2.6 GB → OOM). Each object's GLCM depends only on its own pixels
    # (integer counts), so the pass size is numerically irrelevant.
    # ====================================================================

    max_label = int(masks_gpu.max())

    # Get image dimensions
    if is_3d:
        depth, height, width = pixels_uint8.shape
    else:
        height, width = pixels_uint8.shape
        depth = 1

    # Prepare mask as int32 for kernel; copy=False avoids a full-volume
    # allocation when the wrapper already uploaded the mask as int32.
    masks_int32 = masks_gpu.astype(cp.int32, copy=False)
    pixels_flat = pixels_uint8.ravel()
    masks_flat = masks_int32.ravel()

    # Full per-object feature accumulator stays small: (n_directions, 13, nobjects)
    features = cp.zeros((n_directions, 13, nobjects), dtype=cp.float64)

    # Pre-allocate the pass-sized GLCM batch tensor ONCE (reused across passes/directions)
    chunk_size = _glcm_objects_per_pass(nobjects, gray_levels)
    glcm_batch = cp.zeros((chunk_size, gray_levels, gray_levels), dtype=cp.int32)

    for c0 in range(0, nobjects, chunk_size):
        c1 = min(c0 + chunk_size, nobjects)
        chunk_n = c1 - c0

        # Per-chunk label map: label value -> 0-based GLCM slice index for
        # labels in this chunk; -1 elsewhere so the kernel skips them.
        label_map = cp.full(max_label + 1, -1, dtype=cp.int32)
        label_map[unique_labels[c0:c1]] = cp.arange(chunk_n, dtype=cp.int32)

        for dir_idx, direction in enumerate(directions):
            if is_3d:
                dz, dy, dx = direction
            else:
                dy, dx = direction
                dz = 0

            # Scale the direction
            dx_s = dx * scale
            dy_s = dy * scale
            dz_s = dz * scale

            _accumulate_glcm_batch(
                glcm_batch,
                pixels_flat,
                masks_flat,
                label_map,
                is_3d,
                width,
                height,
                depth,
                dx_s,
                dy_s,
                dz_s,
                gray_levels,
                chunk_n,
            )

            # Haralick features in the same 512-object slices as always (vectorized)
            for h0 in range(0, chunk_n, _GLCM_CHUNK_SIZE):
                h1 = min(h0 + _GLCM_CHUNK_SIZE, chunk_n)
                features[dir_idx, :, c0 + h0 : c0 + h1] = _compute_haralick_batched(
                    glcm_batch[h0:h1], h1 - h0, gray_levels
                )

    # Build result dictionary - single batch transfer at end
    results = {}
    for dir_idx in range(n_directions):
        for feat_idx, feat_name in enumerate(F_HARALICK):
            key = f"{feat_name}_{scale:d}_{dir_idx:02d}_{gray_levels:d}"
            results[key] = features[dir_idx, feat_idx, :]

    # Single batch GPU→CPU transfer
    return ensure_numpy(results)
