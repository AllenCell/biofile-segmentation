"""
GPU Backend Abstraction Layer for cp_measure - OPTIMIZED VERSION.

This module provides a unified interface for NumPy/CuPy operations,
allowing seamless switching between CPU and GPU implementations.

Performance Optimizations (v2):
- Memory pooling with configurable limits
- Fused CUDA kernels for combined statistics
- CUDA streams for async/parallel execution
- Pre-allocated buffer pools for reduced allocation overhead
- Optional cuCIM support for faster morphology (Linux only)
- Batch object processing with optimal chunking

Memory Management
-----------------
This module uses global stream and buffer pools for efficiency. For long-running
processes or CLI tools, call `cleanup_gpu_resources()` to release GPU memory:

    >>> from bfs2.features.cp_measure_gpu.backend import cleanup_gpu_resources
    >>> try:
    ...     run_gpu_computations()
    ... finally:
    ...     cleanup_gpu_resources()
"""

import logging
import threading
import warnings
from contextlib import contextmanager
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

# Try to import CuPy and related GPU libraries
# Follow the same simple pattern as gpu_measurements.py
try:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage
    from cupyx.scipy import sparse as cp_sparse

    # Test that CUDA is actually available by running a simple operation
    try:
        cp.cuda.runtime.getDeviceCount()
        GPU_AVAILABLE = True
    except cp.cuda.runtime.CUDARuntimeError:
        GPU_AVAILABLE = False
        warnings.warn("CuPy is installed but no CUDA device found. Falling back to CPU.", RuntimeWarning, stacklevel=2)
except ImportError:
    GPU_AVAILABLE = False
    cp = None
    cp_ndimage = None
    cp_sparse = None

# Try to import cuCIM for faster morphology (Linux only)
try:
    from cucim.core.operations import morphology as cucim_morphology

    HAS_CUCIM = True
except ImportError:
    HAS_CUCIM = False
    cucim_morphology = None

import numpy as np  # noqa: E402
from scipy import ndimage as scipy_ndimage  # noqa: E402
from scipy import sparse as scipy_sparse  # noqa: E402

# Type alias for array module
ArrayModule = Any  # numpy or cupy module


# =============================================================================
# OPTIMIZATION 2: Stream Pool for Async Execution
# =============================================================================


class StreamPool:
    """
    Pool of CUDA streams for parallel async execution.
    """

    def __init__(self, num_streams: int = 4):
        self.num_streams = num_streams
        self._streams: list = []
        self._lock = threading.Lock()
        self._current_idx = 0

        if GPU_AVAILABLE:
            self._streams = [cp.cuda.Stream(non_blocking=True) for _ in range(num_streams)]

    def get_stream(self) -> Optional["cp.cuda.Stream"]:
        """Get next available stream in round-robin fashion."""
        if not GPU_AVAILABLE or not self._streams:
            return None
        with self._lock:
            stream = self._streams[self._current_idx]
            self._current_idx = (self._current_idx + 1) % self.num_streams
            return stream

    def synchronize_all(self):
        """Wait for all streams to complete."""
        if GPU_AVAILABLE:
            for stream in self._streams:
                stream.synchronize()

    def reset_for_device(self):
        """Recreate streams on the CURRENT device. Call after cp.cuda.Device(x).use()."""
        if not GPU_AVAILABLE:
            return
        with self._lock:
            # Sync and discard old streams (bound to previous device)
            for s in self._streams:
                try:
                    s.synchronize()
                except Exception:
                    pass
            self._streams = [cp.cuda.Stream(non_blocking=True) for _ in range(self.num_streams)]
            self._current_idx = 0


# Global stream pool
_stream_pool = StreamPool(num_streams=4) if GPU_AVAILABLE else None


def reset_stream_pool_for_device():
    """Recreate the global stream pool on the current GPU device.

    Call this after ``cp.cuda.Device(x).use()`` to avoid
    "stream created on device N doesn't match current device M" errors.
    """
    if _stream_pool is not None:
        _stream_pool.reset_for_device()


@contextmanager
def use_stream(stream: Optional["cp.cuda.Stream"] = None):
    """Context manager for using a specific CUDA stream."""
    if not GPU_AVAILABLE:
        yield None
        return

    if stream is None:
        stream = _stream_pool.get_stream() if _stream_pool else None

    if stream is not None:
        with stream:
            yield stream
    else:
        yield None


# =============================================================================
# OPTIMIZATION 3: Pre-allocated Buffer Pool
# =============================================================================


# Full-volume 3D stacks (e.g. 512^3 float32) must not be retained in the pool —
# 32 cached copies kept VRAM pinned until ``cleanup_gpu_resources()``.
_MAX_POOLED_ELEMENTS = 64 * 1024**2


class BufferPool:
    """
    Pool of pre-allocated GPU buffers to reduce allocation overhead.
    """

    def __init__(self, max_buffers: int = 8):
        self.max_buffers = max_buffers
        self._buffers: dict[tuple, list] = {}  # (shape, dtype) -> list of buffers
        self._lock = threading.Lock()

    def get(self, shape: tuple, dtype) -> Union[np.ndarray, "cp.ndarray"]:
        """Get a buffer of specified shape and dtype."""
        if not GPU_AVAILABLE:
            return np.empty(shape, dtype=dtype)

        key = (shape, dtype)
        with self._lock:
            if key in self._buffers and self._buffers[key]:
                return self._buffers[key].pop()
            return cp.empty(shape, dtype=dtype)

    def release(self, buffer: Union[np.ndarray, "cp.ndarray"]):
        """Return a buffer to the pool for reuse."""
        if not GPU_AVAILABLE or not hasattr(buffer, "__cuda_array_interface__"):
            return
        if int(getattr(buffer, "size", 0)) > _MAX_POOLED_ELEMENTS:
            return

        key = (buffer.shape, buffer.dtype)
        with self._lock:
            if key not in self._buffers:
                self._buffers[key] = []
            if len(self._buffers[key]) < self.max_buffers:
                self._buffers[key].append(buffer)

    def clear(self):
        """Clear all buffers."""
        with self._lock:
            self._buffers.clear()


# Global buffer pool
_buffer_pool = BufferPool() if GPU_AVAILABLE else None


def get_buffer(shape: tuple, dtype) -> Union[np.ndarray, "cp.ndarray"]:
    """Get a buffer from the pool."""
    if _buffer_pool:
        return _buffer_pool.get(shape, dtype)
    return np.empty(shape, dtype=dtype) if not GPU_AVAILABLE else cp.empty(shape, dtype=dtype)


def release_buffer(buffer: Union[np.ndarray, "cp.ndarray"]):
    """Release a buffer back to the pool."""
    if _buffer_pool:
        _buffer_pool.release(buffer)


# =============================================================================
# Core Array Module Functions
# =============================================================================


def get_array_module_from_array(arr: Union[np.ndarray, "cp.ndarray"]) -> ArrayModule:
    """
    Return the appropriate array module (numpy or cupy) for the given array.
    """
    if GPU_AVAILABLE and hasattr(arr, "__cuda_array_interface__"):
        return cp
    return np


def get_scipy_module(arr: Union[np.ndarray, "cp.ndarray"]) -> tuple[Any, Any]:
    """
    Return the appropriate scipy.ndimage and scipy.sparse modules.
    """
    if GPU_AVAILABLE and hasattr(arr, "__cuda_array_interface__"):
        return cp_ndimage, cp_sparse
    return scipy_ndimage, scipy_sparse


def to_gpu(arr: np.ndarray, stream: Optional["cp.cuda.Stream"] = None) -> Union[np.ndarray, "cp.ndarray"]:
    """
    Transfer array to GPU if available, optionally using a specific stream.

    When ``stream`` is given, the caller's stream is made to wait on the copy
    before this returns. The pool's streams are ``non_blocking=True`` and so are
    unordered against the default stream where the kernels run; without the
    event the compute could read the destination before the upload lands.
    """
    if GPU_AVAILABLE and not hasattr(arr, "__cuda_array_interface__"):
        if stream is not None:
            with stream:
                out = cp.asarray(arr)
            cp.cuda.get_current_stream().wait_event(stream.record())
            return out
        return cp.asarray(arr)
    return arr


def to_cpu(arr: Union[np.ndarray, "cp.ndarray"], stream: Optional["cp.cuda.Stream"] = None) -> np.ndarray:
    """
    Transfer array to CPU (numpy), optionally using a specific stream.

    When ``stream`` is given it is first made to wait on the caller's stream, so
    the copy cannot overtake the compute that filled ``arr`` -- the same
    ordering :func:`ensure_numpy` needs, and for the same reason.
    """
    if GPU_AVAILABLE and hasattr(arr, "__cuda_array_interface__"):
        if stream is not None:
            stream.wait_event(cp.cuda.get_current_stream().record())
            with stream:
                out = cp.asnumpy(arr)
            stream.synchronize()
            return out
        return cp.asnumpy(arr)
    return arr


def _transfer_stream():
    """A pooled stream that is safe to copy results on, or None for a sync copy.

    Two things have to hold before a pooled stream may be used:

    * **Device affinity.** Streams are bound to the device they were created on,
      so a thread running on device 1 must not use a pool created on device 0.
      Falling back to None makes the copy synchronous on the current device.
    * **Ordering after the producer.** The pool's streams are created
      ``non_blocking=True``, which by definition does NOT synchronize with the
      default stream — and the measurement kernels run on the default stream.
      Without the event below, the copy is free to start while the results are
      still being written, and it transfers whatever happens to be in that
      memory: the returned arrays are silently garbage, with no error anywhere.
      The caller's ``stream.synchronize()`` does not help, since it waits only
      for the copy it issued, not for the compute that copy should have
      followed.

    The producer is taken to be the *current* stream at call time, which is the
    stream the caller just computed on. A caller that produced its arrays on
    some other stream must order them itself before calling.
    """
    stream = _stream_pool.get_stream() if _stream_pool else None
    if stream is None:
        return None
    try:
        stream_dev = stream.device_id if hasattr(stream, "device_id") else None
        current_dev = cp.cuda.runtime.getDevice()
        if stream_dev is not None and stream_dev != current_dev:
            return None  # Device mismatch — fall back to sync transfer
        stream.wait_event(cp.cuda.get_current_stream().record())
    except Exception:
        return None
    return stream


def _source_device(arr) -> int | None:
    """Device id a GPU array lives on, or None if it is not a GPU array."""
    try:
        return int(arr.device.id)
    except Exception:
        return None


def _copy_to_host(arrays: list) -> list:
    """Copy GPU arrays that all live on the CURRENTLY ACTIVE device to host."""
    stream = _transfer_stream()
    if stream is not None:
        with stream:
            out = [cp.asnumpy(a) for a in arrays]
        stream.synchronize()
        return out
    return [cp.asnumpy(a) for a in arrays]


def _group_by_device(arrays: list) -> dict:
    """Group array indices by the device each array lives on.

    Nothing guarantees the caller's active device matches where a result was
    allocated -- a multi-GPU CP run has one thread per device, and a result can
    outlive the context it was produced in. Copying it while another device is
    active would record the ordering event on the wrong device's stream (so it
    orders nothing) and, without peer access, raises ValueError instead.
    """
    groups: dict = {}
    for index, arr in enumerate(arrays):
        groups.setdefault(_source_device(arr), []).append(index)
    return groups


def ensure_numpy(result: dict) -> dict:
    """
    Ensure all arrays in result dictionary are numpy arrays (CPU).

    Optimized to batch all GPU→CPU transfers with a single sync point.
    """
    if not GPU_AVAILABLE:
        return result

    # Collect all GPU arrays
    gpu_keys = []
    for k, v in result.items():
        if hasattr(v, "__cuda_array_interface__"):
            gpu_keys.append(k)

    if not gpu_keys:
        return result

    # One pass per source device, each with that device active, so the ordering
    # event and the transfer stream belong to the device that holds the data.
    values = [result[k] for k in gpu_keys]
    for device, indices in _group_by_device(values).items():
        group = [values[i] for i in indices]
        if device is None:  # pragma: no cover - not a GPU array after all
            copied = group
        else:
            with cp.cuda.Device(device):
                copied = _copy_to_host(group)
        for i, value in zip(indices, copied, strict=True):
            result[gpu_keys[i]] = value

    return result


def ensure_numpy_batch(arrays: list) -> list:
    """
    Batch transfer multiple GPU arrays to CPU with single sync.

    Parameters
    ----------
    arrays : list
        List of cupy or numpy arrays

    Returns
    -------
    list
        List of numpy arrays
    """
    if not GPU_AVAILABLE:
        return arrays

    out = list(arrays)
    gpu_indices = [i for i, a in enumerate(arrays) if hasattr(a, "__cuda_array_interface__")]
    values = [arrays[i] for i in gpu_indices]
    # Same per-source-device grouping as ensure_numpy; see _group_by_device.
    for device, indices in _group_by_device(values).items():
        group = [values[i] for i in indices]
        if device is None:  # pragma: no cover - not a GPU array after all
            copied = group
        else:
            with cp.cuda.Device(device):
                copied = _copy_to_host(group)
        for i, value in zip(indices, copied, strict=True):
            out[gpu_indices[i]] = value
    return out


def to_gpu_batch(arrays: list, stream: Optional["cp.cuda.Stream"] = None) -> list:
    """
    Batch transfer multiple CPU arrays to GPU with optional stream.

    Parameters
    ----------
    arrays : list
        List of numpy arrays
    stream : cp.cuda.Stream, optional
        CUDA stream for async transfer

    Returns
    -------
    list
        List of cupy arrays (or original if GPU unavailable)
    """
    if not GPU_AVAILABLE:
        return arrays

    if stream is None:
        stream = _stream_pool.get_stream() if _stream_pool else None

    if stream is not None:
        with stream:
            result = [cp.asarray(arr) if not hasattr(arr, "__cuda_array_interface__") else arr for arr in arrays]
            stream.synchronize()  # Ensure data transfer completes before returning
        return result
    else:
        return [cp.asarray(arr) if not hasattr(arr, "__cuda_array_interface__") else arr for arr in arrays]


def get_optimal_block_size(arr_shape: tuple[int, ...], max_threads: int = 1024) -> tuple[int, ...]:
    """
    Calculate optimal CUDA block size for given array shape.
    """
    if not GPU_AVAILABLE:
        return (1,) * len(arr_shape)

    ndim = len(arr_shape)
    if ndim == 2:
        block_x = min(32, arr_shape[1])
        block_y = min(max_threads // block_x, arr_shape[0])
        return (block_y, block_x)
    elif ndim == 3:
        block_x = min(16, arr_shape[2])
        block_y = min(16, arr_shape[1])
        block_z = min(max_threads // (block_x * block_y), arr_shape[0])
        return (block_z, block_y, block_x)
    return (1,) * ndim


# =============================================================================
# Memory Management
# =============================================================================


class GPUMemoryManager:
    """
    Context manager for GPU memory optimization.
    """

    def __init__(self, pool_size: int | None = None):
        self.pool_size = pool_size
        self._mempool = None
        self._pinned_mempool = None

    def __enter__(self):
        if GPU_AVAILABLE:
            self._mempool = cp.get_default_memory_pool()
            self._pinned_mempool = cp.get_default_pinned_memory_pool()
            if self.pool_size:
                self._mempool.set_limit(size=self.pool_size)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if GPU_AVAILABLE:
            self._mempool.free_all_blocks()
            self._pinned_mempool.free_all_blocks()
        return False

    def get_memory_info(self) -> dict:
        """Get current GPU memory usage info."""
        if not GPU_AVAILABLE:
            return {"gpu_available": False}

        used = self._mempool.used_bytes() if self._mempool else 0
        total = self._mempool.total_bytes() if self._mempool else 0

        return {
            "gpu_available": True,
            "used_bytes": used,
            "total_bytes": total,
            "free_bytes": total - used,
        }


def set_memory_pool_limit(size_bytes: int):
    """Set the GPU memory pool limit."""
    if GPU_AVAILABLE:
        mempool = cp.get_default_memory_pool()
        mempool.set_limit(size=size_bytes)


def get_device_properties() -> dict:
    """Get GPU device properties."""
    if not GPU_AVAILABLE:
        return {}
    device = cp.cuda.Device()
    return {
        "id": device.id,
        "compute_capability": device.compute_capability,
        "total_memory": device.mem_info[1],
    }


def synchronize():
    """Synchronize all CUDA operations."""
    if GPU_AVAILABLE:
        cp.cuda.Stream.null.synchronize()
        if _stream_pool:
            _stream_pool.synchronize_all()


def cleanup_gpu_resources():
    """
    Clean up all GPU resources including memory pools and buffer pools.

    This function should be called at the end of CLI entry points or
    long-running processes to release GPU memory back to the system.

    Example
    -------
    >>> from bfs2.features.cp_measure_gpu.backend import cleanup_gpu_resources
    >>> try:
    ...     # Run GPU computations
    ...     run_feature_extraction(...)
    ... finally:
    ...     cleanup_gpu_resources()
    """
    if not GPU_AVAILABLE:
        return

    # Synchronize all streams first
    synchronize()

    # Clear buffer pool
    if _buffer_pool is not None:
        _buffer_pool.clear()

    # Free all GPU memory blocks
    mempool = cp.get_default_memory_pool()
    pinned_mempool = cp.get_default_pinned_memory_pool()

    mempool.free_all_blocks()
    pinned_mempool.free_all_blocks()

    logger.debug(
        f"GPU cleanup complete. Memory pool: {mempool.used_bytes()} bytes used, {mempool.total_bytes()} bytes total"
    )


def get_memory_usage() -> dict:
    """
    Get current GPU memory usage statistics.

    Returns
    -------
    dict
        Dictionary with memory usage info:
        - gpu_available: bool
        - used_bytes: int (GPU memory in use)
        - total_bytes: int (total GPU memory allocated by pool)
        - free_blocks: int (number of free blocks in pool)
        - buffer_pool_size: int (number of cached buffers)
    """
    if not GPU_AVAILABLE:
        return {"gpu_available": False}

    mempool = cp.get_default_memory_pool()

    buffer_count = 0
    if _buffer_pool is not None:
        with _buffer_pool._lock:
            buffer_count = sum(len(v) for v in _buffer_pool._buffers.values())

    return {
        "gpu_available": True,
        "used_bytes": mempool.used_bytes(),
        "total_bytes": mempool.total_bytes(),
        "n_free_blocks": mempool.n_free_blocks(),
        "buffer_pool_size": buffer_count,
    }


# =============================================================================
# OPTIMIZATION 4: Fused CUDA Kernels for Statistics
# =============================================================================

if GPU_AVAILABLE:
    # Fused kernel for computing sum, count, min, max in one pass per label
    _fused_stats_kernel_code = r"""
    extern "C" __global__
    void fused_label_stats(
        const float* values,
        const int* labels,
        const long long n_elements,
        const int n_labels,
        float* sums,
        unsigned long long* counts,
        float* mins,
        float* maxs
    ) {
        // Shared memory for per-block reduction.
        // Layout (per thread): sum(4B), count(8B), min(4B), max(4B) = 20B.
        // counts are 64-bit unsigned so a single label spanning more than
        // INT_MAX voxels on a huge 3D stack doesn't silently wrap — mirrors
        // the n_elements widening so the count path can't overflow either.
        extern __shared__ float shared[];
        float* s_sum = shared;
        unsigned long long* s_count = (unsigned long long*)(shared + blockDim.x);
        float* s_min = (float*)(s_count + blockDim.x);
        float* s_max = s_min + blockDim.x;

        int tid = threadIdx.x;
        long long gid = (long long)blockIdx.x * blockDim.x + threadIdx.x;

        // Initialize shared memory
        s_sum[tid] = 0.0f;
        s_count[tid] = 0ULL;
        s_min[tid] = 1e38f;
        s_max[tid] = -1e38f;

        // Process elements assigned to this thread
        int label_id = blockIdx.y + 1;  // Labels are 1-indexed

        // 64-bit loop counter: on a 2.5 G-voxel volume, `i` exceeds INT_MAX and
        // wraps to a negative value, causing `labels[i]` to read out-of-bounds
        // and raise cudaErrorIllegalAddress.
        long long stride = (long long)gridDim.x * blockDim.x;
        for (long long i = gid; i < n_elements; i += stride) {
            if (labels[i] == label_id) {
                float val = values[i];
                s_sum[tid] += val;
                s_count[tid] += 1;
                if (val < s_min[tid]) s_min[tid] = val;
                if (val > s_max[tid]) s_max[tid] = val;
            }
        }

        __syncthreads();

        // Block reduction
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (tid < s) {
                s_sum[tid] += s_sum[tid + s];
                s_count[tid] += s_count[tid + s];
                if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
                if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
            }
            __syncthreads();
        }

        // Write result
        if (tid == 0) {
            int label_idx = label_id - 1;
            atomicAdd(&sums[label_idx], s_sum[0]);
            atomicAdd(&counts[label_idx], s_count[0]);
            atomicMin((int*)&mins[label_idx], __float_as_int(s_min[0]));
            atomicMax((int*)&maxs[label_idx], __float_as_int(s_max[0]));
        }
    }
    """

    _fused_stats_kernel = cp.RawKernel(_fused_stats_kernel_code, "fused_label_stats")

    # Optimized GLCM kernel with shared memory
    _glcm_kernel_optimized_code = r"""
    extern "C" __global__
    void compute_glcm_optimized(
        const unsigned char* image,
        int* glcm,
        const int width,
        const int height,
        const int dx,
        const int dy,
        const int levels
    ) {
        // Shared memory for local GLCM accumulation
        extern __shared__ int s_glcm[];

        int tx = threadIdx.x;
        int ty = threadIdx.y;
        int local_idx = ty * blockDim.x + tx;
        int local_size = blockDim.x * blockDim.y;

        // Initialize shared GLCM to zero
        for (int i = local_idx; i < levels * levels; i += local_size) {
            s_glcm[i] = 0;
        }
        __syncthreads();

        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;

        // Check bounds with offset
        int nx = x + dx;
        int ny = y + dy;

        if (x >= 0 && x < width && y >= 0 && y < height &&
            nx >= 0 && nx < width && ny >= 0 && ny < height) {

            // 64-bit flat index for very large 2D images (H*W > 2^31).
            long long idx = (long long)y * width + x;
            long long nidx = (long long)ny * width + nx;
            int val1 = image[idx];
            int val2 = image[nidx];

            if (val1 > 0 && val2 > 0 && val1 < levels && val2 < levels) {
                atomicAdd(&s_glcm[val1 * levels + val2], 1);
            }
        }

        __syncthreads();

        // Merge shared GLCM to global
        for (int i = local_idx; i < levels * levels; i += local_size) {
            if (s_glcm[i] > 0) {
                atomicAdd(&glcm[i], s_glcm[i]);
            }
        }
    }
    """

    _glcm_kernel_optimized = cp.RawKernel(_glcm_kernel_optimized_code, "compute_glcm_optimized")

    # Fused Haralick features kernel - compute multiple features in one pass
    _haralick_fused_kernel_code = r"""
    extern "C" __global__
    void compute_haralick_fused(
        const float* p,          // Normalized GLCM (levels x levels)
        const int levels,
        float* features          // Output: 13 features
    ) {
        extern __shared__ float shared[];

        int tid = threadIdx.x;
        int i = blockIdx.x;  // Row index
        int j = threadIdx.x; // Column index (process one column per thread)

        if (j >= levels) return;

        // Each thread processes one column for the current row
        float p_ij = p[i * levels + j];

        // Shared accumulators for different features
        float* s_asm = shared;                      // Angular second moment
        float* s_contrast = shared + blockDim.x;    // Contrast
        float* s_idm = s_contrast + blockDim.x;     // Inverse difference moment

        // Compute local contributions
        s_asm[j] = p_ij * p_ij;

        float diff = (float)(i - j);
        s_contrast[j] = diff * diff * p_ij;
        s_idm[j] = p_ij / (1.0f + diff * diff);

        __syncthreads();

        // Parallel reduction
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (j < s && j + s < levels) {
                s_asm[j] += s_asm[j + s];
                s_contrast[j] += s_contrast[j + s];
                s_idm[j] += s_idm[j + s];
            }
            __syncthreads();
        }

        // First thread of each block adds to global
        if (j == 0) {
            atomicAdd(&features[0], s_asm[0]);      // ASM
            atomicAdd(&features[1], s_contrast[0]); // Contrast
            atomicAdd(&features[4], s_idm[0]);      // IDM
        }
    }
    """

    _haralick_fused_kernel = cp.RawKernel(_haralick_fused_kernel_code, "compute_haralick_fused")


def compute_fused_label_stats(
    values: "cp.ndarray", labels: "cp.ndarray", num_labels: int
) -> tuple["cp.ndarray", "cp.ndarray", "cp.ndarray", "cp.ndarray"]:
    """
    Compute sum, count, min, max for all labels in one vectorized pass.

    Uses ``cp.bincount`` / ``minimum.at`` / ``maximum.at`` instead of launching
    the fused kernel once per label (which rescanned the full volume per label).

    Returns
    -------
    tuple
        (sums, counts, mins, maxs) arrays of length num_labels
    """
    if not GPU_AVAILABLE:
        raise RuntimeError("GPU not available")

    values_flat = values.ravel().astype(cp.float32, copy=False)
    labels_flat = labels.ravel()
    fg = labels_flat > 0
    if not bool(fg.any()):
        zeros_f = cp.zeros(num_labels, dtype=cp.float32)
        zeros_u = cp.zeros(num_labels, dtype=cp.uint64)
        return zeros_f, zeros_u, zeros_f.copy(), zeros_f.copy()

    lab = labels_flat[fg].astype(cp.int64, copy=False)
    val = values_flat[fg]

    sums_full = cp.bincount(lab, weights=val, minlength=num_labels + 1)
    counts_full = cp.bincount(lab, minlength=num_labels + 1)
    sums = sums_full[1:].astype(cp.float32)
    counts = counts_full[1:].astype(cp.uint64)

    mins = cp.full(num_labels, cp.inf, dtype=cp.float32)
    maxs = cp.full(num_labels, -cp.inf, dtype=cp.float32)
    lab_idx = lab.astype(cp.int32, copy=False) - 1
    cp.minimum.at(mins, lab_idx, val)
    cp.maximum.at(maxs, lab_idx, val)
    mins = cp.where(counts > 0, mins, cp.float32(0.0))
    maxs = cp.where(counts > 0, maxs, cp.float32(0.0))

    return sums, counts, mins, maxs


# =============================================================================
# OPTIMIZATION 5: Morphology with cuCIM fallback
# =============================================================================


def grey_erosion_gpu(image: "cp.ndarray", size: tuple[int, ...]) -> "cp.ndarray":
    """
    GPU grey erosion with cuCIM optimization if available.
    """
    if not GPU_AVAILABLE:
        return scipy_ndimage.grey_erosion(image, size=size)

    if HAS_CUCIM:
        # cuCIM is 2-3x faster for morphology
        return cucim_morphology.grey_erosion(image, size=size)
    else:
        return cp_ndimage.grey_erosion(image, size=size)


def grey_dilation_gpu(image: "cp.ndarray", size: tuple[int, ...]) -> "cp.ndarray":
    """
    GPU grey dilation with cuCIM optimization if available.
    """
    if not GPU_AVAILABLE:
        return scipy_ndimage.grey_dilation(image, size=size)

    if HAS_CUCIM:
        return cucim_morphology.grey_dilation(image, size=size)
    else:
        return cp_ndimage.grey_dilation(image, size=size)


def grey_opening_gpu(image: "cp.ndarray", size: tuple[int, ...]) -> "cp.ndarray":
    """
    GPU grey opening with cuCIM optimization if available.
    """
    if not GPU_AVAILABLE:
        return scipy_ndimage.grey_opening(image, size=size)

    if HAS_CUCIM:
        return cucim_morphology.grey_opening(image, size=size)
    else:
        return cp_ndimage.grey_opening(image, size=size)


def binary_dilation_gpu(
    image: "cp.ndarray", structure: Optional["cp.ndarray"] = None, iterations: int = 1
) -> "cp.ndarray":
    """
    GPU binary dilation with cuCIM optimization if available.
    """
    if not GPU_AVAILABLE:
        return scipy_ndimage.binary_dilation(image, structure=structure, iterations=iterations)

    if HAS_CUCIM:
        return cucim_morphology.binary_dilation(image, structure=structure, iterations=iterations)
    else:
        return cp_ndimage.binary_dilation(image, structure=structure, iterations=iterations)


# =============================================================================
# Optimized GLCM Computation
# =============================================================================


_GLCM_OPTIMIZED_SHARED_MEM_CAP = 48 * 1024  # 48 KiB — the CUDA dynamic-shared limit we target


def compute_glcm_gpu(image: "cp.ndarray", dx: int, dy: int, levels: int = 256) -> "cp.ndarray":
    """
    Compute Gray-Level Co-occurrence Matrix on GPU with optimized shared memory.
    """
    if not GPU_AVAILABLE:
        raise RuntimeError("GPU not available")

    height, width = image.shape
    glcm = cp.zeros((levels, levels), dtype=cp.int32)

    # Use optimized kernel with shared memory
    block = (16, 16)
    grid = ((width + block[0] - 1) // block[0], (height + block[1] - 1) // block[1])

    # The optimized kernel's shared-memory layout walks `levels * levels` int32
    # entries. Silently clamping `shared_mem` to 48 KiB (as the old code did)
    # leaves the kernel writing past the allocation boundary at common defaults
    # like levels=256 — 256 KiB needed vs 48 KiB allocated — and raises
    # cudaErrorIllegalAddress, which poisons the CUDA context. Refuse the call
    # rather than silently corrupt memory; callers that need large `levels`
    # should use the non-shared-memory GLCM path instead.
    itemsize = cp.dtype(cp.int32).itemsize
    shared_mem_size = levels * levels * itemsize
    if shared_mem_size > _GLCM_OPTIMIZED_SHARED_MEM_CAP:
        max_levels = int((_GLCM_OPTIMIZED_SHARED_MEM_CAP // itemsize) ** 0.5)
        raise ValueError(
            f"levels={levels} needs {shared_mem_size} B of shared memory, "
            f"but the optimized GLCM kernel is capped at "
            f"{_GLCM_OPTIMIZED_SHARED_MEM_CAP} B. Use levels<={max_levels} or "
            f"route to a non-shared-memory GLCM implementation."
        )

    _glcm_kernel_optimized(
        grid,
        block,
        (image.ravel(), glcm, width, height, dx, dy, levels),
        shared_mem=shared_mem_size,
    )

    return glcm


def compute_haralick_features_gpu(glcm: "cp.ndarray") -> "cp.ndarray":
    """
    Compute Haralick texture features from GLCM on GPU with fused kernels.
    """
    if not GPU_AVAILABLE:
        raise RuntimeError("GPU not available")

    # Normalize GLCM to probabilities
    glcm_sum = cp.sum(glcm)
    if glcm_sum == 0:
        return cp.full(13, cp.nan)

    p = glcm.astype(cp.float64) / glcm_sum
    levels = glcm.shape[0]

    # Create index matrices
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

    # Features calculation - vectorized for GPU efficiency
    features = cp.zeros(13, dtype=cp.float64)

    # 0: Angular Second Moment (Energy)
    features[0] = cp.sum(p**2)

    # 1: Contrast
    diff_sq = (i_idx - j_idx) ** 2
    features[1] = cp.sum(diff_sq * p)

    # 2: Correlation
    if sigma_x > 0 and sigma_y > 0:
        features[2] = cp.sum((i_idx - mu_x) * (j_idx - mu_y) * p) / (sigma_x * sigma_y)
    else:
        features[2] = 0

    # 3: Variance
    features[3] = cp.sum((i_idx - mu_x) ** 2 * p)

    # 4: Inverse Difference Moment (Homogeneity)
    features[4] = cp.sum(p / (1 + (i_idx - j_idx) ** 2))

    # 5-7: Sum statistics - vectorized
    k_range = cp.arange(2 * levels - 1, dtype=cp.float64)
    pxy = cp.zeros(2 * levels - 1, dtype=cp.float64)
    for k in range(2 * levels - 1):
        mask = (i_idx + j_idx) == k
        pxy[k] = cp.sum(p[mask])

    features[5] = cp.sum(k_range * pxy)  # Sum Average
    features[6] = cp.sum((k_range - features[5]) ** 2 * pxy)  # Sum Variance

    pxy_nonzero = pxy[pxy > 0]
    features[7] = -cp.sum(pxy_nonzero * cp.log(pxy_nonzero + 1e-10))  # Sum Entropy

    # 8: Entropy
    p_nonzero = p[p > 0]
    features[8] = -cp.sum(p_nonzero * cp.log(p_nonzero + 1e-10))

    # 9-10: Difference statistics
    pxy_diff = cp.zeros(levels, dtype=cp.float64)
    for k in range(levels):
        mask = cp.abs(i_idx - j_idx) == k
        pxy_diff[k] = cp.sum(p[mask])

    diff_mean = cp.sum(cp.arange(levels, dtype=cp.float64) * pxy_diff)
    features[9] = cp.sum((cp.arange(levels, dtype=cp.float64) - diff_mean) ** 2 * pxy_diff)

    pxy_diff_nonzero = pxy_diff[pxy_diff > 0]
    features[10] = -cp.sum(pxy_diff_nonzero * cp.log(pxy_diff_nonzero + 1e-10))

    # 11-12: Information Measures of Correlation
    hxy = features[8]

    px_expanded = px[:, cp.newaxis]
    py_expanded = py[cp.newaxis, :]
    pxy_product = px_expanded * py_expanded
    pxy_product_nonzero = pxy_product[pxy_product > 0]

    hx = -cp.sum(px[px > 0] * cp.log(px[px > 0] + 1e-10))
    hy = -cp.sum(py[py > 0] * cp.log(py[py > 0] + 1e-10))

    p_nonzero_mask = p > 0
    pxy_product_at_p = pxy_product[p_nonzero_mask]
    hxy1 = -cp.sum(p[p_nonzero_mask] * cp.log(pxy_product_at_p + 1e-10))
    hxy2 = -cp.sum(pxy_product_nonzero * cp.log(pxy_product_nonzero + 1e-10))

    max_hxy = max(float(hx), float(hy))
    if max_hxy > 0:
        features[11] = (hxy - hxy1) / max_hxy
    else:
        features[11] = 0

    features[12] = cp.sqrt(1 - cp.exp(-2 * (hxy2 - hxy))) if hxy2 > hxy else 0

    return features


# =============================================================================
# OPTIMIZATION 6: Batch Operations with Streams
# =============================================================================


def batch_labeled_sum(
    values: Union[np.ndarray, "cp.ndarray"], labels: Union[np.ndarray, "cp.ndarray"], num_labels: int
) -> Union[np.ndarray, "cp.ndarray"]:
    """
    Compute sum of values for each label in a batch-optimized way.
    """
    xp = get_array_module_from_array(values)

    if xp == cp and GPU_AVAILABLE:
        result = cp.zeros(num_labels + 1, dtype=values.dtype)
        flat_labels = labels.ravel()
        flat_values = values.ravel()
        cp.add.at(result, flat_labels, flat_values)
        return result[1:]
    else:
        result = np.zeros(num_labels + 1, dtype=values.dtype)
        np.add.at(result, labels.ravel(), values.ravel())
        return result[1:]


def batch_labeled_mean(
    values: Union[np.ndarray, "cp.ndarray"], labels: Union[np.ndarray, "cp.ndarray"], num_labels: int
) -> Union[np.ndarray, "cp.ndarray"]:
    """
    Compute mean of values for each label.
    """
    xp = get_array_module_from_array(values)
    sums = batch_labeled_sum(values, labels, num_labels)
    counts = batch_labeled_sum(xp.ones_like(values), labels, num_labels)
    return sums / xp.maximum(counts, 1)


def batch_labeled_std(
    values: Union[np.ndarray, "cp.ndarray"], labels: Union[np.ndarray, "cp.ndarray"], num_labels: int
) -> Union[np.ndarray, "cp.ndarray"]:
    """
    Compute standard deviation of values for each label.
    """
    xp = get_array_module_from_array(values)
    means = batch_labeled_mean(values, labels, num_labels)

    means_expanded = means[labels - 1]
    means_expanded = xp.where(labels > 0, means_expanded, 0)

    sq_diff = (values - means_expanded) ** 2
    variance = batch_labeled_mean(sq_diff * (labels > 0), labels, num_labels)

    return xp.sqrt(variance)


def batch_labeled_minmax(
    values: Union[np.ndarray, "cp.ndarray"], labels: Union[np.ndarray, "cp.ndarray"], num_labels: int
) -> tuple[Union[np.ndarray, "cp.ndarray"], Union[np.ndarray, "cp.ndarray"]]:
    """
    Compute min and max of values for each label.
    """
    xp = get_array_module_from_array(values)

    if xp == np or not GPU_AVAILABLE:
        label_range = np.arange(1, num_labels + 1)
        mins = scipy_ndimage.minimum(values, labels, label_range)
        maxs = scipy_ndimage.maximum(values, labels, label_range)
    else:
        # Use fused kernel for GPU
        _sums, counts, mins, maxs = compute_fused_label_stats(
            values.astype(cp.float32), labels.astype(cp.int32), num_labels
        )
        # Handle labels with no pixels
        mins = cp.where(counts > 0, mins, 0)
        maxs = cp.where(counts > 0, maxs, 0)

    return mins, maxs


def batch_labeled_all_stats(
    values: Union[np.ndarray, "cp.ndarray"], labels: Union[np.ndarray, "cp.ndarray"], num_labels: int
) -> dict[str, Union[np.ndarray, "cp.ndarray"]]:
    """
    Compute all basic statistics (sum, count, mean, min, max, std) in one optimized call.

    Returns
    -------
    dict
        Dictionary with keys: 'sum', 'count', 'mean', 'min', 'max', 'std'
    """
    xp = get_array_module_from_array(values)

    if xp == cp and GPU_AVAILABLE:
        # Use fused kernel for GPU
        sums, counts, mins, maxs = compute_fused_label_stats(
            values.astype(cp.float32), labels.astype(cp.int32), num_labels
        )

        # Compute mean and std from sum/count
        means = sums / cp.maximum(counts.astype(cp.float32), 1)

        # For std, need another pass
        means_expanded = means[labels.ravel() - 1].reshape(labels.shape)
        means_expanded = cp.where(labels > 0, means_expanded, 0)
        sq_diff = (values - means_expanded) ** 2

        # Sum of squared differences
        sq_sums = batch_labeled_sum(sq_diff * (labels > 0), labels, num_labels)
        variance = sq_sums / cp.maximum(counts.astype(cp.float32), 1)
        stds = cp.sqrt(variance)

        return {
            "sum": sums,
            "count": counts,
            "mean": means,
            "min": mins,
            "max": maxs,
            "std": stds,
        }
    else:
        # CPU fallback
        sums = batch_labeled_sum(values, labels, num_labels)
        counts = batch_labeled_sum(np.ones_like(values), labels, num_labels)
        means = sums / np.maximum(counts, 1)
        mins, maxs = batch_labeled_minmax(values, labels, num_labels)
        stds = batch_labeled_std(values, labels, num_labels)

        return {
            "sum": sums,
            "count": counts,
            "mean": means,
            "min": mins,
            "max": maxs,
            "std": stds,
        }


# =============================================================================
# Parallel Object Processing
# =============================================================================


# =============================================================================
# Utility Functions
# =============================================================================


def warmup_gpu():
    """
    Warm up the GPU by running a small computation.
    This helps avoid cold-start latency on first real computation.
    """
    if not GPU_AVAILABLE:
        return

    # Small array operations to initialize CUDA context
    x = cp.random.rand(100, 100).astype(cp.float32)
    y = cp.sum(x)
    cp.cuda.Stream.null.synchronize()

    # Clear the memory used for warmup
    del x, y
    cp.get_default_memory_pool().free_all_blocks()


def get_optimization_info() -> dict:
    """
    Get information about available optimizations.
    """
    return {
        "gpu_available": GPU_AVAILABLE,
        "cucim_available": HAS_CUCIM,
        "device_properties": get_device_properties(),
        "num_streams": _stream_pool.num_streams if _stream_pool else 0,
        "buffer_pool_enabled": _buffer_pool is not None,
    }
