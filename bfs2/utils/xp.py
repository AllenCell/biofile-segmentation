"""
Unified NumPy/CuPy Array Operations for BFS2.

This module provides a unified interface for array operations that can
run on either CPU (NumPy) or GPU (CuPy). It enables seamless switching
between backends without code changes.

Key Features:
- Backend detection and selection
- Array conversion between backends
- Memory-efficient operations
- Automatic fallback when GPU unavailable

Usage:
    from bfs2.utils.xp import get_array_module, asnumpy, to_backend

    # Get array module for backend
    xp = get_array_module("gpu")  # Returns cupy if available, else numpy

    # Create array on appropriate backend
    arr = xp.zeros((100, 100))

    # Convert between backends
    numpy_arr = asnumpy(arr)
    gpu_arr = to_backend(arr, "gpu")
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any, Literal, TypeVar, Union, overload

import numpy as np

_logger = logging.getLogger(__name__)

__all__ = [
    "HAS_CUPY",
    "CUPY_AVAILABLE",  # Alias for HAS_CUPY
    "get_array_module",
    "get_array_module_from_array",
    "get_scipy_ndimage",
    "asnumpy",
    "ascupy",
    "to_backend",
    "get_backend",
    "Backend",
    "ArrayLike",
    "ensure_numpy_contiguous",
    "ensure_gpu_contiguous",
    "sync_gpu",
    "get_gpu_memory_info",
    "free_gpu_memory",
    "ArrayBackend",
    # GPU-aware convenience functions
    "xp_percentile",
    "xp_median",
    "xp_mean",
    "xp_std",
    "xp_clip",
    "xp_unique",
    "xp_bincount",
    "xp_ndimage_label",
    "xp_any",
    "xp_sum",
    "xp_max",
    "xp_min",
]

# Type definitions
Backend = Literal["numpy", "cupy", "cpu", "gpu"]
T = TypeVar("T")


# Workaround for cupy 14.x bug on WSL: cupy's CUDA path discovery crashes with
# "AttributeError: 'LoadedDL' object has no attribute 'found_via'" because the
# cuda-pathfinder package returns LoadedDL objects missing this attribute.
# Setting CUDA_PATH makes cupy skip the buggy nvrtc-based discovery entirely.
def _ensure_cuda_path_for_wsl() -> None:
    """Set CUDA_PATH on WSL if not already set, to bypass cupy bug."""
    import os

    if os.environ.get("CUDA_PATH"):
        return
    try:
        with open("/proc/version") as f:
            if "microsoft" not in f.read().lower():
                return
    except (FileNotFoundError, PermissionError):
        return

    # WSL detected - set CUDA toolkit root (must be a full toolkit, not stub libs)
    if os.path.exists("/usr/local/cuda"):
        os.environ["CUDA_PATH"] = "/usr/local/cuda"


_ensure_cuda_path_for_wsl()


def _probe_cupy_runtime(cp_module: Any) -> Exception | None:
    """Run a cheap GPU op to confirm the CUDA runtime is actually usable.

    Importing ``cupy`` succeeds even when the standalone CUDA runtime wheels are
    missing (e.g. Windows without the CUDA Toolkit — AllenCell issue #236); the
    failure ("Failed to auto-detect CUDA root directory") only surfaces on the
    first kernel launch. This probe forces that failure up front so the process
    can degrade to CPU instead of crashing mid-run.

    Args:
        cp_module: The imported ``cupy`` module.

    Returns:
        ``None`` if the probe ran successfully; otherwise the raised exception.
    """
    try:
        cp_module.asarray([1]).sum()  # pragma: no cover - needs GPU
        return None  # pragma: no cover - needs GPU
    except Exception as exc:
        return exc


# Check for CuPy availability
try:
    import cupy as cp

    HAS_CUPY = True

    # Set up memory pool for better memory management
    _mempool = cp.get_default_memory_pool()
    _pinned_mempool = cp.get_default_pinned_memory_pool()

except Exception as _exc:
    _cupy_import_error = _exc
    cp = None  # type: ignore
    HAS_CUPY = False
    _mempool = None
    _pinned_mempool = None
else:
    _cupy_import_error = None

# CuPy imports fine even without the standalone CUDA runtime wheels; the real
# failure only shows up on the first kernel launch. Probe now so the whole
# process degrades to CPU gracefully instead of crashing mid-run (issue #236).
if HAS_CUPY:
    _probe_error = _probe_cupy_runtime(cp)
    if _probe_error is not None:  # pragma: no cover - needs GPU
        _logger.warning(
            "CuPy imported but the CUDA runtime is unusable (%s: %s); "
            "falling back to CPU (NumPy) for this process. On Windows without "
            "a system CUDA Toolkit, install the nvidia-*-cu13 runtime wheels.",
            type(_probe_error).__name__,
            _probe_error,
        )
        _cupy_import_error = _probe_error
        cp = None  # type: ignore
        HAS_CUPY = False
        _mempool = None
        _pinned_mempool = None

# Type alias that works with or without cupy.
#
# The checker always sees the union: a cupy array is a possibility worth
# modelling regardless of whether cupy happens to be installed where mypy runs,
# and binding one name to two different types is not something it can follow.
# The runtime value still narrows, because ArrayLike is re-exported in __all__.
if TYPE_CHECKING:
    type ArrayLike = np.ndarray | "cp.ndarray"
elif HAS_CUPY:
    ArrayLike = Union[np.ndarray, "cp.ndarray"]
else:
    ArrayLike = np.ndarray


def get_array_module(backend: Backend = "numpy") -> Any:
    """
    Get the array module for the specified backend.

    Args:
        backend: Backend to use ("numpy", "cupy", "cpu", "gpu")

    Returns:
        Array module (numpy or cupy)

    Raises:
        ImportError: If GPU requested but CuPy not available
    """
    # A new name: `backend` is a Literal, and .lower() widens it to str.
    backend_name = backend.lower()

    if backend_name in ("cupy", "gpu"):
        if not HAS_CUPY:
            msg = "CuPy unavailable for GPU backend. Install with: pip install cupy-cuda13x"
            if _cupy_import_error is not None:
                msg += f". Root cause: {type(_cupy_import_error).__name__}: {_cupy_import_error}"
            raise ImportError(msg)
        return cp
    return np


def get_backend(arr: ArrayLike) -> Backend:
    """
    Determine which backend an array is on.

    Args:
        arr: Input array

    Returns:
        Backend name ("numpy" or "cupy")
    """
    if HAS_CUPY and isinstance(arr, cp.ndarray):
        return "cupy"
    return "numpy"


def get_array_module_from_array(arr: ArrayLike) -> Any:
    """
    Get the array module (numpy or cupy) based on the input array's type.

    This inspects the array to determine which backend it's on and returns
    the appropriate module. Useful for writing backend-agnostic code.

    Args:
        arr: Input array (NumPy or CuPy)

    Returns:
        numpy or cupy module

    Example:
        xp = get_array_module_from_array(arr)
        result = xp.sum(arr)  # Uses cp.sum if arr is CuPy, np.sum otherwise
    """
    if HAS_CUPY and hasattr(arr, "__cuda_array_interface__"):
        return cp
    return np


def get_scipy_ndimage(arr: ArrayLike) -> Any:
    """
    Get the appropriate scipy.ndimage module based on array backend.

    Returns cupyx.scipy.ndimage for CuPy arrays, scipy.ndimage for NumPy.

    Args:
        arr: Input array to determine backend

    Returns:
        scipy.ndimage or cupyx.scipy.ndimage module
    """
    if HAS_CUPY and hasattr(arr, "__cuda_array_interface__"):
        from cupyx.scipy import ndimage as cp_ndimage

        return cp_ndimage
    from scipy import ndimage

    return ndimage


def asnumpy(arr: ArrayLike) -> np.ndarray:
    """
    Convert array to NumPy (CPU).

    This is a no-op if array is already NumPy.

    Args:
        arr: Input array (NumPy or CuPy)

    Returns:
        NumPy array
    """
    if HAS_CUPY and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)


def ascupy(arr: ArrayLike) -> Any:
    """
    Convert array to CuPy (GPU).

    Args:
        arr: Input array (NumPy or CuPy)

    Returns:
        CuPy array

    Raises:
        ImportError: If CuPy not available
    """
    if not HAS_CUPY:
        raise ImportError("CuPy not available")

    if isinstance(arr, cp.ndarray):
        return arr
    return cp.asarray(arr)


def to_backend(arr: ArrayLike, backend: Backend) -> ArrayLike:
    """
    Convert array to specified backend.

    Args:
        arr: Input array
        backend: Target backend ("numpy", "cupy", "cpu", "gpu")

    Returns:
        Array on target backend
    """
    # A new name: `backend` is a Literal, and .lower() widens it to str.
    backend_name = backend.lower()

    if backend_name in ("cupy", "gpu"):
        return ascupy(arr)
    return asnumpy(arr)


def ensure_numpy_contiguous(arr: ArrayLike) -> np.ndarray:
    """
    Ensure array is contiguous NumPy array.

    Args:
        arr: Input array

    Returns:
        Contiguous NumPy array
    """
    arr = asnumpy(arr)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return arr


def ensure_gpu_contiguous(arr: ArrayLike) -> Any:
    """
    Ensure array is contiguous GPU array.

    Args:
        arr: Input array

    Returns:
        Contiguous CuPy array
    """
    if not HAS_CUPY:
        raise ImportError("CuPy not available")

    arr = ascupy(arr)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = cp.ascontiguousarray(arr)
    return arr


def sync_gpu() -> None:
    """
    Synchronize GPU stream.

    Waits for all GPU operations to complete.
    No-op if CuPy not available.
    """
    if HAS_CUPY:
        cp.cuda.Stream.null.synchronize()


def get_gpu_memory_info() -> dict:
    """
    Get GPU memory information.

    Returns:
        Dictionary with memory info:
        - used_bytes: Memory currently in use
        - total_bytes: Total GPU memory
        - free_bytes: Available memory
        - pool_used_bytes: Memory pool usage
    """
    if not HAS_CUPY:
        return {
            "available": False,
            "used_bytes": 0,
            "total_bytes": 0,
            "free_bytes": 0,
            "pool_used_bytes": 0,
        }

    try:
        device = cp.cuda.Device()
        free, total = device.mem_info

        return {
            "available": True,
            "used_bytes": total - free,
            "total_bytes": total,
            "free_bytes": free,
            "pool_used_bytes": _mempool.used_bytes() if _mempool else 0,
        }
    except Exception:
        return {
            "available": False,
            "used_bytes": 0,
            "total_bytes": 0,
            "free_bytes": 0,
            "pool_used_bytes": 0,
        }


def free_gpu_memory(full: bool = False) -> None:
    """
    Free GPU memory.

    Args:
        full: If True, free all cached memory. If False, free only unused blocks.
    """
    if not HAS_CUPY:
        return

    if _mempool:
        if full:
            _mempool.free_all_blocks()
        else:
            _mempool.free_all_free()

    if _pinned_mempool and full:
        _pinned_mempool.free_all_blocks()


class ArrayBackend:
    """
    Context manager for temporarily switching array backend.

    Usage:
        with ArrayBackend("gpu") as xp:
            arr = xp.zeros((100, 100))
            result = some_operation(arr)
    """

    def __init__(self, backend: Backend):
        self.backend = backend
        self.xp = None

    def __enter__(self) -> Any:
        self.xp = get_array_module(self.backend)
        return self.xp

    def __exit__(self, *args) -> None:
        # Sync GPU on exit if using GPU
        if self.backend in ("gpu", "cupy"):
            sync_gpu()


def array_like_to_numpy(arr: Any) -> np.ndarray:
    """
    Convert any array-like to numpy.

    Handles: NumPy arrays, CuPy arrays, lists, tuples, pandas Series

    Args:
        arr: Array-like object

    Returns:
        NumPy array
    """
    if isinstance(arr, np.ndarray):
        return arr

    if HAS_CUPY and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)

    # Try pandas
    try:
        import pandas as pd

        if isinstance(arr, (pd.Series, pd.DataFrame)):
            return arr.values
    except ImportError:
        pass

    return np.asarray(arr)


def batch_to_gpu(
    arrays: list,
    max_memory_fraction: float = 0.8,
) -> tuple:
    """
    Transfer multiple arrays to GPU with memory checking.

    Args:
        arrays: List of NumPy arrays to transfer
        max_memory_fraction: Maximum fraction of GPU memory to use

    Returns:
        Tuple of (gpu_arrays, success)

    Note:
        Returns original arrays if transfer fails or GPU unavailable.
    """
    if not HAS_CUPY:
        return arrays, False

    # Check memory requirements
    total_bytes = sum(arr.nbytes for arr in arrays)
    mem_info = get_gpu_memory_info()

    if total_bytes > mem_info["free_bytes"] * max_memory_fraction:
        return arrays, False

    try:
        gpu_arrays = [cp.asarray(arr) for arr in arrays]
        return gpu_arrays, True
    except Exception:
        return arrays, False


def batch_to_cpu(arrays: list) -> list:
    """
    Transfer multiple arrays from GPU to CPU.

    Args:
        arrays: List of arrays (NumPy or CuPy)

    Returns:
        List of NumPy arrays
    """
    return [asnumpy(arr) for arr in arrays]


# =============================================================================
# GPU-Aware Convenience Functions
# =============================================================================
# These functions automatically use CuPy if the input array is on GPU,
# otherwise fall back to NumPy. This enables writing backend-agnostic code.


def xp_percentile(
    arr: ArrayLike,
    q: float | list | np.ndarray,
    axis: int | tuple | None = None,
) -> ArrayLike:
    """
    Compute percentile using appropriate backend based on input array.

    Uses CuPy if input is a CuPy array, NumPy otherwise.

    Args:
        arr: Input array
        q: Percentile(s) to compute (0-100)
        axis: Axis or axes along which to compute

    Returns:
        Percentile value(s), on same backend as input
    """
    xp = get_array_module_from_array(arr)
    return xp.percentile(arr, q, axis=axis)


def xp_median(
    arr: ArrayLike,
    axis: int | tuple | None = None,
) -> ArrayLike:
    """
    Compute median using appropriate backend based on input array.

    Args:
        arr: Input array
        axis: Axis or axes along which to compute median

    Returns:
        Median value(s), on same backend as input
    """
    xp = get_array_module_from_array(arr)
    return xp.median(arr, axis=axis)


def xp_mean(
    arr: ArrayLike,
    axis: int | tuple | None = None,
    dtype: Any | None = None,
) -> ArrayLike:
    """
    Compute mean using appropriate backend based on input array.

    Args:
        arr: Input array
        axis: Axis or axes along which to compute mean
        dtype: Type to use for computing mean

    Returns:
        Mean value(s), on same backend as input
    """
    xp = get_array_module_from_array(arr)
    return xp.mean(arr, axis=axis, dtype=dtype)


def xp_std(
    arr: ArrayLike,
    axis: int | tuple | None = None,
    ddof: int = 0,
) -> ArrayLike:
    """
    Compute standard deviation using appropriate backend based on input array.

    Args:
        arr: Input array
        axis: Axis or axes along which to compute std
        ddof: Delta degrees of freedom

    Returns:
        Std value(s), on same backend as input
    """
    xp = get_array_module_from_array(arr)
    return xp.std(arr, axis=axis, ddof=ddof)


def xp_sum(
    arr: ArrayLike,
    axis: int | tuple | None = None,
    dtype: Any | None = None,
) -> ArrayLike:
    """
    Compute sum using appropriate backend based on input array.

    Args:
        arr: Input array
        axis: Axis or axes along which to compute sum
        dtype: Type for the output

    Returns:
        Sum value(s), on same backend as input
    """
    xp = get_array_module_from_array(arr)
    return xp.sum(arr, axis=axis, dtype=dtype)


def xp_min(
    arr: ArrayLike,
    axis: int | tuple | None = None,
) -> ArrayLike:
    """
    Compute minimum using appropriate backend based on input array.

    Args:
        arr: Input array
        axis: Axis or axes along which to find minimum

    Returns:
        Min value(s), on same backend as input
    """
    xp = get_array_module_from_array(arr)
    return xp.min(arr, axis=axis)


def xp_max(
    arr: ArrayLike,
    axis: int | tuple | None = None,
) -> ArrayLike:
    """
    Compute maximum using appropriate backend based on input array.

    Args:
        arr: Input array
        axis: Axis or axes along which to find maximum

    Returns:
        Max value(s), on same backend as input
    """
    xp = get_array_module_from_array(arr)
    return xp.max(arr, axis=axis)


def xp_any(
    arr: ArrayLike,
    axis: int | tuple | None = None,
) -> ArrayLike:
    """
    Test whether any array element evaluates to True using appropriate backend.

    Args:
        arr: Input array
        axis: Axis or axes along which to test

    Returns:
        Boolean result, on same backend as input
    """
    xp = get_array_module_from_array(arr)
    return xp.any(arr, axis=axis)


def xp_clip(
    arr: ArrayLike,
    a_min: float | int | ArrayLike | None,
    a_max: float | int | ArrayLike | None,
    out: ArrayLike | None = None,
) -> ArrayLike:
    """
    Clip array values using appropriate backend based on input array.

    Args:
        arr: Input array
        a_min: Minimum value (or None for no minimum)
        a_max: Maximum value (or None for no maximum)
        out: Output array (must be same backend as input)

    Returns:
        Clipped array, on same backend as input
    """
    xp = get_array_module_from_array(arr)
    return xp.clip(arr, a_min, a_max, out=out)


@overload
def xp_unique(
    arr: ArrayLike,
    return_counts: Literal[False] = False,
    return_inverse: Literal[False] = False,
) -> ArrayLike: ...


@overload
def xp_unique(
    arr: ArrayLike,
    return_counts: bool = ...,
    return_inverse: bool = ...,
) -> ArrayLike | tuple: ...


def xp_unique(
    arr: ArrayLike,
    return_counts: bool = False,
    return_inverse: bool = False,
) -> ArrayLike | tuple:
    """
    Find unique elements using appropriate backend based on input array.

    Args:
        arr: Input array
        return_counts: If True, also return counts of each unique value
        return_inverse: If True, also return indices to reconstruct arr

    Returns:
        Unique values (and optionally counts/inverse), on same backend as input

    The overloads above matter: without them every caller gets
    ``ArrayLike | tuple`` even when it passes no flags, so ordinary array use
    (``labels[labels > 0]``) is reported as indexing a tuple.
    """
    xp = get_array_module_from_array(arr)
    return xp.unique(arr, return_counts=return_counts, return_inverse=return_inverse)


def xp_bincount(
    arr: ArrayLike,
    weights: ArrayLike | None = None,
    minlength: int = 0,
) -> ArrayLike:
    """
    Count occurrences of each value using appropriate backend.

    Args:
        arr: Input array of non-negative integers
        weights: Weights for each value (optional)
        minlength: Minimum number of bins

    Returns:
        Bin counts, on same backend as input
    """
    xp = get_array_module_from_array(arr)
    return xp.bincount(arr, weights=weights, minlength=minlength)


def xp_ndimage_label(
    binary_arr: ArrayLike,
    structure: ArrayLike | None = None,
) -> tuple:
    """
    Label connected components using appropriate backend.

    Uses cupyx.scipy.ndimage.label for CuPy arrays (GPU-accelerated),
    scipy.ndimage.label for NumPy arrays.

    Args:
        binary_arr: Binary input array
        structure: Structuring element defining connectivity

    Returns:
        Tuple of (labeled_array, num_features)
    """
    ndimage = get_scipy_ndimage(binary_arr)
    return ndimage.label(binary_arr, structure=structure)


# Alias for backward compatibility
CUPY_AVAILABLE = HAS_CUPY

# Per-thread page-locked staging buffers for host->device transfers.
# Tracking runs positions on worker threads, so the buffer must not be shared.
_PINNED = threading.local()
_PINNED_WARNED = False
# Page-locked memory is taken from the host and never paged out; one buffer is kept
# per worker thread. Inputs above this bound go straight to the device instead, so a
# single oversized volume cannot pin that much host RAM for the life of the thread.
PINNED_STAGING_MAX_BYTES = 4 << 30


def to_device_pinned(arr: np.ndarray) -> Any:
    """Copy ``arr`` to the GPU through a reused page-locked staging buffer.

    A pageable numpy array (what tifffile hands back) copies to the device at
    about 1 GB/s under WSL2/WDDM, which for a 1.38 GB mask volume is 1.3 s --
    several times the cost of the work that follows it. Filling a page-locked
    buffer runs at ~24 GB/s and the transfer out of it at ~58 GB/s, so the same
    volume lands in 0.08 s. The buffer is per-thread and reused across
    timepoints, so the page-locking cost is paid once rather than per frame.

    Falls back to a direct transfer (warning once) when pinned memory cannot be
    allocated -- the result is identical either way, only slower.
    """
    global _PINNED_WARNED
    cp = get_array_module("cupy")
    need = int(arr.nbytes)
    if need > PINNED_STAGING_MAX_BYTES:
        return cp.asarray(arr)
    try:
        mem = getattr(_PINNED, "mem", None)
        if mem is None or int(getattr(_PINNED, "nbytes", 0)) < need:
            # With headroom: page-locking costs 0.3-0.45 s a buffer whatever its size, and the
            # tracker's uploads (a frame's foreground) grow a little every frame, so an exact
            # fit re-locked on nearly every frame of a series.
            size = max(need, min(need + need // 2, PINNED_STAGING_MAX_BYTES))
            _PINNED.mem = None
            _PINNED.mem = cp.cuda.alloc_pinned_memory(size)
            _PINNED.nbytes = size
        host = np.frombuffer(_PINNED.mem, dtype=arr.dtype, count=arr.size).reshape(arr.shape)
        np.copyto(host, arr)
        # CuPy copies out of pinned memory ASYNCHRONOUSLY by default, and the next call
        # overwrites this same buffer -- so the transfer must finish before we return.
        return cp.asarray(host, blocking=True)
    except Exception as exc:  # pragma: no cover - needs a real GPU under memory pressure
        if not _PINNED_WARNED:
            _PINNED_WARNED = True
            _logger.warning(f"Pinned staging unavailable, falling back to a direct transfer: {exc}")
        return cp.asarray(arr)
