"""
Memory Management Utilities for BFS2.

This module provides tools for memory-aware batch processing,
helping prevent out-of-memory errors on both CPU and GPU.

Usage:
    from bfs2.utils.memory import (
        get_available_memory,
        estimate_batch_size,
        memory_guard,
    )

    # Get available memory
    cpu_mem = get_available_memory(gpu=False)
    gpu_mem = get_available_memory(gpu=True)

    # Estimate optimal batch size
    batch_size = estimate_batch_size(
        item_size_bytes=1024*1024,  # 1 MB per item
        available_memory=gpu_mem,
    )

    # Guard against OOM
    with memory_guard(threshold_gb=2.0):
        process_large_array(data)
"""

from __future__ import annotations

import gc
from collections.abc import Generator
from contextlib import contextmanager

import psutil

__all__ = [
    "get_available_memory",
    "get_process_memory",
    "estimate_batch_size",
    "memory_guard",
    "clear_memory",
]

# Check for CuPy. HAS_CUPY is the shared probe: cupy imports fine on a host
# with no usable device and only fails on the first kernel launch, so gating on
# the import made get_available_memory(gpu=True) report through a raise.
from bfs2.utils.xp import HAS_CUPY

try:
    import cupy as cp
except ImportError:
    cp = None


def get_available_memory(gpu: bool = False) -> int:
    """
    Get available memory in bytes.

    Args:
        gpu: If True, return GPU memory. If False, return CPU memory.

    Returns:
        Available memory in bytes
    """
    if gpu:
        if not HAS_CUPY:
            return 0
        try:
            device = cp.cuda.Device()
            free, total = device.mem_info
            return free
        except Exception:
            return 0
    else:
        return psutil.virtual_memory().available


def get_process_memory() -> dict:
    """
    Get current process memory usage.

    Returns:
        Dictionary with memory info:
        - rss_bytes: Resident set size
        - vms_bytes: Virtual memory size
        - percent: Percentage of system memory
    """
    try:
        process = psutil.Process()
        mem_info = process.memory_info()
        return {
            "rss_bytes": mem_info.rss,
            "vms_bytes": mem_info.vms,
            "percent": process.memory_percent(),
        }
    except Exception:
        return {
            "rss_bytes": 0,
            "vms_bytes": 0,
            "percent": 0.0,
        }


def estimate_batch_size(
    item_size_bytes: int,
    available_memory: int | None = None,
    memory_fraction: float = 0.7,
    min_batch: int = 1,
    max_batch: int = 1000,
    gpu: bool = False,
) -> int:
    """
    Estimate optimal batch size based on available memory.

    Args:
        item_size_bytes: Size of each item in bytes
        available_memory: Available memory (None = auto-detect)
        memory_fraction: Fraction of available memory to use
        min_batch: Minimum batch size
        max_batch: Maximum batch size
        gpu: Use GPU memory for calculation

    Returns:
        Recommended batch size
    """
    if available_memory is None:
        available_memory = get_available_memory(gpu=gpu)

    if available_memory <= 0 or item_size_bytes <= 0:
        return min_batch

    usable_memory = int(available_memory * memory_fraction)
    estimated = usable_memory // item_size_bytes

    return max(min_batch, min(max_batch, estimated))


def estimate_array_memory(
    shape: tuple,
    dtype: str = "float32",
    overhead_factor: float = 1.2,
) -> int:
    """
    Estimate memory required for an array.

    Args:
        shape: Array shape
        dtype: Data type string
        overhead_factor: Multiplier for memory overhead

    Returns:
        Estimated memory in bytes
    """
    import numpy as np

    dtype_obj = np.dtype(dtype)
    element_count = 1
    for dim in shape:
        element_count *= dim

    base_size = element_count * dtype_obj.itemsize
    return int(base_size * overhead_factor)


def clear_memory(gpu: bool = True, gc_collect: bool = True) -> None:
    """
    Clear memory caches.

    Args:
        gpu: Clear GPU memory pool
        gc_collect: Run garbage collection
    """
    if gc_collect:
        gc.collect()

    if gpu and HAS_CUPY:
        try:
            mempool = cp.get_default_memory_pool()
            mempool.free_all_blocks()

            pinned_mempool = cp.get_default_pinned_memory_pool()
            pinned_mempool.free_all_blocks()
        except Exception:
            pass


@contextmanager
def memory_guard(
    threshold_gb: float = 1.0,
    gpu: bool = False,
    action: str = "warn",
) -> Generator[None]:
    """
    Context manager that monitors memory usage.

    Args:
        threshold_gb: Memory threshold in GB
        gpu: Monitor GPU memory
        action: Action on threshold breach ("warn", "raise", "clear")

    Raises:
        MemoryError: If action is "raise" and threshold breached

    Usage:
        with memory_guard(threshold_gb=2.0, gpu=True, action="clear"):
            process_large_data()
    """
    import warnings

    threshold_bytes = int(threshold_gb * 1024**3)
    initial_memory = get_available_memory(gpu=gpu)

    try:
        yield
    finally:
        final_memory = get_available_memory(gpu=gpu)
        memory_used = initial_memory - final_memory

        if memory_used > threshold_bytes:
            message = f"Memory usage ({memory_used / 1024**3:.2f} GB) exceeded threshold ({threshold_gb:.2f} GB)"

            if action == "raise":
                raise MemoryError(message)
            elif action == "clear":
                warnings.warn(message, stacklevel=2)
                clear_memory(gpu=gpu)
            else:  # "warn"
                warnings.warn(message, stacklevel=2)


class MemoryTracker:
    """
    Track memory usage over time.

    Usage:
        tracker = MemoryTracker(gpu=True)
        tracker.snapshot("before_load")
        data = load_data()
        tracker.snapshot("after_load")
        tracker.report()
    """

    def __init__(self, gpu: bool = False):
        self.gpu = gpu
        self.snapshots: dict = {}

    def snapshot(self, name: str) -> int:
        """
        Take a memory snapshot.

        Args:
            name: Snapshot name

        Returns:
            Current available memory in bytes
        """
        memory = get_available_memory(gpu=self.gpu)
        self.snapshots[name] = memory
        return memory

    def diff(self, name1: str, name2: str) -> int:
        """
        Get memory difference between snapshots.

        Args:
            name1: First snapshot name
            name2: Second snapshot name

        Returns:
            Memory difference in bytes (positive = memory freed)
        """
        return self.snapshots.get(name1, 0) - self.snapshots.get(name2, 0)

    def report(self) -> str:
        """
        Generate a memory report.

        Returns:
            Formatted report string
        """
        lines = ["Memory Report:"]
        prev_mem = None
        prev_name = None

        for name, mem in self.snapshots.items():
            mem_gb = mem / 1024**3
            lines.append(f"  {name}: {mem_gb:.2f} GB available")

            if prev_mem is not None:
                diff = prev_mem - mem
                diff_mb = diff / 1024**2
                sign = "+" if diff > 0 else ""
                lines.append(f"    ({sign}{diff_mb:.1f} MB since {prev_name})")

            prev_mem = mem
            prev_name = name

        return "\n".join(lines)
