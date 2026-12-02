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
import logging
import threading
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path

import psutil

__all__ = [
    "HOST_RAM",
    "HOST_RAM_SAFE_FRACTION",
    "HostRamBudget",
    "available_ram_bytes",
    "cgroup_headroom",
    "get_available_memory",
    "get_process_memory",
    "estimate_batch_size",
    "host_ram_budget_bytes",
    "memory_guard",
    "clear_memory",
    "planes_per_slab",
    "workers_for_budget",
]

# Check for CuPy. HAS_CUPY is the shared probe: cupy imports fine on a host
# with no usable device and only fails on the first kernel launch, so gating on
# the import made get_available_memory(gpu=True) report through a raise.
from bfs2.utils.xp import HAS_CUPY

try:
    import cupy as cp
except ImportError:
    cp = None

logger = logging.getLogger(__name__)

#: Fraction of the host RAM available right now that a preprocessing stage plans to
#: use -- the fraction extraction concurrency has always been tuned to (see
#: ``_auto_tune_extraction_concurrency``), so every stage sizes itself the same way.
HOST_RAM_SAFE_FRACTION = 0.6
#: Budget used when available RAM cannot be queried.
HOST_RAM_FALLBACK_BYTES = 8 * 1024**3

#: cgroup mount and this process's membership (``0::<path>`` on v2, ``<id>:memory:<path>`` on v1).
CGROUP_ROOT = Path("/sys/fs/cgroup")
PROC_SELF_CGROUP = Path("/proc/self/cgroup")
#: (subdirectory, limit, usage, reclaimable key of memory.stat) per cgroup version; v1's "no limit" is a huge number.
_CGROUP_FILES = (
    ("", "memory.max", "memory.current", "inactive_file"),
    ("memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
)


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() and int(text) < 1 << 60 else None


def _cgroup_dirs(sub: str) -> list[Path]:
    """This process's cgroup directory and its ancestors up to the mount root, deepest first (the root alone when
    the membership is unreadable or names a path not visible here, as in a container without a cgroup namespace)."""
    root = CGROUP_ROOT / sub if sub else CGROUP_ROOT
    rel = ""
    try:
        for line in PROC_SELF_CGROUP.read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            if (not sub and controllers == "") or (sub and sub in controllers.split(",")):
                rel = path.strip("/")
                break
    except (OSError, ValueError):
        rel = ""
    dirs = [root]
    for part in rel.split("/") if rel else []:
        dirs.append(dirs[-1] / part)
    return [d for d in reversed(dirs) if d.is_dir()]


def cgroup_headroom() -> int | None:
    """Bytes this process's cgroups can still take (limit - usage + inactive page cache), the least over the
    process's cgroup and its ancestors; None when none of them sets a limit."""
    least = None
    for sub, limit_name, usage_name, reclaim_key in _CGROUP_FILES:
        for d in _cgroup_dirs(sub):
            limit = _read_int(d / limit_name)
            if limit is None:
                continue
            usage = _read_int(d / usage_name) or 0
            reclaimable = 0
            try:
                for line in (d / "memory.stat").read_text().splitlines():
                    key, _, value = line.partition(" ")
                    if key == reclaim_key and value.strip().isdigit():
                        reclaimable = int(value)
            except OSError:
                pass
            headroom = max(0, limit - max(0, usage - reclaimable))
            least = headroom if least is None else min(least, headroom)
        if least is not None:
            return least
    return None


def available_ram_bytes() -> int:
    """Host RAM this process can still use. Under a cgroup memory limit (a container, a systemd service) psutil
    reports the HOST's available memory -- a Beaker job asking for 200 GiB on a 2 TB node read ~1.8 TB -- so
    psutil's figure is capped at the cgroup's headroom. Every RAM budget in bfs2 sizes itself from this."""
    available = int(psutil.virtual_memory().available)
    try:
        headroom = cgroup_headroom()
    except OSError:  # an unreadable cgroup directory (Path.is_dir raises PermissionError there)
        headroom = None
    return available if headroom is None else min(available, headroom)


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
        return available_ram_bytes()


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


def host_ram_budget_bytes(fraction: float = HOST_RAM_SAFE_FRACTION, fallback: int = HOST_RAM_FALLBACK_BYTES) -> int:
    """``fraction`` of the host RAM available right now; ``fallback`` when it cannot be queried."""
    try:
        return int(available_ram_bytes() * fraction)
    except Exception:
        return int(fallback)


def planes_per_slab(
    plane_bytes: int,
    budget_bytes: int,
    *,
    bytes_per_plane_byte: float = 1.0,
    align: int = 1,
    max_planes: int | None = None,
) -> int:
    """Planes in a z-slab whose working set fits ``budget_bytes``.

    A slab of ``n`` planes holds ``n * plane_bytes * bytes_per_plane_byte`` bytes
    (the stage's peak per input byte). The count is rounded DOWN to a multiple of
    ``align`` -- a stage whose arithmetic depends on how planes are grouped (CP3
    batches small planes in fixed groups) stays exact only on group boundaries --
    and is never below ``align``: one group always runs, over budget if it must.
    """
    align = max(1, int(align))
    per_plane = max(1.0, float(plane_bytes) * float(bytes_per_plane_byte))
    n = int(max(0, budget_bytes) // per_plane)
    if max_planes is not None:
        n = min(n, int(max_planes))
    return max(align, (n // align) * align)


def workers_for_budget(per_worker_bytes: int, max_workers: int, budget_bytes: int | None = None) -> int:
    """How many workers, each holding ``per_worker_bytes``, fit ``budget_bytes`` (at least 1, at most ``max_workers``)."""
    budget = host_ram_budget_bytes() if budget_bytes is None else int(budget_bytes)
    if per_worker_bytes <= 0:
        return max(1, int(max_workers))
    return max(1, min(int(max_workers), budget // int(per_worker_bytes)))


class HostRamBudget:
    """Process-wide byte semaphore that decides how many working sets are resident at once.

    ``reserve(nbytes)`` blocks until ``nbytes`` fit beside the other reservations.
    A reservation larger than the whole budget is admitted alone, so one volume too
    big for the budget still runs (serially) instead of deadlocking. The total is
    re-read from available RAM whenever nothing is reserved, since other processes'
    use moves between runs.
    """

    def __init__(self, fraction: float = HOST_RAM_SAFE_FRACTION, fallback: int = HOST_RAM_FALLBACK_BYTES) -> None:
        self.fraction = float(fraction)
        self.fallback = int(fallback)
        self._cond = threading.Condition()
        self._total = 0
        self._in_use = 0

    @property
    def total(self) -> int:
        with self._cond:
            if self._in_use == 0:
                self._total = max(1, host_ram_budget_bytes(self.fraction, self.fallback))
            return self._total

    @contextmanager
    def reserve(self, nbytes: int) -> Iterator[None]:
        with self._cond:
            while True:
                if self._in_use == 0:
                    self._total = max(1, host_ram_budget_bytes(self.fraction, self.fallback))
                want = max(1, min(int(nbytes), self._total))
                if self._in_use == 0 or self._in_use + want <= self._total:
                    break
                self._cond.wait()
            self._in_use += want
            if nbytes > self._total:
                logger.warning(
                    "a working set of ~%.1f GB exceeds the %.1f GB host-RAM budget; it runs alone",
                    nbytes / 1024**3,
                    self._total / 1024**3,
                )
        try:
            yield
        finally:
            with self._cond:
                self._in_use -= want
                self._cond.notify_all()


#: The one host-RAM budget preprocessing stages reserve from.
HOST_RAM = HostRamBudget()
