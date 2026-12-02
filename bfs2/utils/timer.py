"""
Performance Timer Context Manager for BFS2.

This module provides a context manager for timing operations with
automatic logging and metrics collection.

Usage:
    from bfs2.utils.timer import performance_timer, timed

    # As context manager
    with performance_timer("segmentation", channel="DAPI"):
        run_segmentation()

    # As decorator
    @timed("feature_extraction")
    def extract_features():
        ...
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import datetime
from typing import Any, TypeVar, cast

import psutil

from .performance_tracker import PerformanceEvent, get_tracker

__all__ = [
    "performance_timer",
    "timed",
    "TimingResult",
]

# Try to import GPU memory utilities. HAS_CUPY is the shared probe: cupy
# imports fine on a host with no usable device and only fails on the first
# kernel launch.
from bfs2.utils.xp import HAS_CUPY

try:
    import cupy as cp
except ImportError:
    cp = None


class TimingResult:
    """Result from a timed operation."""

    def __init__(
        self,
        operation: str,
        duration_s: float,
        start_time: str,
        end_time: str,
        memory_mb: float | None = None,
        gpu_memory_mb: float | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self.operation = operation
        self.duration_s = duration_s
        self.start_time = start_time
        self.end_time = end_time
        self.memory_mb = memory_mb
        self.gpu_memory_mb = gpu_memory_mb
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        return f"TimingResult({self.operation}, {self.duration_s:.4f}s)"


def _get_memory_mb() -> float:
    """Get current process memory usage in MB."""
    try:
        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0


def _get_gpu_memory_mb() -> float | None:
    """Get current GPU memory usage in MB."""
    if not HAS_CUPY:
        return None
    try:
        mempool = cp.get_default_memory_pool()
        return mempool.used_bytes() / (1024 * 1024)
    except Exception:
        return None


@contextmanager
def performance_timer(
    operation: str,
    log_level: str = "info",
    track_memory: bool = True,
    track_gpu_memory: bool = True,
    **metadata: Any,
) -> Generator[TimingResult]:
    """
    Context manager for timing operations with logging and tracking.

    Args:
        operation: Name of the operation being timed
        log_level: Log level for the completion message
        track_memory: Track CPU memory usage
        track_gpu_memory: Track GPU memory usage
        **metadata: Additional metadata to include in logs/metrics

    Yields:
        TimingResult object (populated after context exits)

    Example:
        with performance_timer("segmentation", channel="DAPI") as timing:
            result = run_segmentation()
        print(f"Took {timing.duration_s:.2f}s")
    """
    # Get logger (lazily to avoid circular imports)
    try:
        from .logging_setup import get_logger

        log = get_logger(__name__)
    except ImportError:
        import logging

        log = logging.getLogger(__name__)

    # Extract scene and timepoint from metadata as first-class fields
    scene = str(metadata.pop("scene", ""))
    timepoint = str(metadata.pop("timepoint", ""))

    # Record start state
    start_time = datetime.now()
    start_time_str = start_time.isoformat()
    start_perf = time.perf_counter()
    start_memory = _get_memory_mb() if track_memory else None
    start_gpu = _get_gpu_memory_mb() if track_gpu_memory else None

    # Create result object (will be populated after context exits)
    result = TimingResult(
        operation=operation,
        duration_s=0.0,
        start_time=start_time_str,
        end_time="",
        metadata=metadata,
    )

    _success = True
    try:
        yield result
    except BaseException:
        _success = False
        raise
    finally:
        # Record end state
        end_time = datetime.now()
        end_time_str = end_time.isoformat()
        end_perf = time.perf_counter()
        duration = end_perf - start_perf

        # Calculate memory delta
        memory_mb = None
        if track_memory and start_memory is not None:
            end_memory = _get_memory_mb()
            memory_mb = end_memory - start_memory

        gpu_memory_mb = None
        if track_gpu_memory and start_gpu is not None:
            end_gpu = _get_gpu_memory_mb()
            if end_gpu is not None:
                gpu_memory_mb = end_gpu - start_gpu

        # Update result
        result.duration_s = duration
        result.end_time = end_time_str
        result.memory_mb = memory_mb
        result.gpu_memory_mb = gpu_memory_mb

        # Log the completion or failure
        if _success:
            log_fn = getattr(log, log_level, log.info)
            status = "completed"
        else:
            log_fn = getattr(log, "error", log.error)
            status = "failed"

        # Build log message (compatible with both structlog and standard logging)
        log_parts = [f"{operation} {status} in {duration:.4f}s"]
        if memory_mb is not None:
            log_parts.append(f"mem_delta={memory_mb:.2f}MB")
        if gpu_memory_mb is not None:
            log_parts.append(f"gpu_mem_delta={gpu_memory_mb:.2f}MB")
        if scene:
            log_parts.append(f"scene={scene}")
        if timepoint:
            log_parts.append(f"timepoint={timepoint}")
        if metadata:
            meta_str = ", ".join(f"{k}={v}" for k, v in metadata.items())
            log_parts.append(meta_str)

        log_fn(" | ".join(log_parts))

        # Record in performance tracker
        tracker = get_tracker()
        event = PerformanceEvent(
            operation=operation,
            duration_s=duration,
            start_time=start_time_str,
            end_time=end_time_str,
            scene=scene,
            timepoint=timepoint,
            success=_success,
            memory_mb=memory_mb,
            gpu_memory_mb=gpu_memory_mb,
            metadata=metadata,
        )
        tracker.record(event)


# Type variable for preserving function signatures
F = TypeVar("F", bound=Callable[..., Any])


def timed(
    operation: str | None = None,
    log_level: str = "info",
    track_memory: bool = False,
    track_gpu_memory: bool = False,
) -> Callable[[F], F]:
    """
    Decorator for timing function execution.

    Args:
        operation: Operation name (defaults to function name)
        log_level: Log level for the completion message
        track_memory: Track CPU memory usage
        track_gpu_memory: Track GPU memory usage

    Returns:
        Decorated function

    Example:
        @timed("feature_extraction")
        def extract_features(masks, raw):
            ...

        @timed()  # Uses function name as operation
        def process_timepoint():
            ...
    """

    def decorator(func: F) -> F:
        op_name = operation or func.__name__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with performance_timer(
                op_name,
                log_level=log_level,
                track_memory=track_memory,
                track_gpu_memory=track_gpu_memory,
            ):
                return func(*args, **kwargs)

        return cast(F, wrapper)

    return decorator
