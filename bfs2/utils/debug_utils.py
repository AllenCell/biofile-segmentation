"""
Debug utilities for verbose logging and performance timing.

Provides decorators and helper functions for comprehensive execution tracing
with wall-clock timestamps, durations, and performance metrics.
"""

import functools
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def get_timestamp() -> str:
    """Get current wall-clock timestamp in HH:MM:SS.mmm format."""
    return time.strftime('%H:%M:%S') + f'.{int((time.time() % 1) * 1000):03d}'


def log_timing(operation_name: str, debug_mode: bool = True):
    """Decorator to log operation timing with wall-clock timestamps.

    Parameters
    ----------
    operation_name : str
        Name of the operation being timed
    debug_mode : bool, optional
        Whether debug logging is enabled, by default True

    Examples
    --------
    @log_timing("Loading BioImage")
    def load_image(path):
        return BioImage(path)
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            if not debug_mode:
                return func(*args, **kwargs)

            start_time = time.time()
            start_timestamp = get_timestamp()
            logger.info(f"[{start_timestamp}] START: {operation_name}")

            try:
                result = func(*args, **kwargs)
                elapsed = time.time() - start_time
                end_timestamp = get_timestamp()
                logger.info(f"[{end_timestamp}] END: {operation_name} (took {elapsed:.2f}s)")
                return result
            except Exception as e:
                elapsed = time.time() - start_time
                end_timestamp = get_timestamp()
                logger.error(f"[{end_timestamp}] FAILED: {operation_name} after {elapsed:.2f}s: {e}")
                raise
        return wrapper
    return decorator


def log_step(operation_name: str, debug_mode: bool = True):
    """Log a processing step with timestamp.

    Parameters
    ----------
    operation_name : str
        Name of the operation
    debug_mode : bool
        Whether debug logging is enabled
    """
    if debug_mode:
        timestamp = get_timestamp()
        logger.info(f"[{timestamp}] {operation_name}")


def log_file_io(operation: str, file_path: Path, file_size_mb: float | None = None,
                duration: float | None = None, debug_mode: bool = True):
    """Log file I/O operation with throughput.

    Parameters
    ----------
    operation : str
        Operation name ("Reading", "Writing", etc.)
    file_path : Path
        Path to file
    file_size_mb : float, optional
        File size in MB
    duration : float, optional
        Operation duration in seconds
    debug_mode : bool
        Whether debug logging is enabled
    """
    if not debug_mode:
        return

    timestamp = get_timestamp()
    msg = f"[{timestamp}] {operation}: {file_path.name}"

    if file_size_mb and duration and duration > 0:
        throughput = file_size_mb / duration
        msg += f" ({file_size_mb:.1f} MB in {duration:.2f}s, {throughput:.1f} MB/s)"
    elif file_size_mb:
        msg += f" ({file_size_mb:.1f} MB)"
    elif duration:
        msg += f" (took {duration:.2f}s)"

    logger.info(msg)


def log_array_operation(operation: str, array_shape: tuple, dtype: str,
                         duration: float | None = None, debug_mode: bool = True):
    """Log array/image processing operation.

    Parameters
    ----------
    operation : str
        Operation name
    array_shape : tuple
        Shape of the array
    dtype : str
        Data type of array
    duration : float, optional
        Operation duration in seconds
    debug_mode : bool
        Whether debug logging is enabled
    """
    if not debug_mode:
        return

    timestamp = get_timestamp()
    msg = f"[{timestamp}] {operation}: shape={array_shape}, dtype={dtype}"

    if duration:
        msg += f" (took {duration:.2f}s)"

    logger.info(msg)


def log_subprocess(command: str, return_code: int, duration: float, debug_mode: bool = True):
    """Log subprocess execution.

    Parameters
    ----------
    command : str
        Command executed
    return_code : int
        Exit code
    duration : float
        Execution duration in seconds
    debug_mode : bool
        Whether debug logging is enabled
    """
    if not debug_mode:
        return

    timestamp = get_timestamp()
    status = "SUCCESS" if return_code == 0 else f"FAILED (exit code {return_code})"
    logger.info(f"[{timestamp}] Subprocess {status}: {command} (took {duration:.2f}s)")


class PerformanceTimer:
    """Context manager for timing operations.

    Examples
    --------
    with PerformanceTimer("Loading data", debug_mode=True) as timer:
        data = load_large_file()
    # Automatically logs timing on exit
    """

    def __init__(self, operation_name: str, debug_mode: bool = True):
        self.operation_name = operation_name
        self.debug_mode = debug_mode
        self.start_time = None
        self.start_timestamp = None

    def __enter__(self):
        if self.debug_mode:
            self.start_time = time.time()
            self.start_timestamp = get_timestamp()
            logger.info(f"[{self.start_timestamp}] START: {self.operation_name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.debug_mode:
            elapsed = time.time() - self.start_time
            end_timestamp = get_timestamp()

            if exc_type is None:
                logger.info(f"[{end_timestamp}] END: {self.operation_name} (took {elapsed:.2f}s)")
            else:
                logger.error(f"[{end_timestamp}] FAILED: {self.operation_name} after {elapsed:.2f}s: {exc_val}")

        return False  # Don't suppress exceptions


class BatchProgressLogger:
    """Log progress for batch operations with timing.

    Examples
    --------
    progress = BatchProgressLogger("Extracting frames", total=100, debug_mode=True)
    for i in range(100):
        # Do work
        progress.update(1)
    progress.finish()
    """

    def __init__(self, operation_name: str, total: int, debug_mode: bool = True, log_interval: int = 10):
        self.operation_name = operation_name
        self.total = total
        self.debug_mode = debug_mode
        self.log_interval = log_interval
        self.completed = 0
        self.start_time = time.time() if debug_mode else None
        self.start_timestamp = get_timestamp() if debug_mode else None

        if self.debug_mode:
            logger.info(f"[{self.start_timestamp}] START BATCH: {operation_name} ({total} items)")

    def update(self, count: int = 1):
        """Update progress counter."""
        if not self.debug_mode:
            return

        self.completed += count

        # Log at intervals or at completion
        if self.completed % self.log_interval == 0 or self.completed == self.total:
            elapsed = time.time() - self.start_time
            rate = self.completed / elapsed if elapsed > 0 else 0
            timestamp = get_timestamp()
            logger.info(f"[{timestamp}] PROGRESS: {self.operation_name} - {self.completed}/{self.total} ({rate:.1f} items/s)")

    def finish(self):
        """Log completion."""
        if not self.debug_mode:
            return

        elapsed = time.time() - self.start_time
        timestamp = get_timestamp()
        rate = self.completed / elapsed if elapsed > 0 else 0
        logger.info(f"[{timestamp}] COMPLETE BATCH: {self.operation_name} - {self.completed}/{self.total} in {elapsed:.2f}s ({rate:.1f} items/s)")
