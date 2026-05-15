"""
Stop flag utility for graceful processing interruption.

Uses a file-based flag that can be set from the UI and checked by
processing loops. This works across threads and processes.
"""

from __future__ import annotations

import time
from pathlib import Path
from threading import Lock

# Default location for stop flag file
_DEFAULT_FLAG_DIR = Path.home() / ".bfs2"
_FLAG_FILENAME = ".stop_requested"

_lock = Lock()


def get_flag_path(project_root: Path | str | None = None) -> Path:
    """Get the path to the stop flag file."""
    if project_root:
        flag_dir = Path(project_root)
    else:
        flag_dir = _DEFAULT_FLAG_DIR
    flag_dir.mkdir(parents=True, exist_ok=True)
    return flag_dir / _FLAG_FILENAME


def request_stop(project_root: Path | str | None = None) -> None:
    """Request processing to stop by creating the flag file."""
    with _lock:
        flag_path = get_flag_path(project_root)
        flag_path.write_text(str(time.time()))


def clear_stop(project_root: Path | str | None = None) -> None:
    """Clear the stop request flag."""
    with _lock:
        flag_path = get_flag_path(project_root)
        if flag_path.exists():
            flag_path.unlink()


def is_stop_requested(project_root: Path | str | None = None) -> bool:
    """Check if a stop has been requested."""
    flag_path = get_flag_path(project_root)
    return flag_path.exists()


def check_stop_and_raise(
    project_root: Path | str | None = None,
    message: str = "Processing stopped by user request"
) -> None:
    """Check if stop requested and raise StopProcessing if so."""
    if is_stop_requested(project_root):
        raise StopProcessing(message)


class StopProcessing(Exception):
    """Exception raised when processing is stopped by user request."""
    pass


class StopChecker:
    """
    Context manager and callable for checking stop flags.

    Usage:
        # As context manager (clears flag on exit)
        with StopChecker(project_root) as checker:
            for item in items:
                checker()  # Raises StopProcessing if flag set
                process(item)

        # As standalone checker
        checker = StopChecker(project_root)
        if checker.should_stop():
            return
    """

    def __init__(self, project_root: Path | str | None = None):
        self.project_root = project_root
        self._stopped = False

    def __enter__(self):
        # Clear any stale stop flags when starting
        clear_stop(self.project_root)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Clear the flag when done
        clear_stop(self.project_root)
        return False

    def __call__(self, message: str = "Processing stopped by user request"):
        """Check stop flag and raise if set."""
        if self.should_stop():
            self._stopped = True
            raise StopProcessing(message)

    def should_stop(self) -> bool:
        """Check if stop has been requested without raising."""
        return is_stop_requested(self.project_root)

    @property
    def stopped(self) -> bool:
        """Check if this checker triggered a stop."""
        return self._stopped
