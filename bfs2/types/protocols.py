"""
Type Protocols for BFS2 Callbacks and Interfaces.

These protocols define the expected signatures for callbacks used throughout
the codebase, enabling type-safe callback handling without tight coupling.

Usage:
    from bfs2.types.protocols import ProgressCallback

    def my_progress_handler(stage: str, current: int, total: int, message: str) -> None:
        print(f"{stage}: {current}/{total} - {message}")

    run_segmentation(request, progress_callback=my_progress_handler)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, runtime_checkable

__all__ = [
    "ProgressCallback",
    "OutputCallback",
    "StageCallback",
    "ErrorCallback",
    "ProgressCallbackType",
    "OutputCallbackType",
    "StageCallbackType",
    "ErrorCallbackType",
    "null_progress_callback",
    "null_output_callback",
    "print_progress_callback",
    "print_output_callback",
]


@runtime_checkable
class ProgressCallback(Protocol):
    """
    Protocol for progress reporting callbacks.

    This is the standard callback signature used throughout BFS2 for
    reporting progress during long-running operations.

    Args:
        stage: Name of the current stage (e.g., "segmentation", "tracking")
        current: Current progress value (e.g., current timepoint)
        total: Total expected value (e.g., total timepoints)
        message: Optional human-readable message
    """

    def __call__(
        self,
        stage: str,
        current: int,
        total: int,
        message: str = "",
    ) -> None:
        """Report progress."""
        ...


@runtime_checkable
class OutputCallback(Protocol):
    """
    Protocol for output/log message callbacks.

    Used for streaming log messages to UIs or external systems.

    Args:
        message: The message to output
        level: Log level (debug, info, warning, error)
    """

    def __call__(
        self,
        message: str,
        level: str = "info",
    ) -> None:
        """Output a message."""
        ...


@runtime_checkable
class StageCallback(Protocol):
    """
    Protocol for stage lifecycle callbacks.

    Called when stages start/complete/fail.

    Args:
        stage: Name of the stage
        event: Event type (started, completed, failed)
        details: Optional details about the event
    """

    def __call__(
        self,
        stage: str,
        event: str,
        details: dict | None = None,
    ) -> None:
        """Handle stage lifecycle event."""
        ...


@runtime_checkable
class ErrorCallback(Protocol):
    """
    Protocol for error handling callbacks.

    Called when errors occur during processing.

    Args:
        error: The exception that occurred
        stage: Stage where error occurred
        context: Additional context about the error
    """

    def __call__(
        self,
        error: Exception,
        stage: str,
        context: dict | None = None,
    ) -> None:
        """Handle an error."""
        ...


# Type aliases for common callback patterns
ProgressCallbackType = Callable[[str, int, int, str], None] | None
# One argument, not two: every call site in the tree passes a single message
# string, and every implementation takes one. The two-parameter form would
# have raised TypeError on the first call.
OutputCallbackType = Callable[[str], None] | None
StageCallbackType = Callable[[str, str, dict | None], None] | None
ErrorCallbackType = Callable[[Exception, str, dict | None], None] | None


def null_progress_callback(stage: str, current: int, total: int, message: str = "") -> None:
    """No-op progress callback for when callbacks are disabled."""
    pass


def null_output_callback(message: str, level: str = "info") -> None:
    """No-op output callback for when callbacks are disabled."""
    pass


def print_progress_callback(stage: str, current: int, total: int, message: str = "") -> None:
    """Simple progress callback that prints to stdout."""
    pct = (current / total * 100) if total > 0 else 0
    msg = f"[{stage}] {current}/{total} ({pct:.1f}%)"
    if message:
        msg += f" - {message}"
    print(msg)


def print_output_callback(message: str, level: str = "info") -> None:
    """Simple output callback that prints to stdout."""
    print(f"[{level.upper()}] {message}")
