"""
Context Variables for BFS2 Request-Scoped Metadata.

This module provides context variables for propagating metadata through
the call stack without polluting function signatures.

Usage:
    from bfs2.utils.context import set_context, get_context, context_scope

    # Set context for current execution
    set_context(analysis_id="exp_001", position="Pos01")

    # Or use as context manager
    with context_scope(analysis_id="exp_001"):
        # All code here has access to analysis_id
        process_data()
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "set_context",
    "get_context",
    "get_current_context",  # Alias for get_context
    "clear_context",
    "context_scope",
    "ExecutionContext",
]


@dataclass
class ExecutionContext:
    """Container for execution context variables."""

    analysis_id: str = ""
    run_id: str = ""
    position: str = ""
    channel: str = ""
    timepoint: int = -1
    file_path: str = ""
    stage: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for logging."""
        result = {
            k: v
            for k, v in {
                "analysis_id": self.analysis_id,
                "run_id": self.run_id,
                "position": self.position,
                "channel": self.channel,
                "timepoint": self.timepoint if self.timepoint >= 0 else None,
                "file_path": self.file_path,
                "stage": self.stage,
            }.items()
            if v
        }
        result.update(self.extra)
        return result


# Global context variable
_context: ContextVar[ExecutionContext] = ContextVar(
    "bfs2_context", default=None
)


def get_context() -> ExecutionContext:
    """
    Get the current execution context.

    Returns:
        Current ExecutionContext instance
    """
    ctx = _context.get()
    if ctx is None:
        ctx = ExecutionContext()
        _context.set(ctx)
    return ctx


def set_context(
    analysis_id: str | None = None,
    run_id: str | None = None,
    position: str | None = None,
    channel: str | None = None,
    timepoint: int | None = None,
    file_path: str | None = None,
    stage: str | None = None,
    **extra: Any,
) -> ExecutionContext:
    """
    Set execution context variables.

    Only provided values are updated; existing values are preserved.

    Args:
        analysis_id: Analysis identifier
        run_id: Run identifier
        position: Current position being processed
        channel: Current channel being processed
        timepoint: Current timepoint being processed
        file_path: Current file being processed
        stage: Current pipeline stage
        **extra: Additional context key-value pairs

    Returns:
        Updated ExecutionContext instance
    """
    ctx = _context.get()
    if ctx is None:
        ctx = ExecutionContext()

    # Create new context with updates
    new_ctx = ExecutionContext(
        analysis_id=analysis_id if analysis_id is not None else ctx.analysis_id,
        run_id=run_id if run_id is not None else ctx.run_id,
        position=position if position is not None else ctx.position,
        channel=channel if channel is not None else ctx.channel,
        timepoint=timepoint if timepoint is not None else ctx.timepoint,
        file_path=file_path if file_path is not None else ctx.file_path,
        stage=stage if stage is not None else ctx.stage,
        extra={**ctx.extra, **extra},
    )

    _context.set(new_ctx)

    # Also bind to structlog if available
    try:
        from .logging_setup import bind_context

        bind_context(**new_ctx.to_dict())
    except ImportError:
        pass

    return new_ctx


def clear_context() -> None:
    """Reset execution context to defaults."""
    _context.set(ExecutionContext())

    try:
        from .logging_setup import clear_context as clear_log_context

        clear_log_context()
    except ImportError:
        pass


@contextmanager
def context_scope(
    analysis_id: str | None = None,
    run_id: str | None = None,
    position: str | None = None,
    channel: str | None = None,
    timepoint: int | None = None,
    file_path: str | None = None,
    stage: str | None = None,
    **extra: Any,
) -> Generator[ExecutionContext, None, None]:
    """
    Context manager for scoped context variables.

    Context is automatically restored when exiting the scope.

    Args:
        Same as set_context()

    Yields:
        ExecutionContext instance for the scope

    Example:
        with context_scope(position="Pos01", timepoint=5):
            process_frame()  # Has access to position and timepoint
        # Context restored to previous state
    """
    # Save current context
    previous = _context.get()

    try:
        # Set new context
        new_ctx = set_context(
            analysis_id=analysis_id,
            run_id=run_id,
            position=position,
            channel=channel,
            timepoint=timepoint,
            file_path=file_path,
            stage=stage,
            **extra,
        )
        yield new_ctx
    finally:
        # Restore previous context
        _context.set(previous)

        try:
            from .logging_setup import bind_context

            if previous is not None:
                bind_context(**previous.to_dict())
        except ImportError:
            pass


# Alias for backward compatibility
get_current_context = get_context
