"""
Structured Logging Configuration for BFS2.

This module provides a unified logging system using structlog that outputs:
- JSONL to disk for machine parsing and analytics
- Colored text to console for developer experience

Usage:
    from bfs2.utils.logging_setup import configure_logging, get_logger

    configure_logging(log_dir=Path("project/logs"))
    log = get_logger()
    log.info("Processing started", file_count=10)
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# Check if structlog is available (optional dependency)
try:
    import structlog
    from structlog.typing import EventDict, WrappedLogger

    HAS_STRUCTLOG = True
except ImportError:
    HAS_STRUCTLOG = False
    structlog = None

__all__ = [
    "configure_logging",
    "get_logger",
    "HAS_STRUCTLOG",
]

# Global state
_configured = False
_log_file_path: Path | None = None

# Marks handlers installed by configure_logging so repeated calls (e.g. every
# Streamlit rerun) can replace our own handlers without stacking duplicates or
# touching handlers owned by the user, pytest, or third-party libraries.
_BFS2_HANDLER_ATTR = "_bfs2_managed"


def _remove_bfs2_handlers(root_logger: logging.Logger) -> None:
    """Remove (and close) handlers previously installed by configure_logging."""
    for handler in list(root_logger.handlers):
        if getattr(handler, _BFS2_HANDLER_ATTR, False):
            try:
                handler.close()
            finally:
                root_logger.removeHandler(handler)


def _add_timestamp(logger: WrappedLogger, method_name: str, event_dict: EventDict) -> EventDict:
    """Add ISO timestamp to log events."""
    event_dict["timestamp"] = datetime.now().isoformat()
    return event_dict


class JSONLFileWriter:
    """Write JSONL logs to a file with rotation support."""

    def __init__(self, log_dir: Path, prefix: str = "bfs2"):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = self.log_dir / f"{prefix}_{timestamp}.jsonl"
        self._file = None

    def __call__(self, logger: Any, method_name: str, event_dict: EventDict) -> str:
        """Write event to JSONL file and return formatted string."""
        import json

        # Serialize to JSON
        try:
            line = json.dumps(event_dict, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            line = json.dumps({"event": str(event_dict), "error": "serialization_failed"})

        # Write to file
        if self._file is None:
            self._file = open(self.log_path, "a", encoding="utf-8")

        self._file.write(line + "\n")
        self._file.flush()

        return line

    def close(self):
        """Close the log file."""
        if self._file is not None:
            self._file.close()
            self._file = None


def configure_logging(
    log_dir: Path | None = None,
    level: str = "INFO",
    json_output: bool = True,
    console_output: bool = True,
    console_colors: bool = True,
) -> Path | None:
    """
    Configure structured logging for BFS2.

    Args:
        log_dir: Directory for JSONL log files. If None, file logging disabled.
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        json_output: Enable JSONL file output
        console_output: Enable console output
        console_colors: Enable colored console output

    Returns:
        Path to log file if json_output enabled, None otherwise
    """
    global _configured, _log_file_path
    _log_file_path = None

    if not HAS_STRUCTLOG:
        # Fall back to standard logging
        logging.basicConfig(
            level=getattr(logging, level.upper()),
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        _configured = True
        return None

    # Build processor chain. add_logger_name (stdlib) records a clean string
    # logger name for BOTH structlog and foreign stdlib records once structlog
    # is bridged through ProcessorFormatter; the old _add_logger_name stored the
    # logger object repr and left foreign records' name null.
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.PositionalArgumentsFormatter(),
        _add_timestamp,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    # Route structlog through the stdlib root logger (NOT PrintLoggerFactory) so
    # structlog.get_logger(...) records flow through the same handlers as stdlib
    # logging.getLogger(...) — including the JSONL FileHandler below. The chain
    # ends in wrap_for_formatter so the per-handler ProcessorFormatters do the
    # final rendering; stdlib level/handlers do the filtering (so the
    # filtering-bound-logger wrapper is replaced by stdlib.BoundLogger). Without
    # this bridge, structlog records were printed straight to stdout and never
    # reached the file handler, leaving the *.jsonl empty.
    structlog.configure(
        processors=shared_processors + [structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure stdlib root logger handlers. With structlog now bridged through
    # stdlib (above), BOTH structlog.get_logger(...) and stdlib
    # logging.getLogger(__name__) records flow through these handlers. Without a
    # console StreamHandler here, attaching the file handler below would silence
    # the terminal entirely (the root handler disables Python's last-resort
    # stderr fallback).
    level_value = getattr(logging, level.upper())
    root_logger = logging.getLogger()
    _remove_bfs2_handlers(root_logger)  # idempotent across Streamlit reruns
    root_logger.setLevel(level_value)
    # Reset the bfs2 namespace level so a prior set_console_level("DEBUG") doesn't
    # leak across reruns — set_console_level (called right after configure_logging
    # on every rerun) re-applies the current Debug Mode level from here.
    logging.getLogger("bfs2").setLevel(logging.NOTSET)

    # Console handler so stdlib (and foreign) records render to the terminal.
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level_value)
        if console_colors:
            console_render: Any = structlog.dev.ConsoleRenderer(
                colors=True,
                exception_formatter=structlog.dev.plain_traceback,
            )
        else:
            console_render = structlog.processors.JSONRenderer()
        console_handler.setFormatter(
            structlog.stdlib.ProcessorFormatter(
                processor=console_render,
                foreign_pre_chain=shared_processors,
            )
        )
        setattr(console_handler, _BFS2_HANDLER_ATTR, True)
        root_logger.addHandler(console_handler)

    # Set up JSONL file logging if requested.
    if json_output and log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        _log_file_path = log_dir / f"bfs2_{timestamp}.jsonl"

        file_handler = logging.FileHandler(_log_file_path, encoding="utf-8")
        file_handler.setLevel(level_value)
        file_handler.setFormatter(
            structlog.stdlib.ProcessorFormatter(
                processor=structlog.processors.JSONRenderer(),
                foreign_pre_chain=shared_processors,
            )
        )
        setattr(file_handler, _BFS2_HANDLER_ATTR, True)
        root_logger.addHandler(file_handler)

    _configured = True
    return _log_file_path


def set_console_level(level: str | int) -> None:
    """Set the console handler's level, leaving the JSONL file handler alone.

    Lets the Streamlit "Debug Mode" toggle control terminal verbosity without
    losing anything from the on-disk log: ``DEBUG`` shows the full ``logger.debug``
    diagnostics + info + errors on the console, ``INFO`` shows info + errors, and
    ``WARNING`` quiets info-level chatter (fast, no per-rerun flood) while still
    surfacing warnings/errors. The file handler keeps its configured level.

    Because ``configure_logging`` sets the root logger to ``INFO``, a ``DEBUG``
    record would be dropped at the logger before ever reaching the console handler.
    So also lower the ``bfs2`` logger namespace to match (never above ``INFO``), so
    our own debug lines pass the logger check and hit the console — while
    third-party loggers stay at the root's ``INFO`` and don't flood the terminal.
    Idempotent and safe to call on every rerun.
    """
    lvl = getattr(logging, level.upper()) if isinstance(level, str) else level
    for handler in logging.getLogger().handlers:
        # the console handler is our stdout StreamHandler; the file handler is a
        # FileHandler (a StreamHandler subclass) — exclude it so the log file keeps INFO.
        if (
            getattr(handler, _BFS2_HANDLER_ATTR, False)
            and isinstance(handler, logging.StreamHandler)
            and not isinstance(handler, logging.FileHandler)
        ):
            handler.setLevel(lvl)
    # Let our own DEBUG records through the logger-level filter without opening the
    # gate for third-party DEBUG spam. Capped at INFO so the JSONL file (INFO) and
    # the debug-off console (WARNING) keep emitting our info lines as before.
    logging.getLogger("bfs2").setLevel(min(lvl, logging.INFO))


def get_logger(name: str | None = None) -> Any:
    """
    Get a structured logger instance.

    Args:
        name: Logger name (defaults to caller's module)

    Returns:
        Configured logger instance
    """
    global _configured

    if not _configured:
        # Auto-configure with defaults if not yet configured
        configure_logging()

    if HAS_STRUCTLOG:
        return structlog.get_logger(name)
    else:
        return logging.getLogger(name)


def bind_context(**kwargs: Any) -> None:
    """
    Bind context variables to all subsequent log calls.

    Args:
        **kwargs: Key-value pairs to bind (e.g., analysis_id="abc123")

    Example:
        bind_context(analysis_id="exp_001", position="Pos01")
        log.info("Processing started")  # Will include analysis_id and position
    """
    if HAS_STRUCTLOG:
        structlog.contextvars.bind_contextvars(**kwargs)


def clear_context() -> None:
    """Clear all bound context variables."""
    if HAS_STRUCTLOG:
        structlog.contextvars.clear_contextvars()


def unbind_context(*keys: str) -> None:
    """
    Unbind specific context variables.

    Args:
        *keys: Variable names to unbind
    """
    if HAS_STRUCTLOG:
        structlog.contextvars.unbind_contextvars(*keys)
