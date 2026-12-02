"""One shared TensorRT logger for the whole process.

TensorRT keeps a single process-wide logger: the first one handed to a builder or
runtime wins, and every later ``trt.Logger`` instance triggers "The logger passed
into createInfer... differs from one already registered" on the console. Each
engine module and builder used to create its own, so every engine load printed it.
"""

from __future__ import annotations

import threading
from typing import Any

_logger: Any = None
_lock = threading.Lock()


def get_trt_logger() -> Any:
    """Return the shared ``trt.Logger`` (WARNING level), creating it on first use."""
    global _logger
    with _lock:
        if _logger is None:
            from bfs2.utils.trt_import import import_tensorrt

            trt = import_tensorrt()

            _logger = trt.Logger(trt.Logger.WARNING)
        return _logger
