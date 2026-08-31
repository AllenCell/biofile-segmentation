"""Retry zarr's local-store atomic write past transient Windows lock errors.

zarr-python writes every key by streaming into ``<key>.<uuid4>.partial`` and
then calling ``Path.replace`` (``zarr/storage/_local.py::_atomic_write``). On
Windows that lands on ``MoveFileEx(MOVEFILE_REPLACE_EXISTING)``, which fails
with ``PermissionError`` (WinError 5) while *any* other handle has the
destination open -- Python's ``open()`` never passes ``FILE_SHARE_DELETE``, so
a concurrent reader of ``.zattrs`` / ``.zgroup``, or a virus scanner opening
the freshly created file, is enough to break the swap.

BFS already handles this for its own renames via
:func:`bfs2.utils.path_utils.atomic_replace`, but zarr's rename is internal and
cannot be routed through it, so the same bounded retry is installed onto zarr's
writer instead. Retrying the whole ``_put`` is safe and self-cleaning:
``_atomic_write`` unlinks its temp file on any exception, so each attempt
starts from a clean slate.

Only WinError 5 is retried -- a genuine permission problem (read-only file,
denied ACL) raises the same errno but keeps failing, and is surfaced once the
window closes rather than being swallowed.

The wrapper forwards ``*args, **kwargs`` verbatim rather than restating a
signature. ``_put`` is not stable across the supported range (``zarr>=3.1,<4``):
3.1.x is ``(path, value, start=None, exclusive=False)`` and feeds
``LocalStore.set_partial_values``, while 3.2+ dropped ``start`` to
``(path, value, exclusive=False)``. A wrapper that named the parameters would
raise ``TypeError`` on a ``start=`` call under 3.1 and -- worse -- silently bind
a positional ``start`` to ``exclusive``, turning an ordinary partial write into
an exclusive one and failing with ``FileExistsError`` on an existing target.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)

# Mirrors bfs2.utils.path_utils.atomic_replace: ~2s total.
_ATTEMPTS = 100
_DELAY = 0.02

_INSTALLED = False


def install_zarr_windows_retry(*, attempts: int = _ATTEMPTS, delay: float = _DELAY) -> bool:
    """Wrap ``zarr.storage._local._put`` with a bounded WinError-5 retry.

    Returns True if the patch was applied, False if it was skipped (non-Windows,
    already installed, or a zarr build without the expected internals).
    Idempotent: repeated calls are no-ops.
    """
    global _INSTALLED

    if _INSTALLED or os.name != "nt":
        return False

    try:
        from zarr.storage import _local as zarr_local
    except ImportError:
        return False

    original = getattr(zarr_local, "_put", None)
    if original is None or getattr(original, "_bfs2_retry", False):
        # zarr moved the writer, or something already wrapped it. Either way the
        # patch does not apply -- stay out of the way rather than guess.
        return False

    def _put_with_retry(*args: Any, **kwargs: Any) -> Any:
        for attempt in range(attempts):
            try:
                return original(*args, **kwargs)
            except PermissionError as exc:
                if getattr(exc, "winerror", None) != 5 or attempt == attempts - 1:
                    raise
                if attempt == 0:
                    path = kwargs.get("path", args[0] if args else "<unknown>")
                    logger.debug(
                        "zarr write blocked by another handle; retrying",
                        extra={"path": str(path), "attempts": attempts},
                    )
                time.sleep(delay)
        raise AssertionError("unreachable: loop either returns or raises")

    _put_with_retry._bfs2_retry = True  # type: ignore[attr-defined]
    # Keep a handle on the unwrapped writer. The wrapper closes over `original`,
    # so without this there is no way back once installed -- which matters on
    # Windows, where importing omezarr_converter installs the shim before a test
    # can capture the pristine function.
    _put_with_retry._bfs2_original = original  # type: ignore[attr-defined]
    zarr_local._put = _put_with_retry  # type: ignore[assignment]
    _INSTALLED = True
    logger.debug("Installed Windows retry shim on zarr's local-store writer")
    return True
