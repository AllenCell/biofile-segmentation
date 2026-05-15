"""Protects BFS2 entry points from Windows console-freeze stalls.

On Windows, a console in Quick Edit mode blocks WriteFile calls to stdout
as soon as the user (or a stray click) selects text in the terminal. That
turns any `print()` or `logging` flush inside the pipeline into an indefinite
wait — we saw an 8-hour stall mid-segmentation from exactly this.

Primary defense — always on:

- `install_nonblocking_stdio()` wraps sys.stdout/sys.stderr with a
  background drain thread, so if the console freezes (Quick Edit select,
  paused scroll, etc.) the worker thread never waits on the console write.
  Only the daemon drain thread blocks, and it resumes the moment the user
  presses Enter/Esc to exit select mode.

Opt-in defense — off by default so users can still select and copy error
tracebacks from the console:

- `disable_windows_quick_edit()` clears ENABLE_QUICK_EDIT on the console.
  This is a last resort because it disables click-drag selection entirely.
  Enable it by setting the env var `BFS_DISABLE_QUICK_EDIT=1` before
  launching BFS2 if the non-blocking wrapper is not enough for your setup.

Use `install_console_guards()` at process startup.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
from typing import TextIO

__all__ = [
    "disable_windows_quick_edit",
    "install_nonblocking_stdio",
    "install_console_guards",
]

_STD_INPUT_HANDLE = -10
_ENABLE_EXTENDED_FLAGS = 0x0080
_ENABLE_QUICK_EDIT = 0x0040

_quick_edit_disabled = False
_nonblocking_installed = False


def disable_windows_quick_edit() -> bool:
    """Clear ENABLE_QUICK_EDIT on STDIN so the console cannot freeze on click.

    Returns True when the flag was cleared, False on non-Windows, when no
    console is attached (stdin is a pipe/file), or on repeated calls.
    """
    global _quick_edit_disabled
    if _quick_edit_disabled or sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(_STD_INPUT_HANDLE)
        if not handle or handle == wintypes.HANDLE(-1).value:
            return False
        mode = wintypes.DWORD()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        new_mode = (mode.value & ~_ENABLE_QUICK_EDIT) | _ENABLE_EXTENDED_FLAGS
        if not kernel32.SetConsoleMode(handle, new_mode):
            return False
        _quick_edit_disabled = True
        return True
    except Exception:
        return False


class _NonBlockingWriter:
    """TextIO-compatible wrapper that offloads writes to a background drain thread.

    Callers never block on the underlying stream. If the queue fills (sink
    is stuck), the oldest queued chunk is dropped to make room for the
    newest, and a counter is incremented. Duck-types as a text stream —
    not a subclass of io.TextIOBase because the base class makes encoding
    and errors read-only, which prevents passing them through from the target.
    """

    def __init__(self, target: TextIO, max_queue: int = 10_000) -> None:
        self._target = target
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=max_queue)
        self._dropped = 0
        self._lock = threading.Lock()
        self.encoding = getattr(target, "encoding", "utf-8") or "utf-8"
        self.errors = getattr(target, "errors", None)
        name = getattr(target, "name", "stream")
        self._thread = threading.Thread(
            target=self._drain,
            name=f"bfs2-nonblocking-{name}",
            daemon=True,
        )
        self._thread.start()

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        if not isinstance(s, str):
            s = str(s)
        try:
            self._queue.put_nowait(s)
        except queue.Full:
            with self._lock:
                self._dropped += 1
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(s)
            except (queue.Empty, queue.Full):
                pass
        return len(s)

    def flush(self) -> None:
        # Writes are already queued; the drain thread flushes the target.
        return None

    def isatty(self) -> bool:
        try:
            return bool(self._target.isatty())
        except Exception:
            return False

    def fileno(self) -> int:
        return self._target.fileno()

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    def _drain(self) -> None:
        target = self._target
        while True:
            chunk = self._queue.get()
            if chunk is None:
                return
            try:
                target.write(chunk)
                target.flush()
            except Exception:
                pass

    def close(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass


def install_nonblocking_stdio(
    *,
    wrap_stdout: bool = True,
    wrap_stderr: bool = True,
    max_queue: int = 10_000,
) -> bool:
    """Wrap sys.stdout/sys.stderr so console writes never block the caller.

    Only wraps TTY streams — pipes and redirected files don't suffer from
    the Windows Quick Edit stall, and wrapping them would just add latency.
    Returns True on first successful install, False otherwise.
    """
    global _nonblocking_installed
    if _nonblocking_installed:
        return False
    installed_any = False
    try:
        if wrap_stdout and getattr(sys.stdout, "isatty", lambda: False)():
            sys.stdout = _NonBlockingWriter(sys.stdout, max_queue=max_queue)
            installed_any = True
        if wrap_stderr and getattr(sys.stderr, "isatty", lambda: False)():
            sys.stderr = _NonBlockingWriter(sys.stderr, max_queue=max_queue)
            installed_any = True
    except Exception:
        return False
    _nonblocking_installed = installed_any
    return installed_any


def _quick_edit_opt_in() -> bool:
    """True when the user opted into disabling Quick Edit via env var."""
    value = os.environ.get("BFS_DISABLE_QUICK_EDIT", "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def install_console_guards() -> dict[str, bool]:
    """Install the non-blocking stdio wrapper; optionally disable Quick Edit.

    The non-blocking wrapper alone prevents the Windows console-freeze stall
    without suppressing click-drag text selection, so users can still copy
    error tracebacks out of the terminal. Set `BFS_DISABLE_QUICK_EDIT=1` to
    also clear the ENABLE_QUICK_EDIT flag if you need the stronger guard.

    Idempotent. Returns a dict of which guards activated so the caller can
    log a single startup line.
    """
    quick_edit = disable_windows_quick_edit() if _quick_edit_opt_in() else False
    return {
        "quick_edit_disabled": quick_edit,
        "nonblocking_stdio": install_nonblocking_stdio(),
    }
