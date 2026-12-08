"""How far the network passes over one volume are, for a log reader and for a watching job.

One 3-D Cellpose evaluation runs thousands of tiles through the network and used to say nothing
until the last one: 12 minutes for a (153, 596, 596) volume on a busy machine (Dec 2026), during
which the job panel read "0/1 done" and the log was silent, so a working run looked hung.

The network engine (:mod:`bfs2.segmentation.band_run3d`) counts its tiles through a
:class:`Tracker`. A tracker writes an INFO line whenever :data:`LOG_INTERVAL_S` have passed since
its last one, so a volume that takes seconds adds nothing to the log. Inside a :func:`scope` (the
orchestrator names the compartment it is evaluating) it also tells the registered listeners, at
most once every :data:`NOTIFY_INTERVAL_S`; with no listener registered (``bfs batch``, the API)
that is a time check per network batch and nothing else.

Listeners are process-wide, like logging handlers, and not context variables: the inference
threads are pool threads, which do not inherit the context of the job that started them. A
listener is called on those threads, so it must be thread-safe and must not touch Streamlit.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

logger = logging.getLogger(__name__)

#: A tracker logs once this many seconds have passed since its last line.
LOG_INTERVAL_S = 30.0
#: A tracker tells the listeners at most this often (and always when its last tile is through).
NOTIFY_INTERVAL_S = 1.0


@dataclass(frozen=True)
class NetworkProgress:
    """The network passes of one evaluation: ``done`` of ``total`` tiles are through the network."""

    label: str
    done: int
    total: int

    @property
    def percent(self) -> int:
        """Whole percent of the tiles done, rounded down: 100 only when every tile is through."""
        return 100 * self.done // self.total if self.total else 100


#: ``listener(key, progress)``: ``key`` identifies one :func:`scope`; ``progress`` is None once that
#: scope has ended (its masks are built, or it failed).
Listener = Callable[[object, NetworkProgress | None], None]

_listeners: list[Listener] = []
_listeners_lock = threading.Lock()
_scope: ContextVar[tuple[object, str] | None] = ContextVar("bfs2_network_progress_scope", default=None)


def add_listener(listener: Listener) -> None:
    with _listeners_lock:
        _listeners.append(listener)


def remove_listener(listener: Listener) -> None:
    with _listeners_lock:
        if listener in _listeners:
            _listeners.remove(listener)


def _notify(key: object, progress: NetworkProgress | None) -> None:
    with _listeners_lock:
        listeners = tuple(_listeners)
    for listener in listeners:
        try:
            listener(key, progress)
        except Exception:  # noqa: BLE001 - a progress display must never fail the segmentation it shows
            remove_listener(listener)
            logger.warning(
                "A network progress listener raised and was removed; the segmentation continues without it",
                exc_info=True,
            )


@contextmanager
def scope(label: str) -> Iterator[None]:
    """Report the network passes run inside this block under ``label`` (the compartment being evaluated).

    One scope is one evaluation of one volume. Leaving it, by return or by exception, tells the
    listeners it has ended, so a failed evaluation never stays on a job's panel.
    """
    key = object()
    token = _scope.set((key, label))
    try:
        yield
    finally:
        _scope.reset(token)
        if _listeners:
            _notify(key, None)


class Tracker:
    """Counts the tiles of one evaluation through the network. Used by the one thread that runs it."""

    def __init__(self, total: int) -> None:
        self._key, self._label = _scope.get() or (None, "")
        self.total = total
        self.done = 0
        self._started = self._logged_at = self._notified_at = time.monotonic()
        if self._key is not None and _listeners:
            _notify(self._key, NetworkProgress(self._label, 0, total))

    def advance(self, tiles: int) -> None:
        """``tiles`` more tiles are through the network (one batch)."""
        self.done += tiles
        now = time.monotonic()
        if (
            self._key is not None
            and _listeners
            and (self.done >= self.total or now - self._notified_at >= NOTIFY_INTERVAL_S)
        ):
            self._notified_at = now
            _notify(self._key, NetworkProgress(self._label, self.done, self.total))
        if now - self._logged_at >= LOG_INTERVAL_S:
            self._logged_at = now
            percent = NetworkProgress(self._label, self.done, self.total).percent
            logger.info(
                f"{self._label} network passes: {self.done:,} of {self.total:,} tiles ({percent}%), "
                f"{(now - self._started) / 60:.1f} min so far".lstrip()
            )
