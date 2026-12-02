"""Key bindings that fire once per press, whatever napari version is installed."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from typing import Any


def single_shot(callback: Callable[..., Any]) -> Callable[..., Iterator[None]]:
    """Wrap a napari key-binding callback so holding the key runs it once.

    napari 0.10 delivers OS auto-repeat to plain callbacks, so holding a key
    re-runs them at the keyboard repeat rate: holding the accept key in crop
    review accepted crop after crop without showing them. napari drops the
    repeats of a generator binding until the key is released, so the wrapper
    runs ``callback`` on press and yields; the release does nothing. That is
    what every BFS binding did under napari 0.9, which repeated nothing.
    """

    @functools.wraps(callback)
    def binding(*args: Any, **kwargs: Any) -> Iterator[None]:
        callback(*args, **kwargs)
        yield

    return binding
