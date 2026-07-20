"""Shared beaker-py v2 client helper.

Centralizes opening a client via ``Beaker.from_env()`` and the
``BEAKER_WORKSPACE`` save/restore so ``hello``, ``submit``, and ``status`` all
behave identically (and don't leak process-global env state).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def beaker_client(workspace: str = "") -> Iterator[Any]:
    """Yield an entered beaker-py client from ``Beaker.from_env()``.

    Honors ``BEAKER_TOKEN`` and the Beaker config file. When ``workspace`` is
    given it is exported as ``BEAKER_WORKSPACE`` for the duration (beaker-py
    reads the default workspace from there, which avoids guessing the
    ``from_env()`` kwarg name across versions) and the prior value is restored
    afterward so later Beaker calls in the same process aren't misrouted.
    """
    from beaker import Beaker

    prev_workspace = os.environ.get("BEAKER_WORKSPACE")
    if workspace:
        os.environ["BEAKER_WORKSPACE"] = workspace
    try:
        with Beaker.from_env() as client:
            yield client
    finally:
        if workspace:
            if prev_workspace is None:
                os.environ.pop("BEAKER_WORKSPACE", None)
            else:
                os.environ["BEAKER_WORKSPACE"] = prev_workspace
