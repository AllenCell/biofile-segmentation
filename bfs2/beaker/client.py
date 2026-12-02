"""Shared beaker-py v2 client helper.

Centralizes opening a client via ``Beaker.from_env()`` and the default
workspace so ``hello``, ``submit``, and ``status`` all behave identically.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def beaker_client(workspace: str = "") -> Iterator[Any]:
    """Yield an entered beaker-py client from ``Beaker.from_env()``.

    Honors ``BEAKER_TOKEN`` and the Beaker config file. When ``workspace`` is
    given it overrides the config file's ``default_workspace`` and, from its
    ``<org>/`` prefix, ``default_org``. beaker-py never reads a
    ``BEAKER_WORKSPACE`` environment variable, so without either one
    ``experiment.create`` raises ``BeakerWorkspaceNotSet``; and job queries go to
    the config's default org (``ai2``), which a non-member is refused with
    ``"<user>" is not a member of the organization "ai2"``.
    """
    from beaker import Beaker

    overrides: dict[str, str] = {}
    if workspace:
        overrides["default_workspace"] = workspace
        org, sep, _ = workspace.partition("/")
        if sep:
            overrides["default_org"] = org
    with Beaker.from_env(**overrides) as client:
        yield client


def workload_id(workload: Any) -> str:
    """Return a created workload's id.

    beaker-py returns a ``Workload`` protobuf with no top-level ``id``; the id
    lives on ``workload.experiment.id``.
    """
    for obj in (getattr(workload, "experiment", None), workload):
        wid = getattr(obj, "id", None)
        if isinstance(wid, str) and wid:
            return wid
    return str(workload)
