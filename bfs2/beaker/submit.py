"""Submit a Beaker experiment YAML spec and query workload status.

Uses the beaker-py v2 Python client directly so neither command depends on the
separate Go ``beaker`` CLI. ``bfs beaker spec`` still writes the YAML; these
helpers load and submit it (``BeakerExperimentSpec.from_file`` +
``experiment.create``) and read a workload's status by id.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .client import beaker_client


def _status_label(status: Any) -> str:
    """Render a workload/job status as a short string (enum name when present)."""
    if status is None:
        return "unknown"
    return getattr(status, "name", None) or str(status)


def submit_spec(
    spec_path: str,
    *,
    workspace: str = "",
    dry_run: bool = False,
    emit: Callable[[str], None] = print,
    client: Any | None = None,
) -> str | None:
    """Submit a Beaker experiment from a YAML spec via the Python client.

    Loads ``spec_path`` into a ``BeakerExperimentSpec`` and creates the
    experiment workload. With ``dry_run`` the spec is parsed and validated but
    not submitted (which also catches a malformed spec locally). Returns the
    created workload id, or ``None`` on a dry run. Pass ``client`` to reuse an
    already-entered client (used by tests).
    """
    from beaker import BeakerExperimentSpec

    spec = BeakerExperimentSpec.from_file(spec_path)
    if dry_run:
        emit(f"(dry run) parsed and validated spec from {spec_path}; not submitting")
        return None

    def _create(bk: Any) -> str:
        workload = bk.experiment.create(spec=spec)
        workload_id = getattr(workload, "id", "") or str(workload)
        emit(f"Submitted workload: {workload_id}")
        return workload_id

    if client is not None:
        return _create(client)
    with beaker_client(workspace) as bk:
        return _create(bk)


def get_workload_status(
    workload_id: str,
    *,
    workspace: str = "",
    emit: Callable[[str], None] = print,
    client: Any | None = None,
) -> str:
    """Print and return a Beaker workload's current status via the Python client."""

    def _status(bk: Any) -> str:
        workload = bk.workload.get(workload_id)
        status_str = _status_label(getattr(workload, "status", None))
        emit(f"Workload: {workload_id}")
        emit(f"  Status: {status_str}")
        job = bk.workload.get_latest_job(workload)
        if job is not None:
            emit(f"  Latest job: {_status_label(getattr(job, 'status', None))}")
        return status_str

    if client is not None:
        return _status(client)
    with beaker_client(workspace) as bk:
        return _status(bk)
