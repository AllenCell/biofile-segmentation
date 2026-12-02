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
from .client import workload_id as _workload_id


def _status_label(status: Any) -> str:
    """Render a workload/job status as its enum name (``STATUS_QUEUED``).

    beaker-py reports a workload's status as a bare ``WorkloadStatus`` integer,
    and a job's as a ``Job.Status`` message that carries the same enum at
    ``.status``; ``str()`` of either prints ``3`` or the whole message dump.
    """
    if status is None:
        return "unknown"
    inner = getattr(status, "status", None)
    if isinstance(inner, int) and not isinstance(inner, bool):
        status = inner
    if isinstance(status, int) and not isinstance(status, bool):
        try:
            from beaker import beaker_pb2

            return beaker_pb2.WorkloadStatus.Name(status)
        except (ImportError, AttributeError, ValueError):
            return str(status)
    return getattr(status, "name", None) or str(status)


def _type_data_sources(spec: Any) -> None:
    """Turn raw-dict ``datasets[].source`` entries into ``BeakerDataSource``.

    ``BeakerExperimentSpec.from_file`` snake-cases the keys of a YAML source
    (``hostPath`` -> ``host_path``) but leaves it a dict, which serializes back
    out verbatim and fails server-side with ``json: unknown field "host_path"``.
    A typed ``BeakerDataSource`` serializes to Beaker's camelCase.
    """
    from beaker import BeakerDataSource

    for task in spec.tasks:
        for mount in task.datasets or []:
            if isinstance(mount.source, dict):
                mount.source = BeakerDataSource(**mount.source)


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
    _type_data_sources(spec)
    if dry_run:
        emit(f"(dry run) parsed and validated spec from {spec_path}; not submitting")
        return None

    def _create(bk: Any) -> str:
        workload = bk.experiment.create(spec=spec)
        created_id = _workload_id(workload)
        emit(f"Submitted workload: {created_id}")
        return created_id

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
            job_status = getattr(job, "status", None)
            job_label = _status_label(job_status)
            emit(f"  Latest job: {job_label}")
            if job_label in ("STATUS_SUCCEEDED", "STATUS_FAILED"):
                emit(f"  Exit code: {getattr(job_status, 'exit_code', '?')}")
            for field, heading in (("message", "Message"), ("failed_scheduling_message", "Scheduling")):
                text = getattr(job_status, field, None)
                if isinstance(text, str) and text:
                    emit(f"  {heading}: {text}")
        return status_str

    if client is not None:
        return _status(client)
    with beaker_client(workspace) as bk:
        return _status(bk)
