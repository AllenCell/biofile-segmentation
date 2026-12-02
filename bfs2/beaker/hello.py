"""Minimal hello-world Beaker experiment to verify cluster connectivity.

Uses the beaker-py v2 Python client directly (no Go ``beaker`` CLI, no YAML
generation) so a single ``bfs beaker hello`` confirms Beaker auth, workspace,
and cluster access *before* launching a real ``bfs batch`` run.

Deliberately avoids the deprecated ``job.system_details.preemptible`` field
(being removed from the Beaker API in favor of ``min_runtime`` /
``auto_resume``). Creating a spec with ``preemptible=True`` is still accepted
by the server, which converts it to the new fields.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from .client import beaker_client, workload_id

# A public Docker Hub image: the old default, Beaker image ``petew/hello-world``, is
# private to its owner and fails with "insufficient permission to use image".
DEFAULT_HELLO_DOCKER_IMAGE = "hello-world"


def _resolve_priority(priority: str) -> Any:
    """Map a priority string (e.g. ``"low"``) to a ``BeakerJobPriority`` member."""
    from beaker import BeakerJobPriority

    try:
        return BeakerJobPriority[priority.lower()]
    except KeyError:
        valid = ", ".join(p.name for p in BeakerJobPriority)
        raise ValueError(f"Invalid Beaker priority {priority!r}. Valid values: {valid}.") from None


def build_hello_spec(
    *,
    beaker_image: str = "",
    docker_image: str = DEFAULT_HELLO_DOCKER_IMAGE,
    description: str = "BFS2 Beaker connectivity smoke test",
    priority: str = "low",
    preemptible: bool = True,
    cluster: str = "",
    budget: str = "",
) -> Any:
    """Build a minimal hello-world ``BeakerExperimentSpec`` for a smoke test."""
    from beaker import BeakerExperimentSpec

    kwargs: dict[str, Any] = {
        "description": description,
        "priority": _resolve_priority(priority),
        "preemptible": preemptible,
    }
    if beaker_image:
        kwargs["beaker_image"] = beaker_image
    else:
        kwargs["docker_image"] = docker_image
    if cluster:
        kwargs["cluster"] = cluster
    if budget:
        kwargs["budget"] = budget
    return BeakerExperimentSpec.new(**kwargs)


def _drive_hello_experiment(
    beaker: Any,
    spec: Any,
    *,
    follow_logs: bool = True,
    poll_interval: float = 1.0,
    job_wait_timeout: float = 300.0,
    emit: Callable[[str], None] = print,
) -> str:
    """Create the experiment, wait for its job, then stream logs.

    ``beaker`` is an entered beaker-py client; ``emit`` is the output sink
    (injectable for tests). Waits up to ``job_wait_timeout`` seconds for a job
    to attach before giving up. Returns the workload/experiment id.
    """
    workload = beaker.experiment.create(spec=spec)

    # Wait (bounded) for the scheduler to attach a job to the workload, so a
    # full cluster fails fast instead of hanging the smoke test forever.
    deadline = time.monotonic() + job_wait_timeout
    while (job := beaker.workload.get_latest_job(workload)) is None:
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Beaker did not attach a job to the workload within {job_wait_timeout:.0f}s. "
                "The cluster may be full — retry, raise job_wait_timeout, or pick a cluster "
                "with free slots (see 'beaker cluster list')."
            )
        emit("waiting for job to start...")
        time.sleep(poll_interval)

    if follow_logs:
        emit("Job logs:")
        for job_log in beaker.job.logs(job, follow=True):
            emit(job_log.message.decode())

    return workload_id(workload)


def run_hello_experiment(
    *,
    beaker_image: str = "",
    priority: str = "low",
    preemptible: bool = True,
    cluster: str = "",
    budget: str = "",
    workspace: str = "",
    follow_logs: bool = True,
    poll_interval: float = 1.0,
    job_wait_timeout: float = 300.0,
    emit: Callable[[str], None] = print,
    client: Any | None = None,
) -> str:
    """Submit a hello-world experiment and stream its logs.

    Builds the spec, opens a beaker-py client via ``Beaker.from_env()``
    (honoring ``BEAKER_TOKEN`` and the Beaker config file), and drives the
    run. Pass ``client`` to reuse an already-entered client (used by tests).

    Returns the workload/experiment id.
    """
    spec = build_hello_spec(
        beaker_image=beaker_image,
        priority=priority,
        preemptible=preemptible,
        cluster=cluster,
        budget=budget,
    )

    if client is not None:
        return _drive_hello_experiment(
            client,
            spec,
            follow_logs=follow_logs,
            poll_interval=poll_interval,
            job_wait_timeout=job_wait_timeout,
            emit=emit,
        )

    with beaker_client(workspace) as beaker:
        return _drive_hello_experiment(
            beaker,
            spec,
            follow_logs=follow_logs,
            poll_interval=poll_interval,
            job_wait_timeout=job_wait_timeout,
            emit=emit,
        )
