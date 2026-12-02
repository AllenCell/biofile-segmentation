"""Page-side plumbing for a stage that runs as a background job.

``background_jobs`` owns the thread and knows nothing about Streamlit; this
module is the part every stage page shares: start the job (or attach to the
one already running), block the current script run on it while drawing its
progress, and -- on whichever script run first sees it finish, possibly one
started by a reload -- apply its completion hooks exactly once and draw the
summary. See ``background_jobs`` for why the loop must not live in the
script run.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from .background_jobs import JobAlreadyRunning, JobState, get_job, start_job, wait_for_job
from .script_control import SCRIPT_CONTROL_EXCEPTIONS, is_rerun

logger = logging.getLogger(__name__)


def active_job(stage: str, project_root: Path | str) -> JobState | None:
    """The still-running job for this stage and project, if any."""
    job = get_job(stage, project_root)
    return job if job is not None and job.is_active else None


def stop_active_job(stage: str, project_root: Path | str) -> None:
    job = active_job(stage, project_root)
    if job is not None:
        job.request_stop()


def start_or_attach(
    stage: str,
    project_root: Path | str,
    target: Callable[..., dict[str, Any] | None],
    *,
    on_complete: Callable[[JobState], None] | None,
    render_summary: Callable[[JobState], None] | None,
    label: str,
) -> JobState | None:
    """Start ``target`` as the stage's job and block this script run on it.

    If a job for the stage is already running (a reload tore down the run that
    started it, or the button was clicked twice) this attaches to that job
    instead of starting a second loop over the same inputs on the same GPU.
    Returns the job, or None if nothing could be attached to.
    """
    try:
        job = start_job(stage, project_root, target, on_complete=on_complete, render_summary=render_summary)
    except JobAlreadyRunning as running:
        st.warning(f"{running}. Showing its progress instead of starting a second run.")
        existing = get_job(stage, project_root)
        if existing is None:
            return None
        job = existing
    attach_to_job(job, st.progress(job.progress(), text=job.current or f"Starting {label}..."), label=label)
    return job


def attach_to_job(job: JobState, progress_bar: Any, *, label: str) -> None:
    """Block this script run on the job, drawing its progress.

    The job does not depend on this script run: if Streamlit tears the run
    down -- a reload, a discarded tab, sleep, a second click on the button --
    the exception is logged and re-raised, the worker keeps going, and the
    page re-attaches on its next render.
    """
    last_seq = 0

    def _tick(j: JobState) -> None:
        nonlocal last_seq
        progress_bar.progress(j.progress(), text=j.current or f"Starting {label}...")
        for m in j.messages_after(last_seq):
            if m.level == "warning":
                st.warning(f"    {m.text}")
            elif m.level == "error":
                st.error(f"    {m.text}")
            else:
                st.caption(f"    {m.text}")
            last_seq = m.seq

    try:
        wait_for_job(job, _tick)
    except SCRIPT_CONTROL_EXCEPTIONS as script_control:
        log_detached_job(job, script_control)
        raise
    finish_render(job)


def log_detached_job(job: JobState, script_control: BaseException) -> None:
    """Record why the page stopped drawing a still-running job."""
    if not job.is_active:
        return
    cause = "Streamlit restarted the script (rerun)" if is_rerun(script_control) else "the Streamlit session ended"
    logger.warning(
        "[%s] %s while the job was at %d/%d (%s); the job continues in the background "
        "and the page will show its progress on the next load",
        job.stage,
        cause,
        job.completed,
        job.total,
        job.current,
    )


def apply_completion(job: JobState) -> bool:
    """Run the finished job's ``on_complete`` hook exactly once.

    The worker thread has no session, so the params/state/stage-marker writes
    that used to end a stage action happen here, on whichever script run first
    sees the job finished. Returns True on the run that applied them.
    """
    if not job.claim_completion():
        return False
    if job.status != "failed" and job.on_complete is not None:
        job.on_complete(job)
    return True


def finish_render(job: JobState) -> None:
    """Apply completion (once) and draw the outcome of a finished job."""
    apply_completion(job)
    if job.status == "failed":
        st.error(f"{job.stage.capitalize()} failed: {job.error}")
        if job.traceback:
            with st.expander("Error details"):
                st.code(job.traceback)
        return
    if job.render_summary is not None:
        job.render_summary(job)


def render_job_panel(stage: str, project_root: Path | str, *, label: str, stoppable: bool = True) -> None:
    """Show the stage's background job for this project, if there is one.

    An active job gets a self-refreshing progress fragment; a finished one that
    no script run has acknowledged yet (the run that started it was torn down)
    gets its completion applied and its summary shown. ``stoppable=False`` is
    for a worker with no stop point, so the panel does not name a control the
    section does not have.
    """
    job = get_job(stage, project_root)
    if job is None:
        return
    if job.is_active:
        hint = (
            "use **Stop Processing** to halt it after the current item."
            if stoppable
            else "it runs to completion and cannot be stopped part-way."
        )
        st.info(
            f"{label.capitalize()} is running in the background ({job.completed}/{job.total} done, "
            f"{job.elapsed() / 60:.0f} min elapsed). It survives page reloads; {hint}"
        )

        @st.fragment(run_every=2)
        def _live_progress() -> None:
            st.progress(job.progress(), text=job.current or f"Starting {label}...")
            for m in job.messages()[-8:]:
                st.caption(m.text)
            if not job.is_active:
                st.rerun(scope="app")

        _live_progress()
        return

    first_view = apply_completion(job)
    finished = datetime.fromtimestamp(job.finished_at or job.started_at).strftime("%H:%M:%S")
    with st.expander(f"Last {label} run: {job.status} at {finished}", expanded=first_view):
        finish_render(job)
