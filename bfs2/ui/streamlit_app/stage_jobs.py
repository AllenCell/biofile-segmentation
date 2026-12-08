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

from .background_jobs import JobAlreadyRunning, JobState, get_job, jobs_for_project, start_job, wait_for_job
from .script_control import SCRIPT_CONTROL_EXCEPTIONS, is_rerun
from .state import set_state

logger = logging.getLogger(__name__)

#: job stage -> (sidebar page key, label). A reload lands on Home, so the
#: sidebar has to say which page a running job's panel lives on.
JOB_PAGES: dict[str, tuple[str, str]] = {
    "preprocessing": ("preprocessing", "Preprocessing"),
    "denoise_profile": ("preprocessing", "Denoise profile"),
    "segmentation": ("segmentation", "Segmentation"),
    "structure_segmentation": ("segmentation", "Structure segmentation"),
    "features": ("features", "Feature extraction"),
    "tracking": ("tracking", "Tracking"),
    "auto_tuning": ("tracking", "Tracking auto-tune"),
    "plugins": ("plugins", "Plugins"),
    "classifier_training": ("classification", "Classifier training"),
    "classifier_prediction": ("classification", "Classifier prediction"),
    "classifier_benchmark": ("classification", "Classifier benchmark"),
    "profiling": ("profiling", "Profiling"),
    "zarr_conversion": ("postprocessing", "OME-Zarr conversion"),
    "network_copy": ("postprocessing", "Network copy"),
    "manifest_generation": ("postprocessing", "Manifest generation"),
    "postprocessing": ("postprocessing", "Run All postprocessing"),
    "pipeline_classify": ("pipeline", "Pipeline classify stage"),
    "pipeline_profiling": ("pipeline", "Pipeline profiling stage"),
    "pipeline_plugins": ("pipeline", "Pipeline plugins stage"),
    "pipeline_postprocess": ("pipeline", "Pipeline postprocess stage"),
    "qc_report": ("visualization", "QC report"),
    "assistant_run": ("home", "Claude's pipeline run"),
    "assistant_tune": ("home", "Claude's tuning sweep"),
    "assistant_preprocess": ("home", "Claude's preprocessing check"),
    "assistant_autotune": ("home", "Claude's tracking auto-tune"),
}

#: sidebar page key -> the navigation button's label
PAGE_NAMES: dict[str, str] = {
    "home": "Home",
    "load_data": "Load Data",
    "preprocessing": "Preprocess",
    "segmentation": "Segment",
    "features": "Features",
    "classification": "Classify",
    "profiling": "Profile",
    "tracking": "Track",
    "plugins": "Plugins",
    "postprocessing": "Postprocess",
    "visualization": "Visualize",
    "pipeline": "Pipeline",
}


def _sentence(label: str) -> str:
    """``label`` with its first letter capitalised; ``str.capitalize`` would turn "QC report" into "Qc report"."""
    return label[:1].upper() + label[1:]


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
    # Lazy: assistant_panel imports this module.
    from .assistant_panel import assistant_press_waiting

    def _tick(j: JobState) -> None:
        nonlocal last_seq
        if assistant_press_waiting():
            # This run blocks on the job, so it would never take Claude's click (a Stop, say). Rerun
            # as a user's click does: the job keeps going and the page re-attaches to it.
            st.rerun()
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


# A running job that has reported nothing for this long is flagged as possibly stuck. A 3D Cellpose
# pass on a large volume can run for minutes between milestones, so this is well above that.
STALLED_JOB_SECONDS = 600


def log_detached_job(job: JobState, script_control: BaseException) -> None:
    """Record why the page stopped drawing a still-running job."""
    if not job.is_active:
        return
    # Streamlit stops the script the same way for another page opened, a reload and a dropped
    # browser connection, so it cannot say which happened; "session ended" read as a disconnect
    # when the user had only opened another page.
    cause = (
        "Streamlit restarted the script (rerun)"
        if is_rerun(script_control)
        else "the page stopped drawing (another page was opened, the page was reloaded, or the browser disconnected)"
    )
    logger.warning(
        "[%s] %s while the job was at %d/%d (%s); the job continues in the background "
        "and the page will show its progress on the next load",
        job.stage,
        cause,
        job.completed,
        job.total,
        job.current,
    )


#: How long a script run waits for another run's completion hook. A hook writes a few params and
#: session values; the bound only keeps a hook that hangs from holding a second page with it.
_HOOK_WAIT_S = 5.0


def apply_completion(job: JobState) -> bool:
    """Run the finished job's ``on_complete`` hook exactly once.

    The worker thread has no session, so the params/state/stage-marker writes
    that used to end a stage action happen here, on whichever script run first
    sees the job finished. Returns True on the run that applied them.
    """
    if not job.claim_completion():
        # Another script run claimed it. Callers read what the hook decides (the stage marker,
        # ``stage_failed``) as soon as this returns, so let that run finish applying it first.
        if job.acknowledged:
            job.completion_applied.wait(_HOOK_WAIT_S)
        return False
    try:
        if job.status != "failed" and job.on_complete is not None:
            job.on_complete(job)
    except BaseException:
        # Some of the hook's writes are missing (a session torn down mid-hook raises here too):
        # the stage is not one for a pipeline run to build on.
        job.stage_failed = True
        raise
    finally:
        job.completion_applied.set()
    return True


def finish_render(job: JobState) -> None:
    """Apply completion (once) and draw the outcome of a finished job."""
    apply_completion(job)
    if job.status == "failed":
        st.error(f"{JOB_PAGES.get(job.stage, ('', _sentence(job.stage)))[1]} failed: {job.error}")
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

        @st.fragment(run_every=2)
        def _live_progress() -> None:
            # The counts live inside the fragment so they refresh with the bar;
            # drawn outside it they froze at whatever the page load saw.
            st.info(
                f"{_sentence(label)} is running in the background ({job.completed}/{job.total} done, "
                f"{job.elapsed() / 60:.0f} min elapsed). It survives page reloads; {hint}"
            )
            st.progress(job.progress(), text=job.current or f"Starting {label}...")
            for m in job.messages()[-8:]:
                st.caption(m.text)
            idle = job.seconds_since_progress()
            if idle >= STALLED_JOB_SECONDS:
                st.warning(
                    f"No progress reported for {idle / 60:.0f} minutes. One step on a large volume can take "
                    "this long; if the job is stuck, restart BFS2 to clear it.",
                    icon=":material/hourglass_empty:",
                )
            if not job.is_active:
                st.rerun(scope="app")

        _live_progress()
        return

    first_view = apply_completion(job)
    finished = datetime.fromtimestamp(job.finished_at or job.started_at).strftime("%H:%M:%S")
    with st.expander(f"Last {label} run: {job.status} at {finished}", expanded=first_view):
        finish_render(job)


def sidebar_job_notices(project_root: Path | str) -> list[tuple[str, str, str]]:
    """``(page_key, message, kind)`` for every job the user cannot see from where they are.

    A reload lands on Home, and a job's panel only renders on its own page, so
    without this a running (or finished-but-unshown) job is invisible until the
    user happens to open the right page. ``kind`` is ``running`` or the finished
    job's status. A pipeline run waiting to resume is listed too.
    """
    notices: list[tuple[str, str, str]] = []
    for job in jobs_for_project(project_root):
        page, label = JOB_PAGES.get(job.stage, ("home", job.stage))
        if job.is_active:
            stage = job.details.get("stage")
            notices.append(
                (
                    page,
                    f"{label} is running in the background ({job.completed}/{job.total} done"
                    + (f", now {stage}" if stage else "")
                    + f", {job.elapsed() / 60:.0f} min elapsed).",
                    "running",
                )
            )
        elif job.result.get("notice"):
            # A run that reports a one-line outcome (Claude's runs) stays listed, so its result and
            # folder are visible from every page and the app never looks stuck after it ends.
            finished = datetime.fromtimestamp(job.finished_at or job.started_at).strftime("%H:%M")
            # Green only for a clean outcome: a run that failed its QC or stopped is listed as a warning.
            outcome = job.result.get("outcome", "ok")
            kind = job.status if outcome == "ok" else str(outcome)
            notices.append((page, f"{label} finished at {finished}. {job.result['notice']}", kind))
        elif not job.acknowledged:
            notices.append((page, f"{label} finished ({job.status}); its result has not been shown yet.", job.status))
    pending = _pending_pipeline_run(project_root)
    if pending is not None:
        notices.append(
            (
                "pipeline",
                f"A pipeline run was detached during {pending.in_flight}; it resumes from the Pipeline page.",
                "running",
            )
        )
    return notices


def _pending_pipeline_run(project_root: Path | str) -> Any:
    # Lazy: pages.pipeline imports this module.
    from .pages.pipeline import pending_run

    return pending_run(project_root)


def render_sidebar_jobs(project_root: Path | str, *, current_page: str) -> None:
    """Sidebar block naming the project's background jobs, each with a button to its page.

    The notices run as a fragment so the counts keep moving while the user sits
    on Home; the buttons stay outside it, because an app rerun requested from
    inside a fragment left every ``run_every`` fragment on the next page dead.
    A finished job is only listed away from its page: on the page itself the
    panel is already showing the result.
    """

    def _visible() -> list[tuple[str, str, str]]:
        return [n for n in sidebar_job_notices(project_root) if n[2] == "running" or n[0] != current_page]

    notices = _visible()
    if not notices:
        return

    @st.fragment(run_every=2)
    def _jobs_block() -> None:
        st.subheader("Background jobs")
        for _page, message, kind in _visible():
            if kind == "running":
                st.info(message)
            elif kind == "completed":
                st.success(message)
            else:
                st.warning(message)

    _jobs_block()
    for page in dict.fromkeys(page for page, _m, _k in notices if page != current_page):
        if st.button(f"Open {PAGE_NAMES.get(page, page)}", key=f"open_job_page_{page}"):
            set_state("current_page", page)
            st.rerun()
