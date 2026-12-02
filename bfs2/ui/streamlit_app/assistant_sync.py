"""Claude's background work in the app's own stage tracking.

Claude runs stages through ``bfs batch`` on a background job (``bfs2.ui.assistant.tools``), not
through a page, so nothing used to tell the app a stage had finished: the sidebar's stage icons, the
Pipeline page's progress and the stage count stayed where they were while the outputs piled up. Here
a BFS tab catches up on every script run, and a sidebar fragment reruns the app the moment Claude's
run finishes a stage:

* a run into the PROJECT marks each stage it finished, as a page run does (``add_completed_stage``),
  in every BFS tab; its completion (the ``.bfs_history.json`` entry) is applied once, by whichever
  script run first sees it finished (``stage_jobs.apply_completion``);
* a separate trial (``assistant_trials/``) marks nothing in the project: it is listed as a finished
  trial with its folder and a one-line summary.

It also follows Claude when it sets the project folder on a BFS2 started without one
(``bfs_set_project``). No ``st.*`` call happens on a worker thread: the job only publishes
``JobState.details`` and its result, and this module reads them on the script thread.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import streamlit as st

from .background_jobs import JobState, get_job
from .stage_jobs import apply_completion
from .state import add_completed_stage, get_state, set_state

logger = logging.getLogger(__name__)

#: Background-job stage of Claude's pipeline run (``tools.JOB_STAGES["run"]``).
ASSISTANT_RUN_STAGE = "assistant_run"

_MARKED_KEY = "_assistant_run_stages_marked"
_SYNC_KEY = "_assistant_sync_token"
_FOLLOWED_KEY = "_assistant_moves_followed"


def project_stages_to_mark(job: JobState) -> list[str]:
    """The app's names of the stages a project run has finished so far; none for a trial."""
    from .pages.pipeline import _STAGE_STATE_NAMES

    details = job.details
    if not details.get("project_run"):
        return []
    return [_STAGE_STATE_NAMES[s] for s in details.get("stages_done", []) if s in _STAGE_STATE_NAMES]


def _history_status(job: JobState) -> str:
    """The Pipeline page's history wording for the run's outcome."""
    outcome = job.result.get("outcome")
    if job.status == "stopped" or outcome == "stopped":
        return "stopped"
    if outcome in ("ok", "qc_fail"):
        return "completed"
    return f"failed: returncode {job.result.get('returncode')}"


def complete_assistant_run(job: JobState) -> None:
    """``on_complete`` of Claude's pipeline run, applied once on a script thread.

    A project run marks the stages it finished and is filed in ``.bfs_history.json`` like a
    Pipeline-page run; a trial changes nothing in the project.
    """
    if not job.details.get("project_run"):
        return
    for stage in project_stages_to_mark(job):
        add_completed_stage(stage)
    from .pages.pipeline import save_run_history

    try:
        save_run_history(job.project_root, list(job.details.get("stages", [])), _history_status(job))
    except (OSError, ValueError) as exc:
        logger.warning("Could not file Claude's run in %s/.bfs_history.json: %s", job.project_root, exc)


def render_assistant_run_summary(job: JobState) -> None:
    """``render_summary`` of Claude's pipeline run: its one-line notice (a trial names its folder)."""
    notice = job.result.get("notice")
    if notice:
        (st.success if job.result.get("outcome") == "ok" else st.warning)(notice)


def _run_token(job: JobState | None) -> tuple[Any, ...]:
    if job is None:
        return ()
    return (job.key, job.started_at, tuple(job.details.get("stages_done", [])), job.status)


def assistant_moved_project(project_root: str | None) -> str | None:
    """The folder Claude moved the conversation of ``project_root`` to (``bfs_set_project``), if any."""
    if not project_root:
        return None
    try:
        from bfs2.ui.assistant import moved_project
    except Exception:  # noqa: BLE001 - the assistant must never take the app down
        logger.exception("Could not load the Claude assistant")
        return None
    return moved_project(project_root)


def _pending_move(project_root: str) -> str | None:
    """A move this tab has not followed yet: a tab the user later points back at the old folder stays there."""
    followed = st.session_state.get(_FOLLOWED_KEY, set())
    if str(Path(project_root).resolve()) in followed:
        return None
    return assistant_moved_project(project_root)


def switch_project_root(project_root: str) -> None:
    """Open ``project_root`` in this tab, as the sidebar's "Select This" does (before any widget renders)."""
    from .project_switch import open_project

    # The sidebar's Project Root box adopts it before it renders (see render_sidebar).
    set_state("_pending_project_root", project_root)
    open_project(project_root)


def follow_assistant_project() -> str | None:
    """Open the project folder Claude set (``bfs_set_project``) in this tab, once; returns it.

    Runs before ``consume_assistant_updates`` in ``app.main``, so this tab's Claude updates are read
    from the moved conversation, never from a fresh one on the folder it left.
    """
    current = str(get_state("project_root", "") or "")
    target = _pending_move(current) if current else None
    if target is None:
        return None
    st.session_state.setdefault(_FOLLOWED_KEY, set()).add(str(Path(current).resolve()))
    logger.info("Following Claude to project %s (was %s)", target, current)
    switch_project_root(target)
    return target


def sync_assistant_work() -> list[str]:
    """Bring this BFS tab up to date with Claude's background work; returns the stages it marked.

    Called in ``app.main`` before the sidebar renders: follows a project folder Claude set, marks the
    project stages its run finished since this tab last looked, and applies a finished run's
    completion once.
    """
    follow_assistant_project()
    current = str(get_state("project_root", "") or "")
    if not current:
        return []
    job = get_job(ASSISTANT_RUN_STAGE, current)
    st.session_state[_SYNC_KEY] = _run_token(job)
    if job is None:
        return []
    marked: dict[str, list[str]] = st.session_state.setdefault(_MARKED_KEY, {})
    seen = marked.setdefault(f"{job.key}@{job.started_at}", [])
    new = [stage for stage in project_stages_to_mark(job) if stage not in seen]
    for stage in new:
        add_completed_stage(stage)
        seen.append(stage)
    if not job.is_active:
        apply_completion(job)
    return new


def assistant_work_changed(project_root: str) -> bool:
    """True when Claude's run moved on (a stage finished, the run ended) or it set a project folder
    since this tab's last full script run."""
    if _pending_move(project_root) is not None:
        return True
    return _run_token(get_job(ASSISTANT_RUN_STAGE, project_root)) != st.session_state.get(_SYNC_KEY, ())


def render_assistant_sync(project_root: str) -> None:
    """Invisible sidebar fragment: reruns the app when :func:`assistant_work_changed`, so the stage
    icons, the stage count and the Pipeline page move as Claude's run finishes each stage."""

    @st.fragment(run_every=2)
    def _watch() -> None:
        if assistant_work_changed(project_root):
            st.rerun(scope="app")

    _watch()


__all__ = [
    "ASSISTANT_RUN_STAGE",
    "assistant_moved_project",
    "assistant_work_changed",
    "complete_assistant_run",
    "follow_assistant_project",
    "project_stages_to_mark",
    "render_assistant_run_summary",
    "render_assistant_sync",
    "switch_project_root",
    "sync_assistant_work",
]
