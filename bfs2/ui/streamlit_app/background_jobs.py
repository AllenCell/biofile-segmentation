"""Long-running stage work that must outlive the Streamlit script run.

A stage action used to execute its whole scene loop *inside* the script run
that the "Save & Run" button started. Streamlit stops that script the moment
the browser's websocket closes -- ``WebsocketSessionManager.disconnect_session``
calls ``request_script_stop()`` immediately, and ``server.disconnectedSessionTTL``
only decides how long the *session state* is kept for a reconnect. So a page
reload, a discarded background tab, a laptop going to sleep or a second click
on the run button all raised ``StopException`` at the next ``st.*`` write
between scenes, and a 465-position segmentation died silently every few hours
(Sept 2026, build 2.32.0: scene 017 finished at 14:47, nothing until the user
clicked again at 17:42). Verified by reproduction, not inferred: a 120-step
loop under the 24h TTL is killed within one second of an F5.

The fix is structural: the loop runs on a daemon thread owned by *this module*,
not by the script run. The thread makes no ``st.*`` calls; it reports through a
:class:`JobState` the page polls. A reload therefore only loses the progress
widget -- the next render finds the job in the registry and re-attaches.

Deliberately free of Streamlit imports so the registry can be unit-tested
without a session.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bfs2.utils.stop_flag import StopProcessing

logger = logging.getLogger(__name__)

#: How many progress messages a job keeps for the page to show on re-attach.
MESSAGE_HISTORY = 200


class JobAlreadyRunning(RuntimeError):
    """A job with the same key is still active."""


@dataclass
class JobMessage:
    level: str
    text: str
    seq: int = 0
    at: float = field(default_factory=time.time)


@dataclass
class JobState:
    """Thread-safe progress record shared between a worker thread and the page."""

    key: str
    stage: str
    project_root: Path
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    #: When the worker last reported anything (``update`` or ``log``): how a stalled job is told
    #: from a slow one.
    last_progress_at: float = field(default_factory=time.time)
    status: str = "running"  # running | completed | failed | stopped
    total: int = 0
    completed: int = 0
    current: str = ""
    error: str | None = None
    traceback: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    #: Page-side hooks, run on a script thread once the job has finished:
    #: ``on_complete(job)`` applies the session-state side effects (params,
    #: stage markers) the worker cannot; ``render_summary(job)`` draws the
    #: outcome. Both are set by the page that starts the job.
    on_complete: Callable[[JobState], None] | None = field(default=None, repr=False)
    render_summary: Callable[[JobState], None] | None = field(default=None, repr=False)
    #: The page applies completion side effects (params, session state, stage
    #: markers) exactly once; this records that it did.
    acknowledged: bool = False
    #: Set by ``on_complete`` when a job that ended "completed" did not do its stage's work (the
    #: API reported failure, every scene failed). With ``status == "failed"`` it is how the Pipeline
    #: page knows this run of the stage failed: the stage's marker cannot say, because an earlier
    #: run may have set it.
    stage_failed: bool = False
    #: Set once the claimed completion hook has run. A second script run that sees the same finish
    #: waits for it before reading what the hook decides (the stage marker, ``stage_failed``).
    completion_applied: threading.Event = field(default_factory=threading.Event, repr=False)
    stop_requested: bool = False
    #: Facts the worker publishes for the page while it runs (an assistant run's output folder and
    #: the stages it has finished so far). Replaced whole by :meth:`set_details`, so a reader's copy
    #: never changes under it.
    details: dict[str, Any] = field(default_factory=dict)
    _messages: deque[JobMessage] = field(default_factory=lambda: deque(maxlen=MESSAGE_HISTORY))
    _seq: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def is_active(self) -> bool:
        return self.status == "running"

    def progress(self) -> float:
        with self._lock:
            if self.total <= 0:
                return 0.0
            return min(1.0, self.completed / self.total)

    def update(self, *, completed: int | None = None, total: int | None = None, current: str | None = None) -> None:
        with self._lock:
            self.last_progress_at = time.time()
            if total is not None:
                self.total = total
            if completed is not None:
                self.completed = completed
            if current is not None:
                self.current = current

    def amend_current(self, amend: Callable[[str], str]) -> None:
        """Set ``current`` to ``amend(current)`` in one step.

        A reader that calls :meth:`update` with a text built from an earlier read of ``current``
        puts back what another thread has replaced in between.
        """
        with self._lock:
            self.last_progress_at = time.time()
            self.current = amend(self.current)

    def set_details(self, **fields: Any) -> None:
        with self._lock:
            self.details = {**self.details, **fields}

    def log(self, level: str, text: str) -> None:
        with self._lock:
            self.last_progress_at = time.time()
            self._seq += 1
            self._messages.append(JobMessage(level=level, text=text, seq=self._seq))

    def messages(self) -> list[JobMessage]:
        with self._lock:
            return list(self._messages)

    def messages_after(self, seq: int) -> list[JobMessage]:
        """Messages newer than ``seq`` (a ``JobMessage.seq``), oldest first."""
        with self._lock:
            return [m for m in self._messages if m.seq > seq]

    def seconds_since_progress(self) -> float:
        with self._lock:
            return time.time() - self.last_progress_at

    def request_stop(self) -> None:
        with self._lock:
            self.stop_requested = True

    def claim_completion(self) -> bool:
        """Atomically take the right to apply this finished job's completion hook.

        True for exactly one caller, and only once the job has finished: two
        script runs (the one that started the job and a reloaded page) can
        both observe the finish at the same moment.
        """
        with self._lock:
            if self.status == "running" or self.acknowledged:
                return False
            self.acknowledged = True
            return True

    def _finish(
        self,
        status: str,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        tb: str | None = None,
    ) -> None:
        with self._lock:
            self.finished_at = time.time()
            if result is not None:
                self.result = result
            self.error = error
            self.traceback = tb
            # Published last: the page reads `is_active` without the lock and
            # then `result`/`error`, so the payload must be in place first.
            self.status = status

    def elapsed(self) -> float:
        end = self.finished_at if self.finished_at is not None else time.time()
        return end - self.started_at


_registry: dict[str, JobState] = {}
_registry_lock = threading.Lock()


def job_key(stage: str, project_root: Path | str) -> str:
    return f"{stage}:{Path(project_root).resolve()}"


def get_job(stage: str, project_root: Path | str) -> JobState | None:
    with _registry_lock:
        return _registry.get(job_key(stage, project_root))


def jobs_for_project(project_root: Path | str) -> list[JobState]:
    """Every registered job for this project, running or finished, newest first."""
    suffix = f":{Path(project_root).resolve()}"
    with _registry_lock:
        jobs = [job for key, job in _registry.items() if key.endswith(suffix)]
    return sorted(jobs, key=lambda job: job.started_at, reverse=True)


def _run(job: JobState, target: Callable[..., dict[str, Any] | None], args: tuple) -> None:
    try:
        result = target(job, *args)
    except StopProcessing:
        # The API honoured the stop flag mid-run: a stop, not a failure, so the
        # page shows the stop warning and the stage is not marked complete.
        logger.info("Background %s job stopped by request", job.stage)
        job._finish("stopped", result={"stopped": True})
        return
    except BaseException as exc:  # noqa: BLE001 - the thread must record *any* death
        logger.exception("Background %s job failed", job.stage)
        job._finish("failed", error=f"{type(exc).__name__}: {exc}", tb=traceback.format_exc())
        return
    # A worker that honoured a stop request reports it through result["stopped"].
    stopped = bool(result and result.get("stopped"))
    job._finish("stopped" if stopped else "completed", result=result or {})
    logger.info(
        "Background %s job %s after %.0fs (%d/%d)",
        job.stage,
        job.status,
        job.elapsed(),
        job.completed,
        job.total,
    )


def start_job(
    stage: str,
    project_root: Path | str,
    target: Callable[..., dict[str, Any] | None],
    *args: Any,
    on_complete: Callable[[JobState], None] | None = None,
    render_summary: Callable[[JobState], None] | None = None,
) -> JobState:
    """Run ``target(job, *args)`` on a daemon thread and register it.

    ``target`` must not call ``st.*`` -- there is no script-run context on the
    thread. It reports through the ``JobState`` it is handed and returns a
    result dict for the page to render once it re-attaches.

    The thread inherits the caller's ``contextvars`` (structured-logging
    context, ``widgets_offscreen``/``force_rerun`` scopes), so the worker logs
    and reads params exactly as the button press would have.

    Raises :class:`JobAlreadyRunning` when a job for the same stage and project
    is still active: a second click on the run button must not start a second
    loop over the same scenes on the same GPU.
    """
    key = job_key(stage, project_root)
    with _registry_lock:
        existing = _registry.get(key)
        if existing is not None and existing.is_active:
            raise JobAlreadyRunning(
                f"{stage} is already running for {project_root} "
                f"({existing.completed}/{existing.total} done, started {existing.elapsed():.0f}s ago)"
            )
        job = JobState(
            key=key,
            stage=stage,
            project_root=Path(project_root),
            on_complete=on_complete,
            render_summary=render_summary,
        )
        _registry[key] = job

    ctx = contextvars.copy_context()
    thread = threading.Thread(
        target=ctx.run,
        args=(_run, job, target, args),
        name=f"bfs2-job-{stage}",
        daemon=True,
    )
    thread.start()
    logger.info("Background %s job started for %s", stage, project_root)
    return job


#: The Pipeline page's run per project: which stages, the one running, and how it ended. The
#: sequencing lives in the script run (each stage is a job of its own), so this is how the
#: assistant's tools, on other threads, see where a page-started pipeline run is.
_pipeline_runs: dict[str, dict[str, Any]] = {}


def record_pipeline_run(project_root: Path | str, **fields: Any) -> None:
    """Start (``stages=``), advance (``current=``) or end (``outcome=``) the project's pipeline record."""
    key = str(Path(project_root).resolve())
    with _registry_lock:
        if "stages" in fields:
            _pipeline_runs[key] = {"started_at": time.time(), "finished_at": None, "current": None, "outcome": None}
        run = _pipeline_runs.get(key)
        if run is None:
            return
        run.update(fields)
        if fields.get("outcome") is not None:
            run["finished_at"] = time.time()


def pipeline_run(project_root: Path | str) -> dict[str, Any] | None:
    """A copy of the project's latest Pipeline-page run record, or None."""
    with _registry_lock:
        run = _pipeline_runs.get(str(Path(project_root).resolve()))
        return dict(run) if run is not None else None


def wait_for_job(job: JobState, on_tick: Callable[[JobState], None] | None = None, interval: float = 1.0) -> None:
    """Block until ``job`` finishes, calling ``on_tick`` every ``interval`` seconds.

    ``on_tick`` is where the page draws its progress widget; anything Streamlit
    raises from it (``StopException`` on a lost session, ``RerunException`` on a
    click) propagates to the caller -- the job itself keeps running.
    """
    while job.is_active:
        if on_tick is not None:
            on_tick(job)
        time.sleep(interval)
    if on_tick is not None:
        on_tick(job)
