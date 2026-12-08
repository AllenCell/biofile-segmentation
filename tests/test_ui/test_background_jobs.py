"""The background job registry that keeps a stage loop alive across a reload.

Streamlit stops a script run the moment its websocket closes
(``disconnect_session`` -> ``request_script_stop``), regardless of
``server.disconnectedSessionTTL``. A stage loop that lives inside the script
run therefore dies at its next ``st.*`` write whenever the user reloads the
page, the tab is discarded or the laptop sleeps. ``background_jobs`` moves the
loop onto a daemon thread the page merely observes.
"""

from __future__ import annotations

import contextvars
import threading
import time

import pytest

from bfs2.ui.streamlit_app import background_jobs as bj


@pytest.fixture(autouse=True)
def _clear_registry():
    with bj._registry_lock:
        bj._registry.clear()
    yield
    with bj._registry_lock:
        bj._registry.clear()


def _wait(job: bj.JobState, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while job.is_active and time.time() < deadline:
        time.sleep(0.01)
    assert not job.is_active, "job did not finish in time"


@pytest.mark.unit
def test_start_job_runs_target_on_another_thread_and_records_result(tmp_path):
    seen: dict[str, object] = {}

    def target(job: bj.JobState, n: int) -> dict:
        seen["thread"] = threading.current_thread().name
        job.update(total=n)
        for i in range(n):
            job.update(completed=i + 1, current=f"item {i}")
            job.log("info", f"done {i}")
        return {"count": n}

    job = bj.start_job("segmentation", tmp_path, target, 3)
    _wait(job)
    assert job.status == "completed"
    assert job.result == {"count": 3}
    assert job.completed == 3 and job.total == 3
    assert job.progress() == 1.0
    assert seen["thread"] == "bfs2-job-segmentation"
    assert [m.text for m in job.messages()] == ["done 0", "done 1", "done 2"]
    assert bj.get_job("segmentation", tmp_path) is job


@pytest.mark.unit
def test_target_exception_marks_job_failed_with_the_error(tmp_path):
    def target(job: bj.JobState) -> dict:
        raise RuntimeError("cuBLAS exploded")

    job = bj.start_job("segmentation", tmp_path, target)
    _wait(job)
    assert job.status == "failed"
    assert job.error == "RuntimeError: cuBLAS exploded"
    assert job.finished_at is not None


@pytest.mark.unit
def test_second_start_while_active_is_refused(tmp_path):
    release = threading.Event()

    def target(job: bj.JobState) -> dict:
        release.wait(5)
        return {}

    first = bj.start_job("segmentation", tmp_path, target)
    with pytest.raises(bj.JobAlreadyRunning, match="already running"):
        bj.start_job("segmentation", tmp_path, target)
    # A different stage or project is a different job.
    other = bj.start_job("features", tmp_path, target)
    assert other is not first
    release.set()
    _wait(first)
    _wait(other)
    # Once finished, the key can be reused.
    again = bj.start_job("segmentation", tmp_path, target)
    assert again is not first
    release.set()
    _wait(again)


@pytest.mark.unit
def test_worker_reporting_stopped_sets_stopped_status(tmp_path):
    def target(job: bj.JobState) -> dict:
        while not job.stop_requested:
            time.sleep(0.01)
        return {"stopped": True}

    job = bj.start_job("segmentation", tmp_path, target)
    job.request_stop()
    _wait(job)
    assert job.status == "stopped"


@pytest.mark.unit
def test_stop_processing_escaping_the_worker_is_a_stop_not_a_failure(tmp_path):
    """run_preprocessing/run_tracking raise StopProcessing when the stop flag
    is honoured mid-run; the page must show a stop, not a failure."""
    from bfs2.utils.stop_flag import StopProcessing

    def target(job: bj.JobState) -> dict:
        raise StopProcessing("stop requested")

    job = bj.start_job("preprocessing", tmp_path, target)
    _wait(job)
    assert job.status == "stopped"
    assert job.error is None
    assert job.result == {"stopped": True}


@pytest.mark.unit
def test_messages_after_returns_only_newer_messages(tmp_path):
    job = bj.JobState(key="k", stage="segmentation", project_root=tmp_path)
    job.log("info", "a")
    job.log("warning", "b")
    seq = job.messages()[-1].seq
    job.log("info", "c")
    assert [m.text for m in job.messages_after(seq)] == ["c"]
    assert [m.text for m in job.messages_after(0)] == ["a", "b", "c"]


@pytest.mark.unit
def test_message_history_is_bounded(tmp_path):
    job = bj.JobState(key="k", stage="segmentation", project_root=tmp_path)
    for i in range(bj.MESSAGE_HISTORY + 50):
        job.log("info", str(i))
    kept = job.messages()
    assert len(kept) == bj.MESSAGE_HISTORY
    assert kept[0].text == "50"


@pytest.mark.unit
def test_wait_for_job_ticks_until_done_and_on_tick_errors_do_not_stop_the_job(tmp_path):
    """The page's progress widget raising (StopException on a lost session) must
    propagate to the caller while the worker keeps running to completion."""
    release = threading.Event()

    def target(job: bj.JobState) -> dict:
        release.wait(5)
        return {"ok": True}

    job = bj.start_job("segmentation", tmp_path, target)

    class Torn(BaseException):
        pass

    def on_tick(j: bj.JobState) -> None:
        raise Torn()

    with pytest.raises(Torn):
        bj.wait_for_job(job, on_tick, interval=0.01)
    assert job.is_active  # the worker is untouched by the page's exception
    release.set()
    ticks: list[str] = []
    bj.wait_for_job(job, lambda j: ticks.append(j.status), interval=0.01)
    assert job.status == "completed"
    assert ticks[-1] == "completed"  # a final tick runs after the job finishes


@pytest.mark.unit
def test_worker_inherits_the_callers_contextvars(tmp_path):
    """The stage runs on exactly the scoped context the button press had
    (widgets_offscreen / force_rerun / structured-logging context)."""
    var: contextvars.ContextVar[str] = contextvars.ContextVar("bfs2_test_var", default="unset")
    token = var.set("from-script-run")
    try:

        def target(job: bj.JobState) -> dict:
            return {"seen": var.get()}

        job = bj.start_job("segmentation", tmp_path, target)
    finally:
        var.reset(token)
    _wait(job)
    assert job.result == {"seen": "from-script-run"}


@pytest.mark.unit
def test_claim_completion_is_won_exactly_once_and_never_while_running(tmp_path):
    job = bj.JobState(key="k", stage="segmentation", project_root=tmp_path)
    assert job.claim_completion() is False  # still running
    job._finish("completed", result={})
    assert job.claim_completion() is True
    assert job.claim_completion() is False
    assert job.acknowledged is True


@pytest.mark.unit
def test_elapsed_is_frozen_once_finished(tmp_path):
    def target(job: bj.JobState) -> dict:
        return {}

    job = bj.start_job("segmentation", tmp_path, target)
    _wait(job)
    first = job.elapsed()
    time.sleep(0.02)
    assert job.elapsed() == first


def test_amend_current_holds_the_lock_so_a_concurrent_update_is_not_overwritten(tmp_path):
    """A text built from an earlier read must not put back what another thread replaced meanwhile."""
    job = bj.JobState(key="k", stage="segmentation", project_root=tmp_path)
    job.update(total=3, completed=1, current="Processed 1/3: a.tif")
    before = job.last_progress_at
    other = threading.Thread(target=lambda: job.update(completed=2, current="Processed 2/3: b.tif"))

    def amend(current: str) -> str:
        other.start()
        other.join(0.2)
        assert other.is_alive()  # the other thread's update waits until this one is written
        return f"{current} — nuclei: building masks"

    job.amend_current(amend)
    other.join(5)
    assert not other.is_alive()
    assert (job.completed, job.current) == (2, "Processed 2/3: b.tif")
    assert job.last_progress_at >= before
