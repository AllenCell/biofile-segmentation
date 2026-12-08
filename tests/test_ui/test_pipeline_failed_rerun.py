"""A stage that fails on a re-run must not pass for done because an earlier run marked it complete.

The Pipeline page used to ask only whether the stage was marked complete after its action returned. A
stage that had completed once (or whose outputs were found on disk when the project was opened) was
marked already, so a failed re-run was logged as "stage preprocess complete", the next stage started
on the old outputs, and the run ended "Pipeline completed successfully!" (seen on 2026-12-05). The
stage's own job now decides: one that ended "failed", or whose completion hook refused its result.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app import stage_jobs  # noqa: E402
from bfs2.ui.streamlit_app.pages import features as features_page  # noqa: E402
from bfs2.ui.streamlit_app.pages import pipeline  # noqa: E402
from bfs2.ui.streamlit_app.pages import segment as segment_page  # noqa: E402
from tests.test_ui.test_pipeline_pending_run import (  # noqa: E402, F401 - fixtures and fakes
    _clear_registries,
    _pipeline_fakes,
    _RecordingSt,
    _wait,
)

pytestmark = pytest.mark.unit


def _raises(_job):
    raise RuntimeError("raw file not found")


def _continue_on_error(monkeypatch) -> None:
    monkeypatch.setattr(
        pipeline, "get_param", lambda _p, key, default=None: True if key == "pipeline_continue_on_error" else default
    )


def _status_lines(rec) -> list[str]:
    return [message for kind, message in rec.calls if kind == "text"]


def test_a_stage_an_earlier_run_completed_fails_when_its_job_fails_and_the_run_stops_there(monkeypatch, tmp_path):
    root = tmp_path / "proj"
    completed = ["preprocessing"]  # an earlier run, or its outputs found on disk
    history: list[str] = []
    started: list[str] = []

    def _preprocess(_params):
        job = bj.start_job("preprocessing", root, _raises)
        _wait(job)
        stage_jobs.apply_completion(job)

    rec = _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["preprocess", "segment"],
        actions={"preprocess": _preprocess, "segment": lambda _p: started.append("segment")},
        history=history,
        completed=completed,
    )
    pipeline.run_full_pipeline({}, root, "beginning", False)
    assert started == []  # segmentation is not run on the outputs of the earlier run
    assert history == ["failed: preprocess"]
    assert ("error", "preprocess did not complete (see messages above)") in rec.calls
    assert not [message for kind, message in rec.calls if kind == "success"]


def test_a_job_whose_stage_refused_its_result_fails_the_stage_and_the_run_ends_with_errors(monkeypatch, tmp_path):
    """Every scene failed: the job itself ends "completed", and the stage's hook says it did not do the work."""
    root = tmp_path / "proj"
    completed = ["segmentation", "tracking"]
    history: list[str] = []

    def _segment(_params):
        job = bj.start_job(
            "segmentation",
            root,
            lambda j: {"failed_scenes": [("S0", "no model")], "total_objects": 0},
            on_complete=segment_page._segmentation_on_complete,
        )
        _wait(job)
        stage_jobs.apply_completion(job)

    rec = _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["segment", "track"],
        actions={"segment": _segment, "track": lambda _p: None},
        history=history,
        completed=completed,
    )
    _continue_on_error(monkeypatch)
    pipeline.run_full_pipeline({}, root, "beginning", False)
    assert _status_lines(rec) == [
        "Running segment: stage 1 of 2, no stage done yet",
        "Running track: stage 2 of 2, no stage done yet, 1 failed",
    ]
    assert history[0] == "failed: segment" and history[-1] == "partial"
    assert ("warning", "Pipeline finished with errors") in rec.calls


def test_a_rerun_with_nothing_left_to_do_still_counts_the_stage_as_done(monkeypatch, tmp_path):
    """Skip-if-exists: the job marks nothing new, and that is not a failure."""
    root = tmp_path / "proj"
    completed = ["features"]
    history: list[str] = []

    def _features(_params):
        job = bj.start_job(
            "features",
            root,
            lambda j: {"last_result": None, "any_failed": False},
            on_complete=features_page._features_on_complete,
        )
        _wait(job)
        stage_jobs.apply_completion(job)

    rec = _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["features"],
        actions={"features": _features},
        history=history,
        completed=completed,
    )
    pipeline.run_full_pipeline({}, root, "beginning", False)
    assert history == ["completed"]
    assert ("success", "Pipeline completed successfully!") in rec.calls


def test_a_failed_job_left_from_an_earlier_run_does_not_fail_a_stage_with_nothing_left_to_do(monkeypatch, tmp_path):
    """Tracking output exists: the action starts no job, says it skipped, and the marker decides as before."""
    root = tmp_path / "proj"
    _wait(bj.start_job("tracking", root, _raises))  # yesterday's failed attempt
    completed = ["tracking"]
    history: list[str] = []
    skips: list[str] = []
    _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["track"],
        actions={"track": lambda _p: skips.append("tracking")},  # what note_stage_skipped records
        history=history,
        completed=completed,
    )
    monkeypatch.setattr(pipeline, "stage_reports", lambda s: completed.count(s) + skips.count(s))
    pipeline.run_full_pipeline({}, root, "beginning", False)
    assert history == ["completed"]
    assert completed == ["tracking"]  # the skip marked nothing


def test_a_skip_does_not_stand_in_for_the_marker(monkeypatch, tmp_path):
    """Nothing left to do on a stage that is not marked complete ends as it did before: not complete."""
    root = tmp_path / "proj"
    history: list[str] = []
    skips: list[str] = []
    rec = _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["track"],
        actions={"track": lambda _p: skips.append("tracking")},
        history=history,
        completed=[],
    )
    monkeypatch.setattr(pipeline, "stage_reports", lambda s: skips.count(s))
    pipeline.run_full_pipeline({}, root, "beginning", False)
    assert history == ["failed: track"]
    assert ("error", "track did not complete (see messages above)") in rec.calls


def test_a_stage_whose_action_turns_its_inputs_down_fails_even_if_an_earlier_run_completed_it(monkeypatch, tmp_path):
    """ "No rows are marked selected": an st.error and an early return, no job and no report of completion."""
    root = tmp_path / "proj"
    completed = ["features", "tracking"]
    history: list[str] = []
    started: list[str] = []
    rec = _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["features", "track"],
        actions={"features": lambda _p: None, "track": lambda _p: started.append("track")},
        history=history,
        completed=completed,
    )
    pipeline.run_full_pipeline({}, root, "beginning", False)
    assert started == []
    assert history == ["failed: features"]
    assert ("error", "features did not complete (see messages above)") in rec.calls


def test_a_stage_that_attaches_to_a_job_already_running_fails_with_it(monkeypatch, tmp_path):
    """The stage was started from its own page; the pipeline's action attaches to that job."""
    root = tmp_path / "proj"
    release = threading.Event()

    def _target(_job):
        release.wait(5)
        raise RuntimeError("out of memory")

    running = bj.start_job("tracking", root, _target)
    completed = ["tracking"]
    history: list[str] = []

    def _track(_params):
        release.set()
        _wait(running)
        stage_jobs.apply_completion(running)

    _pipeline_fakes(
        monkeypatch, tmp_path, stages=["track"], actions={"track": _track}, history=history, completed=completed
    )
    pipeline.run_full_pipeline({}, root, "beginning", False)
    assert history == ["failed: track"]


def test_a_detached_stage_whose_result_was_refused_ends_the_run_as_failed(monkeypatch, tmp_path):
    rec = _RecordingSt()
    history: list[str] = []
    resumed: list[dict] = []
    monkeypatch.setattr(pipeline, "st", rec)
    monkeypatch.setattr(pipeline, "finish_render", lambda _job: None)
    monkeypatch.setattr(pipeline, "is_stage_completed", lambda s: s == "segmentation")  # marked by an earlier run
    monkeypatch.setattr(pipeline, "save_run_history", lambda _root, _stages, status: history.append(status))
    monkeypatch.setattr(pipeline, "run_full_pipeline", lambda *_a, **kw: resumed.append(kw))
    job = bj.start_job(
        "segmentation",
        tmp_path,
        lambda j: {"failed_scenes": [("S0", "no model")], "total_objects": 0},
        on_complete=segment_page._segmentation_on_complete,
    )
    _wait(job)
    pipeline._remember_pending_run(tmp_path, pipeline.PendingPipelineRun(["segment", "track"], "segment", False))
    pipeline.render_pending_run({}, Path(tmp_path))
    assert history == ["failed: segment (failed) after the UI session ended"]
    assert resumed == []  # tracking is not started on the masks of the earlier run


def test_the_resume_of_a_detached_run_waits_while_another_script_run_is_recording_the_stage(monkeypatch, tmp_path):
    """Another page claimed the completion hook and has not finished it: nothing is decided yet."""
    rec = _RecordingSt()
    polls: list = []
    rec.fragment = lambda **_k: lambda fn: polls.append(fn) or fn  # st.fragment(run_every=2)
    resumed: list[dict] = []
    history: list[str] = []
    monkeypatch.setattr(pipeline, "st", rec)
    monkeypatch.setattr(pipeline, "is_stage_completed", lambda s: True)  # marked by an earlier run
    monkeypatch.setattr(pipeline, "save_run_history", lambda _root, _stages, status: history.append(status))
    monkeypatch.setattr(pipeline, "run_full_pipeline", lambda *_a, **kw: resumed.append(kw))
    monkeypatch.setattr(stage_jobs, "_HOOK_WAIT_S", 0.01)
    job = bj.start_job("segmentation", tmp_path, lambda j: {"failed_scenes": [("S0", "no model")], "total_objects": 0})
    _wait(job)
    assert job.claim_completion()  # the other script run, still inside the hook
    pending = pipeline.PendingPipelineRun(["segment", "track"], "segment", False)
    pipeline._remember_pending_run(tmp_path, pending)
    pipeline.render_pending_run({}, Path(tmp_path))
    assert resumed == [] and history == []
    assert pipeline.pending_run(tmp_path) is pending  # still pending: the next draw decides
    assert any(kind == "info" and "still being recorded" in message for kind, message in rec.calls)
    # Nothing else redraws the page in this state, so the poll does, once the hook is done.
    (poll,) = polls
    assert not [kind for kind, _ in rec.calls if kind == "rerun"]
    job.completion_applied.set()
    poll()
    assert [kind for kind, _ in rec.calls if kind == "rerun"] == ["rerun"]


def test_a_stage_whose_completion_another_page_is_still_recording_is_not_built_on(monkeypatch, tmp_path):
    """The live run stopped waiting for the other page's hook: what it decides is not there to read."""
    root = tmp_path / "proj"
    completed = ["segmentation", "tracking"]  # marked by an earlier run
    history: list[str] = []
    started: list[str] = []
    monkeypatch.setattr(stage_jobs, "_HOOK_WAIT_S", 0.01)

    def _segment(_params):
        job = bj.start_job("segmentation", root, lambda j: {"failed_scenes": [], "total_objects": 3})
        _wait(job)
        assert job.claim_completion()  # another page claimed the hook and is still inside it
        assert stage_jobs.apply_completion(job) is False

    _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["segment", "track"],
        actions={"segment": _segment, "track": lambda _p: started.append("track")},
        history=history,
        completed=completed,
    )
    pipeline.run_full_pipeline({}, root, "beginning", False)
    assert started == []
    assert history == ["failed: segment"]
