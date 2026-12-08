"""Pipeline page: the status line says which stage runs and, separately, how many are done.

Regression for a two-stage run (Dec 2026). The line was "Running segment (2/2)" from the moment the
last stage STARTED. It read as both stages done, and the page then "kept spinning" for the 17 minutes
segmentation actually took.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app.pages import pipeline  # noqa: E402
from tests.test_ui.test_pipeline_pending_run import (  # noqa: E402, F401 - fixtures and fakes
    _clear_registries,
    _FakeCLI,
    _info,
    _pipeline_fakes,
    _RecordingSt,
    _synchronous_start,
    _wait,
)

pytestmark = pytest.mark.unit


def _status_lines(rec) -> list[str]:
    return [message for kind, message in rec.calls if kind == "text"]


class TestStageStatusText:
    def test_the_last_stage_starting_does_not_read_as_every_stage_done(self):
        assert pipeline.stage_status_text("segment", 2, 2) == "Running segment: stage 2 of 2, 1 stage done"

    def test_the_first_stage_says_nothing_is_done_yet(self):
        assert pipeline.stage_status_text("preprocess", 1, 2) == "Running preprocess: stage 1 of 2, no stage done yet"

    def test_several_done_stages_are_counted(self):
        assert pipeline.stage_status_text("features", 4, 6) == "Running features: stage 4 of 6, 3 stages done"

    def test_a_failed_stage_is_not_counted_as_done(self):
        """Continue-on-error: the stage before this one ended, but not well."""
        assert pipeline.stage_status_text("track", 3, 4, failed=1) == (
            "Running track: stage 3 of 4, 1 stage done, 1 failed"
        )
        assert pipeline.stage_status_text("segment", 2, 2, failed=1) == (
            "Running segment: stage 2 of 2, no stage done yet, 1 failed"
        )

    def test_the_position_is_never_written_as_a_fraction(self):
        for position in (1, 2, 3):
            assert "/" not in pipeline.stage_status_text("segment", position, 3)


def test_a_two_stage_run_shows_each_stage_position_and_the_stages_done(monkeypatch, tmp_path):
    completed: list[str] = []
    rec = _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["preprocess", "segment"],
        actions={
            "preprocess": lambda _p: completed.append("preprocessing"),
            "segment": lambda _p: completed.append("segmentation"),
        },
        completed=completed,
    )
    pipeline.run_full_pipeline({}, tmp_path / "proj", "beginning", False)
    assert _status_lines(rec) == [
        "Running preprocess: stage 1 of 2, no stage done yet",
        "Running segment: stage 2 of 2, 1 stage done",
    ]


def test_with_continue_on_error_a_failed_stage_is_reported_as_failed_not_done(monkeypatch, tmp_path):
    completed: list[str] = []

    def _boom(_params):
        raise RuntimeError("disk full")

    rec = _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["preprocess", "segment", "track"],
        actions={
            "preprocess": _boom,
            "segment": lambda _p: None,  # returns without marking itself complete
            "track": lambda _p: completed.append("tracking"),
        },
        completed=completed,
    )
    monkeypatch.setattr(
        pipeline, "get_param", lambda _p, key, default=None: True if key == "pipeline_continue_on_error" else default
    )
    pipeline.run_full_pipeline({}, tmp_path / "proj", "beginning", False)
    assert _status_lines(rec) == [
        "Running preprocess: stage 1 of 3, no stage done yet",
        "Running segment: stage 2 of 3, no stage done yet, 1 failed",
        "Running track: stage 3 of 3, no stage done yet, 2 failed",
    ]


def test_a_fallback_stage_counts_stages_not_files(monkeypatch, tmp_path):
    """Postprocess runs per file; the line used to count its files as steps ("Running postprocess (2/3)")."""
    completed: list[str] = []
    rec = _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["segment", "postprocess"],
        actions={"segment": lambda _p: completed.append("segmentation")},
        completed=completed,
    )
    monkeypatch.setattr(pipeline, "_build_file_infos", lambda _p, _d: [_info("a"), _info("b")])
    monkeypatch.setattr("bfs2.cli.BFS2CLI", lambda: _FakeCLI({"/data/a.nd2": True, "/data/b.nd2": True}))
    _synchronous_start(monkeypatch)
    pipeline.run_full_pipeline({}, tmp_path / "proj", "beginning", False)
    assert _status_lines(rec) == [
        "Running segment: stage 1 of 2, no stage done yet",
        "Running postprocess: stage 2 of 2, 1 stage done",
    ]


def test_a_resumed_run_counts_from_the_stages_that_ended_before_the_detach(monkeypatch, tmp_path):
    completed: list[str] = []
    rec = _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["unused"],
        actions={"track": lambda _p: completed.append("tracking"), "features": lambda _p: completed.append("features")},
        completed=completed,
    )
    pipeline.run_full_pipeline(
        {}, tmp_path / "proj", "beginning", False, resume_stages=["track", "features"], stages_before=2, failed_before=1
    )
    assert _status_lines(rec) == [
        "Running track: stage 3 of 4, 1 stage done, 1 failed",
        "Running features: stage 4 of 4, 2 stages done, 1 failed",
    ]


def test_a_detached_run_remembers_what_ended_before_it_and_the_resume_passes_it_on(monkeypatch, tmp_path):
    """Detach during segment (stage 2 of 3, after a failed preprocess): the resumed track is stage 3 of 3."""
    stop_exc = pipeline._SCRIPT_CONTROL_EXCEPTIONS[0]
    release = threading.Event()
    root = tmp_path / "proj"
    completed: list[str] = []

    def _preprocess(_params):
        raise RuntimeError("disk full")

    def _segment(_params):
        bj.start_job("segmentation", root, lambda j: release.wait(5) and {})
        raise stop_exc()

    _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["preprocess", "segment", "track"],
        actions={"preprocess": _preprocess, "segment": _segment, "track": lambda _p: None},
        completed=completed,
    )
    monkeypatch.setattr(
        pipeline, "get_param", lambda _p, key, default=None: True if key == "pipeline_continue_on_error" else default
    )
    try:
        with pytest.raises(pipeline._SCRIPT_CONTROL_EXCEPTIONS):
            pipeline.run_full_pipeline({}, root, "beginning", False)
    finally:
        release.set()
        _wait(bj.get_job("segmentation", root))
    pending = pipeline.pending_run(root)
    assert pending is not None
    assert (pending.stages_before, pending.failed) == (0, 1)

    completed.append("segmentation")
    monkeypatch.setattr(pipeline, "st", _RecordingSt())
    monkeypatch.setattr(pipeline, "finish_render", lambda _job: None)
    resumed: list[dict] = []
    monkeypatch.setattr(pipeline, "run_full_pipeline", lambda *_a, **kw: resumed.append(kw))
    pipeline.render_pending_run({}, Path(root))
    assert resumed == [{"resume_stages": ["track"], "stages_before": 2, "failed_before": 1}]


def test_a_resumed_run_with_a_failure_before_the_detach_does_not_end_as_completed(monkeypatch, tmp_path):
    """The status line says "1 failed"; the outcome under it must not then read "completed successfully"."""
    history: list[str] = []
    completed: list[str] = []
    rec = _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["unused"],
        actions={"track": lambda _p: completed.append("tracking")},
        history=history,
        completed=completed,
    )
    pipeline.run_full_pipeline(
        {}, tmp_path / "proj", "beginning", False, resume_stages=["track"], stages_before=2, failed_before=1
    )
    assert history == ["partial"]
    assert ("warning", "Pipeline finished with errors") in rec.calls
    assert not [message for kind, message in rec.calls if kind == "success"]


@pytest.mark.parametrize(
    "failed,outcome,drawn",
    [
        (1, "partial", ("warning", "Pipeline finished with errors")),
        (0, "completed", ("success", "Pipeline completed successfully!")),
    ],
)
def test_a_detached_last_stage_finishing_reports_a_failure_from_before_the_detach(
    monkeypatch, tmp_path, failed, outcome, drawn
):
    rec = _RecordingSt()
    history: list[str] = []
    monkeypatch.setattr(pipeline, "st", rec)
    monkeypatch.setattr(pipeline, "finish_render", lambda _job: None)
    monkeypatch.setattr(pipeline, "is_stage_completed", lambda s: s == "tracking")
    monkeypatch.setattr(pipeline, "save_run_history", lambda _root, _stages, status: history.append(status))
    job = bj.start_job("tracking", tmp_path, lambda j: {"ok": True})
    _wait(job)
    pipeline._remember_pending_run(
        tmp_path, pipeline.PendingPipelineRun(["segment", "track"], "track", False, stages_before=1, failed=failed)
    )
    pipeline.render_pending_run({}, tmp_path)
    assert history == [outcome]
    assert drawn in rec.calls
    assert pipeline.pending_run(tmp_path) is None
