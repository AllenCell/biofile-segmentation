"""The Pipeline page after a torn-down script run.

Each stage survives a lost browser session (it runs on a job thread), but the
sequencing lives in the script run and used to end with the stages not yet
started lost. The run is now remembered as pending; the Run tab re-attaches to
the in-flight stage's job and resumes the rest when it finishes. The
classify/plugins/postprocess CLI fallback also runs as one job now.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app.pages import pipeline  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_registries():
    with bj._registry_lock:
        bj._registry.clear()
    with pipeline._PENDING_LOCK:
        pipeline._PENDING_RUNS.clear()
    yield
    with bj._registry_lock:
        bj._registry.clear()
    with pipeline._PENDING_LOCK:
        pipeline._PENDING_RUNS.clear()


class _RecordingSt:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __getattr__(self, name):
        def _call(msg="", *_a, **_k):
            self.calls.append((name, str(msg)))

        return _call


class _FakeCLI:
    """``_run_batch_pipeline`` stand-in: one scripted outcome per input path."""

    def __init__(self, outcomes: dict) -> None:
        self.outcomes = outcomes
        self.calls: list[dict] = []

    def _run_batch_pipeline(self, **kw):
        self.calls.append(kw)
        outcome = self.outcomes[kw["input_path"]]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _info(name: str, **extra) -> dict:
    return {"input_path": f"/data/{name}.nd2", "stem": name, "params": {"p": 1}, **extra}


def _wait(job: bj.JobState) -> None:
    deadline = threading.Event()
    for _ in range(500):
        if not job.is_active:
            return
        deadline.wait(0.01)
    raise AssertionError("job did not finish")


@pytest.mark.unit
def test_job_stage_name_uses_state_names_for_actions_and_a_pipeline_prefix_for_the_fallback():
    assert pipeline._job_stage_name("segment") == "segmentation"
    assert pipeline._job_stage_name("track") == "tracking"
    assert pipeline._job_stage_name("postprocess") == "pipeline_postprocess"
    assert pipeline._job_stage_name("classify") == "pipeline_classify"


@pytest.mark.unit
def test_pending_run_remaining_is_everything_after_the_in_flight_stage():
    run = pipeline.PendingPipelineRun(["preprocess", "segment", "track", "features"], "segment", False)
    assert run.remaining() == ["track", "features"]
    assert pipeline.PendingPipelineRun(["segment"], "segment", True).remaining() == []


@pytest.mark.unit
class TestFallbackWorker:
    def _run(self, tmp_path, cli, infos, **kw):
        job = bj.JobState(key="k", stage="pipeline_postprocess", project_root=tmp_path)
        kw.setdefault("continue_on_error", False)
        result = pipeline._run_fallback_stage(
            job, cli=cli, stage="postprocess", file_infos=infos, gpu=False, force_rerun=False, **kw
        )
        return job, result

    def test_updates_the_hints_the_next_stage_reads_and_reports_ok(self, tmp_path):
        infos = [_info("a"), _info("b", masks_path=Path("/old"))]
        cli = _FakeCLI({"/data/a.nd2": {"success": True, "masks_path": "/m/a"}, "/data/b.nd2": True})
        job, result = self._run(tmp_path, cli, infos)
        assert result == {"ok": True, "stopped": False, "failed": [], "done": 2}
        assert infos[0]["masks_path"] == "/m/a"
        assert infos[1]["masks_path"] == Path("/old"), "a bare True keeps the previous hint"
        assert [c["stages"] for c in cli.calls] == [["postprocess"], ["postprocess"]]
        assert cli.calls[0]["output_dir"] == str(tmp_path)
        assert job.completed == 2

    def test_stops_at_the_first_failure_unless_continue_on_error(self, tmp_path):
        cli = _FakeCLI({"/data/a.nd2": False, "/data/b.nd2": True})
        job, result = self._run(tmp_path, cli, [_info("a"), _info("b")])
        assert result == {"ok": False, "stopped": False, "failed": ["a"], "done": 1}
        assert len(cli.calls) == 1
        assert [m.level for m in job.messages()] == ["error"]

        cli = _FakeCLI({"/data/a.nd2": False, "/data/b.nd2": True})
        _job, result = self._run(tmp_path, cli, [_info("a"), _info("b")], continue_on_error=True)
        assert result == {"ok": False, "stopped": False, "failed": ["a"], "done": 2}
        assert len(cli.calls) == 2

    def test_an_exception_is_a_failure_reported_on_the_job_not_a_crash(self, tmp_path):
        cli = _FakeCLI({"/data/a.nd2": RuntimeError("disk gone"), "/data/b.nd2": True})
        job, result = self._run(tmp_path, cli, [_info("a"), _info("b")])
        assert result["failed"] == ["a"] and result["ok"] is False
        assert "disk gone" in job.messages()[0].text

    def test_a_stop_request_ends_the_loop_between_files(self, tmp_path):
        infos = [_info("a"), _info("b")]
        job = bj.JobState(key="k", stage="pipeline_postprocess", project_root=tmp_path)

        class _StoppingCLI(_FakeCLI):
            def _run_batch_pipeline(self, **kw):
                job.request_stop()
                return super()._run_batch_pipeline(**kw)

        cli = _StoppingCLI({"/data/a.nd2": True, "/data/b.nd2": True})
        result = pipeline._run_fallback_stage(
            job, cli=cli, stage="postprocess", file_infos=infos, gpu=False, force_rerun=False, continue_on_error=False
        )
        assert result == {"ok": False, "stopped": True, "failed": [], "done": 1}
        assert len(cli.calls) == 1


def _pipeline_fakes(monkeypatch, tmp_path, *, stages, actions=None, history=None, completed=None):
    """Wire ``run_full_pipeline`` to fakes; returns the recorded st calls."""
    from bfs2.ui.streamlit_app import state as state_mod

    rec = _RecordingSt()
    store: dict = {"pipeline_stop_requested": False}

    class _FakeSt:
        @staticmethod
        def progress(_value, **_k):
            return rec

        @staticmethod
        def empty():
            return rec

    monkeypatch.setattr(pipeline, "st", _FakeSt)
    monkeypatch.setattr(pipeline, "_compute_enabled_stages", lambda _p: list(stages))
    monkeypatch.setattr(pipeline, "_stage_action_runners", lambda: dict(actions or {}))
    monkeypatch.setattr(pipeline, "is_stage_completed", lambda s: s in (completed if completed is not None else []))
    monkeypatch.setattr(
        pipeline, "add_completed_stage", lambda s, *_a, **_k: completed.append(s) if completed is not None else None
    )
    # An action that appends to ``completed`` is one that reported its stage complete in this run
    # (add_completed_stage counts as the action's answer for its stage).
    monkeypatch.setattr(pipeline, "stage_reports", lambda s: (completed if completed is not None else []).count(s))
    monkeypatch.setattr(pipeline, "get_param", lambda _p, _k, default=None: default)
    monkeypatch.setattr(pipeline, "set_state", lambda k, v: store.__setitem__(k, v))
    monkeypatch.setattr(pipeline, "get_state", lambda k, default=None: store.get(k, default))
    monkeypatch.setattr(state_mod, "add_log_message", lambda *_a, **_k: None)
    recorded = history if history is not None else []
    monkeypatch.setattr(pipeline, "save_run_history", lambda _root, _stages, status_text: recorded.append(status_text))
    return rec


@pytest.mark.unit
def test_teardown_while_the_stage_job_is_running_files_the_run_as_detached_and_remembers_it(monkeypatch, tmp_path):
    """The stage keeps going on its thread; the sequencing must know to come back for the rest."""
    stop_exc = pipeline._SCRIPT_CONTROL_EXCEPTIONS[0]
    history: list[str] = []
    release = threading.Event()
    root = tmp_path / "proj"

    def _segment(_params):
        bj.start_job("segmentation", root, lambda j: release.wait(5) and {})
        raise stop_exc()

    _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["segment", "track"],
        actions={"segment": _segment, "track": lambda _p: None},
        history=history,
    )
    try:
        with pytest.raises(pipeline._SCRIPT_CONTROL_EXCEPTIONS):
            pipeline.run_full_pipeline({}, root, "beginning", True)
        assert history == [
            "detached: UI session ended during segment; the stage continues in the background and the pipeline "
            "resumes from the Run tab"
        ]
        pending = pipeline.pending_run(root)
        assert pending is not None
        assert pending.in_flight == "segment" and pending.remaining() == ["track"] and pending.force_rerun is True
    finally:
        release.set()
        job = bj.get_job("segmentation", root)
        if job is not None:
            _wait(job)


@pytest.mark.unit
def test_teardown_with_no_job_running_is_still_an_abort(monkeypatch, tmp_path):
    stop_exc = pipeline._SCRIPT_CONTROL_EXCEPTIONS[0]
    history: list[str] = []

    def _segment(_params):
        raise stop_exc()

    _pipeline_fakes(monkeypatch, tmp_path, stages=["segment"], actions={"segment": _segment}, history=history)
    with pytest.raises(pipeline._SCRIPT_CONTROL_EXCEPTIONS):
        pipeline.run_full_pipeline({}, tmp_path / "proj", "beginning", False)
    assert history == ["aborted: UI session ended during segment"]
    assert pipeline.pending_run(tmp_path / "proj") is None


@pytest.mark.unit
class TestRenderPendingRun:
    def _pending(self, root, in_flight="segment", stages=("segment", "track")):
        pipeline._remember_pending_run(root, pipeline.PendingPipelineRun(list(stages), in_flight, False))

    def _wire(self, monkeypatch, *, completed=(), history=None):
        rec = _RecordingSt()
        monkeypatch.setattr(pipeline, "st", rec)
        monkeypatch.setattr(pipeline, "finish_render", lambda _job: None)
        monkeypatch.setattr(pipeline, "is_stage_completed", lambda s: s in completed)
        recorded = history if history is not None else []
        monkeypatch.setattr(
            pipeline, "save_run_history", lambda _root, _stages, status_text: recorded.append(status_text)
        )
        resumed: list[dict] = []
        monkeypatch.setattr(pipeline, "run_full_pipeline", lambda *a, **kw: resumed.append({"args": a, **kw}))
        return rec, resumed

    def test_nothing_pending_draws_nothing(self, monkeypatch, tmp_path):
        rec, resumed = self._wire(monkeypatch)
        pipeline.render_pending_run({}, tmp_path)
        assert rec.calls == [] and resumed == []

    def test_a_still_running_stage_shows_its_panel_and_keeps_the_entry(self, monkeypatch, tmp_path):
        rec, resumed = self._wire(monkeypatch)
        panels: list[str] = []
        monkeypatch.setattr(pipeline, "render_job_panel", lambda stage, _root, *, label: panels.append(stage))
        release = threading.Event()
        job = bj.start_job("segmentation", tmp_path, lambda j: release.wait(5) and {})
        self._pending(tmp_path)
        try:
            pipeline.render_pending_run({}, tmp_path)
        finally:
            release.set()
            _wait(job)
        assert panels == ["segmentation"]
        assert rec.calls and rec.calls[0][0] == "info" and "track start automatically" in rec.calls[0][1]
        assert pipeline.pending_run(tmp_path) is not None, "the entry must outlive this render"
        assert resumed == []

    def test_a_finished_stage_resumes_exactly_the_remaining_stages(self, monkeypatch, tmp_path):
        history: list[str] = []
        rec, resumed = self._wire(monkeypatch, completed=("segmentation",), history=history)
        job = bj.start_job("segmentation", tmp_path, lambda j: {"ok": True})
        _wait(job)
        self._pending(tmp_path, stages=("segment", "track", "features"))
        pipeline.render_pending_run({"x": 1}, tmp_path)
        assert resumed == [
            {
                "args": ({"x": 1}, tmp_path, "beginning", False),
                "resume_stages": ["track", "features"],
                "stages_before": 1,
                "failed_before": 0,
            }
        ]
        assert pipeline.pending_run(tmp_path) is None, "claimed once; a second tab must not resume it again"
        assert history == [], "the resumed run records its own outcome"

    def test_a_failed_stage_records_the_failure_and_does_not_resume(self, monkeypatch, tmp_path):
        history: list[str] = []
        rec, resumed = self._wire(monkeypatch, history=history)

        def _boom(_job):
            raise RuntimeError("cuda gone")

        job = bj.start_job("segmentation", tmp_path, _boom)
        _wait(job)
        self._pending(tmp_path)
        pipeline.render_pending_run({}, tmp_path)
        assert resumed == []
        assert history == ["failed: segment (failed) after the UI session ended"]
        assert any(k == "error" and "Continue From = segmentation" in m for k, m in rec.calls)

    def test_a_completed_run_that_did_not_mark_its_stage_is_a_failure(self, monkeypatch, tmp_path):
        history: list[str] = []
        _rec, resumed = self._wire(monkeypatch, completed=(), history=history)
        job = bj.start_job("segmentation", tmp_path, lambda j: {"ok": False})
        _wait(job)
        self._pending(tmp_path)
        pipeline.render_pending_run({}, tmp_path)
        assert resumed == [] and history == ["failed: segment (completed) after the UI session ended"]

    def test_the_last_stage_finishing_completes_the_run(self, monkeypatch, tmp_path):
        history: list[str] = []
        rec, resumed = self._wire(monkeypatch, completed=("tracking",), history=history)
        job = bj.start_job("tracking", tmp_path, lambda j: {"ok": True})
        _wait(job)
        self._pending(tmp_path, in_flight="track")
        pipeline.render_pending_run({}, tmp_path)
        assert resumed == [] and history == ["completed"]
        assert ("success", "Pipeline completed successfully!") in rec.calls

    def test_a_run_detached_in_its_place_is_left_pending(self, monkeypatch, tmp_path):
        history: list[str] = []
        rec, resumed = self._wire(monkeypatch, completed=("segmentation",), history=history)
        job = bj.start_job("segmentation", tmp_path, lambda j: {"ok": True})
        _wait(job)
        self._pending(tmp_path, stages=("segment", "track"))
        newer = pipeline.PendingPipelineRun(["track", "features"], "track", False)
        real_take = pipeline._take_pending_run

        def detach_newer_then_take(root, expected=None):
            pipeline._remember_pending_run(root, newer)
            return real_take(root, expected)

        monkeypatch.setattr(pipeline, "_take_pending_run", detach_newer_then_take)
        pipeline.render_pending_run({}, tmp_path)
        assert pipeline.pending_run(tmp_path) is newer
        assert resumed == [] and history == []

    def test_a_pending_entry_whose_job_is_gone_is_dropped_and_filed_as_ended(self, monkeypatch, tmp_path):
        """Dropped silently, the run's record kept saying "detached" and refused Claude's presses for good."""
        history: list[str] = []
        rec, resumed = self._wire(monkeypatch, history=history)
        bj.record_pipeline_run(tmp_path, stages=["segment", "track"])
        self._pending(tmp_path)
        pipeline.render_pending_run({}, tmp_path)
        assert pipeline.pending_run(tmp_path) is None and rec.calls == [] and resumed == []
        assert history == ["ended: segment (its job is no longer registered) after the UI session ended"]
        assert bj.pipeline_run(tmp_path)["outcome"] == "ended: segment (its job is no longer registered)"


@pytest.mark.unit
class TestSettleDetachedRun:
    """A run detached during its last stage is filed once that stage ends, without the Pipeline page."""

    @pytest.fixture(autouse=True)
    def _history(self, monkeypatch, tmp_path):
        self.history: list[str] = []
        monkeypatch.setattr(pipeline, "save_run_history", lambda _root, _stages, status: self.history.append(status))
        yield
        with bj._registry_lock:
            bj._pipeline_runs.pop(str(tmp_path.resolve()), None)

    def _detach(self, root, stages=("preprocess", "segment"), in_flight="segment"):
        bj.record_pipeline_run(root, stages=list(stages))
        bj.record_pipeline_run(root, current=in_flight, outcome=f"detached: UI session ended during {in_flight}")
        pipeline._remember_pending_run(root, pipeline.PendingPipelineRun(list(stages), in_flight, False))

    def test_the_last_stage_finishing_files_the_run_as_ended(self, tmp_path):
        job = bj.start_job("segmentation", tmp_path, lambda j: {"total_objects": 7297})
        _wait(job)
        self._detach(tmp_path)
        assert pipeline.settle_detached_run(tmp_path) is True
        assert pipeline.pending_run(tmp_path) is None
        assert bj.pipeline_run(tmp_path)["outcome"] == "ended: segment finished in the background"
        assert self.history == ["ended: segment finished in the background after the UI session ended"]
        assert not job.acknowledged, "the Segment page still applies the stage's own completion"

    def test_a_failed_last_stage_files_a_failure(self, tmp_path):
        def _boom(_job):
            raise RuntimeError("cuda gone")

        job = bj.start_job("segmentation", tmp_path, _boom)
        _wait(job)
        self._detach(tmp_path)
        assert pipeline.settle_detached_run(tmp_path) is True
        assert bj.pipeline_run(tmp_path)["outcome"] == "failed: segment (failed)"

    def test_a_running_stage_is_left_alone(self, tmp_path):
        release = threading.Event()
        job = bj.start_job("segmentation", tmp_path, lambda j: release.wait(5) and {})
        self._detach(tmp_path)
        try:
            assert pipeline.settle_detached_run(tmp_path) is False
            assert pipeline.pending_run(tmp_path) is not None
            assert bj.pipeline_run(tmp_path)["outcome"].startswith("detached")
        finally:
            release.set()
            _wait(job)

    def test_stages_left_to_start_wait_for_the_pipeline_page(self, tmp_path):
        job = bj.start_job("segmentation", tmp_path, lambda j: {"total_objects": 1})
        _wait(job)
        self._detach(tmp_path, stages=("segment", "track"))
        assert pipeline.settle_detached_run(tmp_path) is False
        assert pipeline.pending_run(tmp_path).remaining() == ["track"]
        assert self.history == []

    def test_a_run_detached_meanwhile_is_not_claimed_in_place_of_the_one_inspected(self, monkeypatch, tmp_path):
        job = bj.start_job("segmentation", tmp_path, lambda j: {"total_objects": 1})
        _wait(job)
        self._detach(tmp_path)
        newer = pipeline.PendingPipelineRun(["track", "features"], "track", False)
        real_get_job = pipeline.get_job

        def get_job_then_detach_another(stage, root):
            found = real_get_job(stage, root)
            with pipeline._PENDING_LOCK:
                pipeline._PENDING_RUNS[str(root)] = newer
            return found

        monkeypatch.setattr(pipeline, "get_job", get_job_then_detach_another)
        assert pipeline.settle_detached_run(tmp_path) is False
        assert pipeline.pending_run(tmp_path) is newer
        assert self.history == []

    def test_a_failed_history_write_still_files_the_outcome(self, monkeypatch, tmp_path):
        def unreadable_history(*_a):
            raise ValueError("bad .bfs_history.json")

        monkeypatch.setattr(pipeline, "save_run_history", unreadable_history)
        job = bj.start_job("segmentation", tmp_path, lambda j: {"total_objects": 1})
        _wait(job)
        self._detach(tmp_path)
        assert pipeline.settle_detached_run(tmp_path) is True
        assert bj.pipeline_run(tmp_path)["outcome"] == "ended: segment finished in the background"

    def test_a_failed_stage_with_stages_left_is_filed_too(self, tmp_path):
        """The page would record the failure and start nothing, so there is nothing to wait for."""

        def _boom(_job):
            raise RuntimeError("cuda gone")

        job = bj.start_job("segmentation", tmp_path, _boom)
        _wait(job)
        self._detach(tmp_path, stages=("segment", "track"))
        assert pipeline.settle_detached_run(tmp_path) is True
        assert pipeline.pending_run(tmp_path) is None
        assert bj.pipeline_run(tmp_path)["outcome"] == "failed: segment (failed)"

    def test_nothing_pending_is_a_no_op(self, tmp_path):
        assert pipeline.settle_detached_run(tmp_path) is False
        assert self.history == []


def _synchronous_start(monkeypatch):
    """Run the job target on the calling thread and apply completion, as attach_to_job would."""

    def fake_start(stage, project_root, target, *, on_complete, render_summary, label):
        job = bj.JobState(key=stage, stage=stage, project_root=Path(project_root))
        job.on_complete = on_complete
        bj._run(job, target, ())
        if job.claim_completion() and job.status != "failed" and on_complete is not None:
            on_complete(job)
        return job

    monkeypatch.setattr(pipeline, "start_or_attach", fake_start)


@pytest.mark.unit
class TestFallbackStageAsAJob:
    def _drive(self, monkeypatch, tmp_path, outcomes, *, infos=None):
        history: list[str] = []
        completed: list[str] = []
        rec = _pipeline_fakes(monkeypatch, tmp_path, stages=["postprocess"], history=history, completed=completed)
        monkeypatch.setattr(pipeline, "_build_file_infos", lambda _p, _d: infos or [_info("a"), _info("b")])
        cli = _FakeCLI(outcomes)
        monkeypatch.setattr("bfs2.cli.BFS2CLI", lambda: cli)
        _synchronous_start(monkeypatch)
        pipeline.run_full_pipeline({}, tmp_path / "proj", "beginning", False)
        return rec, history, completed, cli

    def test_a_clean_run_marks_the_stage_and_completes(self, monkeypatch, tmp_path):
        rec, history, completed, cli = self._drive(monkeypatch, tmp_path, {"/data/a.nd2": True, "/data/b.nd2": True})
        assert len(cli.calls) == 2
        assert completed == ["postprocessing"]
        assert history == ["completed"]
        assert ("success", "Pipeline completed successfully!") in rec.calls

    def test_a_failed_input_is_recorded_and_the_stage_stays_unmarked(self, monkeypatch, tmp_path):
        rec, history, completed, _cli = self._drive(monkeypatch, tmp_path, {"/data/a.nd2": False, "/data/b.nd2": True})
        assert completed == []
        assert history == ["failed: postprocess on a"]
        assert any(k == "error" and "postprocess failed on a" in m for k, m in rec.calls)

    def test_a_stop_request_inside_the_job_ends_the_run_as_stopped(self, monkeypatch, tmp_path):
        history: list[str] = []
        completed: list[str] = []
        _pipeline_fakes(monkeypatch, tmp_path, stages=["postprocess"], history=history, completed=completed)
        monkeypatch.setattr(pipeline, "_build_file_infos", lambda _p, _d: [_info("a"), _info("b")])
        monkeypatch.setattr("bfs2.cli.BFS2CLI", lambda: _FakeCLI({}))

        def fake_start(stage, project_root, target, *, on_complete, render_summary, label):
            job = bj.JobState(key=stage, stage=stage, project_root=Path(project_root))
            job.request_stop()
            bj._run(job, target, ())
            return job

        monkeypatch.setattr(pipeline, "start_or_attach", fake_start)
        pipeline.run_full_pipeline({}, tmp_path / "proj", "beginning", False)
        assert history == ["stopped"] and completed == []


@pytest.mark.unit
def test_resuming_with_force_rerun_keeps_the_completed_stage_markers(monkeypatch, tmp_path):
    """The stages before the detached one are done; Force Rerun must not wipe their markers on resume."""
    resets: list[bool] = []
    monkeypatch.setattr(pipeline, "reset_all_stages", lambda: resets.append(True))
    completed = ["segmentation"]
    _pipeline_fakes(
        monkeypatch,
        tmp_path,
        stages=["segment", "track"],
        actions={"segment": lambda _p: None, "track": lambda _p: completed.append("tracking")},
        history=[],
        completed=completed,
    )
    pipeline.run_full_pipeline({}, tmp_path / "proj", "beginning", True, resume_stages=["track"])
    assert resets == [], "a resumed run must keep the finished stages' markers"
    assert completed == ["segmentation", "tracking"]

    pipeline.run_full_pipeline({}, tmp_path / "proj", "beginning", True)
    assert resets == [True], "a fresh Force Rerun run still resets them"
