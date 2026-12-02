"""Segment page: a run survives opening another page, uses both GPUs for one item, and a silent job is flagged.

Regression for a CAAX run (Oct 2026). The user opened the Performance page while segmentation
ran. The models -- a TensorRT engine build of a minute or more -- were loaded in the script run
before the background job started, so leaving the page during that load lost the build and the
job never started. Once it did run, a 3D Cellpose pass logged nothing for minutes, so the job
panel read as hung while it was still working.
"""

from __future__ import annotations

import ast
import inspect
import logging
import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app import stage_jobs  # noqa: E402
from bfs2.ui.streamlit_app.pages import segment  # noqa: E402


def _job(tmp_path: Path) -> bj.JobState:
    return bj.JobState(key="k", stage="segmentation", project_root=tmp_path)


@pytest.mark.unit
class TestJobStateProgress:
    def test_update_and_log_record_when_the_worker_last_reported(self, tmp_path):
        job = _job(tmp_path)
        job.last_progress_at = time.time() - 1000
        assert job.seconds_since_progress() >= 1000
        job.update(current="x")
        assert job.seconds_since_progress() < 5
        job.last_progress_at = time.time() - 1000
        job.log("info", "y")
        assert job.seconds_since_progress() < 5


class _PanelSt:
    """Just enough of ``st`` for render_job_panel's active branch; records what it draws."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.reruns: list[str | None] = []

    def fragment(self, **_k):
        return lambda fn: fn

    def rerun(self, scope=None):
        self.reruns.append(scope)

    def __getattr__(self, name):
        def _call(msg="", *_a, **_k):
            self.calls.append((name, str(msg)))

        return _call


def _render(tmp_path, monkeypatch, job, rec):
    monkeypatch.setattr(stage_jobs, "st", rec)
    monkeypatch.setattr(stage_jobs, "get_job", lambda *_a: job)
    stage_jobs.render_job_panel("segmentation", tmp_path, label="segmentation")


@pytest.mark.unit
class TestStalledJobPanel:
    def test_a_job_that_reports_progress_shows_no_warning(self, tmp_path, monkeypatch):
        rec = _PanelSt()
        _render(tmp_path, monkeypatch, _job(tmp_path), rec)
        assert not [c for c in rec.calls if c[0] == "warning"]
        assert rec.reruns == []

    def test_a_silent_job_is_flagged_inside_the_live_fragment(self, tmp_path, monkeypatch):
        """The fragment redraws every 2 s, so the warning appears without the user doing anything."""
        job = _job(tmp_path)
        job.last_progress_at = time.time() - stage_jobs.STALLED_JOB_SECONDS - 60
        rec = _PanelSt()
        _render(tmp_path, monkeypatch, job, rec)
        assert any(k == "warning" and "No progress reported for 11 minutes" in m for k, m in rec.calls)
        assert job.is_active and rec.reruns == []


@pytest.mark.unit
def test_log_detached_job_names_another_page_as_a_cause(tmp_path, caplog):
    """Opening another page stops the script exactly as a disconnect does; "session ended" read as a disconnect."""
    job = _job(tmp_path)
    with caplog.at_level(logging.WARNING):
        stage_jobs.log_detached_job(job, KeyboardInterrupt())
    assert "another page was opened" in caplog.text
    assert "the job continues in the background" in caplog.text


@pytest.mark.unit
class TestSegmentationPhaseMirror:
    def _emit(self, handler, message):
        handler.emit(logging.LogRecord("bfs2.segmentation.x", logging.INFO, __file__, 1, message, None, None))

    def test_milestones_follow_the_file_and_replace_each_other(self, tmp_path):
        job = _job(tmp_path)
        job.update(current="Segmenting S0/a.tif")
        mirror = segment._SegmentationPhaseMirror(job)
        self._emit(mirror, "Running nuclei segmentation with 3d_flows")
        assert job.current == "Segmenting S0/a.tif — nuclei: Cellpose 3D inference"
        self._emit(mirror, "Computing overlap matrix for 10 nuclei")
        assert job.current == "Segmenting S0/a.tif — matching nuclei to cells"

    def test_other_messages_leave_the_status_alone(self, tmp_path):
        job = _job(tmp_path)
        job.update(current="Segmenting S0/a.tif")
        self._emit(segment._SegmentationPhaseMirror(job), "ROI detected: (0, 1, 2, 3, 4, 5)")
        assert job.current == "Segmenting S0/a.tif"

    def test_two_jobs_running_at_once_leave_each_other_alone(self, tmp_path):
        """Records carry no job identity, so a second project's milestone must not land on this job."""
        jobs = [_job(tmp_path / "a"), _job(tmp_path / "b")]
        mirrors = [segment._SegmentationPhaseMirror(j) for j in jobs]
        seg_logger = logging.getLogger("bfs2.segmentation")
        for m in mirrors:
            seg_logger.addHandler(m)
        try:
            for j in jobs:
                j.update(current="Segmenting S0/a.tif")
            seg_logger.getChild("x").info("Running nuclei segmentation with 3d_flows")
        finally:
            for m in mirrors:
                seg_logger.removeHandler(m)
        assert [j.current for j in jobs] == ["Segmenting S0/a.tif"] * 2

    def test_a_milestone_before_any_file_is_shown_on_its_own(self, tmp_path):
        job = _job(tmp_path)
        self._emit(segment._SegmentationPhaseMirror(job), "No cached engine found, building")
        assert job.current.startswith("building a TensorRT engine")


@pytest.mark.unit
class TestPreloadModelCache:
    def test_returns_both_pools(self, monkeypatch):
        from bfs2.segmentation import orchestrator

        monkeypatch.setattr(orchestrator, "preload_segmentation_models", lambda **_: ({"n": 1}, {"c": 2}))
        assert segment._preload_model_cache({}, [0], True, 1) == ({"n": 1}, {"c": 2})

    def test_a_missing_model_dependency_stops_the_run(self, monkeypatch):
        """Per-call loading would let Cellpose substitute its default model without saying so."""
        from bfs2.segmentation import orchestrator

        def _missing(**_):
            raise orchestrator.ModelDependencyError("cpdino needs dinov3")

        monkeypatch.setattr(orchestrator, "preload_segmentation_models", _missing)
        with pytest.raises(orchestrator.ModelDependencyError):
            segment._preload_model_cache({}, [0], True, 1)

    def test_any_other_failure_falls_back_to_per_call_loading(self, monkeypatch):
        from bfs2.segmentation import orchestrator

        def _boom(**_):
            raise RuntimeError("CUDA out of memory")

        monkeypatch.setattr(orchestrator, "preload_segmentation_models", _boom)
        assert segment._preload_model_cache({}, [0], True, 1) is None


def _calls_in(node: ast.AST) -> set[str]:
    return {
        n.func.id if isinstance(n.func, ast.Name) else n.func.attr
        for n in ast.walk(node)
        if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))
    }


def _action_tree() -> ast.FunctionDef:
    tree = ast.parse(inspect.getsource(segment.run_segmentation_action))
    fn = tree.body[0]
    assert isinstance(fn, ast.FunctionDef)
    return fn


@pytest.mark.unit
def test_models_are_loaded_on_the_job_thread_not_in_the_script_run():
    """Leaving the page stops the script run, so a load there was lost and the job never started."""
    fn = _action_tree()
    nested = {n.name: n for n in fn.body if isinstance(n, ast.FunctionDef)}
    script_run = ast.Module(body=[n for n in fn.body if not isinstance(n, ast.FunctionDef)], type_ignores=[])
    assert not {"_preload_model_cache", "preload_segmentation_models"} & _calls_in(script_run)
    assert "_preload_model_cache" in _calls_in(nested["_segmentation_worker_body"])
    assert "start_or_attach" in _calls_in(script_run)


@pytest.mark.unit
def test_the_split_flag_is_restamped_from_the_workers_that_actually_run():
    """With one work item one worker runs, so the second GPU must go to the compartment split.

    The flag was stamped from ``batch_workers`` (auto: 2 on two GPUs), which turned the split off
    for a single file and left one GPU idle.
    """
    fn = _action_tree()
    stamps = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Subscript)
        and ast.unparse(n.targets[0].slice) == "SPLIT_FLAG"
    ]
    workers = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "n_workers" for t in n.targets)
    ]
    last = max(stamps, key=lambda n: n.lineno)
    assert ast.unparse(last.value) == "compartment_split_policy(n_workers=n_workers)"
    assert last.lineno > max(n.lineno for n in workers)
