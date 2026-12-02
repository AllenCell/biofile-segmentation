"""Page-side job plumbing shared by every stage page, and each stage's
completion hook (the session-state writes the worker thread cannot make).

Preprocessing, features and tracking were ported after segmentation: the same
websocket-close teardown that killed the 465-scene segmentation would end a
10h preprocess at its ``st.success`` and leave the stage unmarked.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app import stage_jobs  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_registry():
    with bj._registry_lock:
        bj._registry.clear()
    yield
    with bj._registry_lock:
        bj._registry.clear()


def _finished(tmp_path: Path, stage: str, status: str = "completed", **result) -> bj.JobState:
    job = bj.JobState(key="k", stage=stage, project_root=tmp_path)
    job._finish(status, result=result)
    return job


@pytest.mark.unit
class TestApplyCompletion:
    def test_hook_runs_once_and_only_when_not_failed(self, tmp_path):
        seen: list[str] = []
        job = _finished(tmp_path, "tracking")
        job.on_complete = lambda j: seen.append(j.status)
        assert stage_jobs.apply_completion(job) is True
        assert stage_jobs.apply_completion(job) is False
        assert seen == ["completed"]

        failed = _finished(tmp_path, "tracking", status="failed")
        failed.on_complete = lambda j: seen.append("never")
        assert stage_jobs.apply_completion(failed) is True
        assert seen == ["completed"]

    def test_active_job_is_not_acknowledged(self, tmp_path):
        job = bj.JobState(key="k", stage="tracking", project_root=tmp_path)
        job.on_complete = lambda j: (_ for _ in ()).throw(AssertionError("must not run"))
        assert stage_jobs.apply_completion(job) is False
        assert job.acknowledged is False

    def test_stopped_job_still_runs_the_hook(self, tmp_path):
        """A stopped features run must clear the stop flag; the hook decides."""
        seen: list[str] = []
        job = _finished(tmp_path, "features", status="stopped")
        job.on_complete = lambda j: seen.append(j.status)
        stage_jobs.apply_completion(job)
        assert seen == ["stopped"]


@pytest.mark.unit
class TestActiveJobHelpers:
    def test_active_job_and_stop(self, tmp_path):
        import threading
        import time

        release = threading.Event()

        def target(job):
            release.wait(5)
            return {}

        assert stage_jobs.active_job("tracking", tmp_path) is None
        job = bj.start_job("tracking", tmp_path, target)
        assert stage_jobs.active_job("tracking", tmp_path) is job
        stage_jobs.stop_active_job("tracking", tmp_path)
        assert job.stop_requested is True
        release.set()
        deadline = time.monotonic() + 5
        while job.is_active and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not job.is_active, "worker did not finish within 5s"
        assert stage_jobs.active_job("tracking", tmp_path) is None
        stage_jobs.stop_active_job("tracking", tmp_path)  # no active job: a no-op


@pytest.mark.unit
class TestPreprocessingOnComplete:
    def test_success_persists_routing_before_marking_complete(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import preprocessing

        calls: list[tuple] = []
        monkeypatch.setattr(preprocessing, "set_state", lambda k, v: calls.append(("state", k)))
        monkeypatch.setattr(preprocessing, "set_param", lambda k, v, save=True: calls.append(("param", k, v)))
        monkeypatch.setattr(preprocessing, "add_completed_stage", lambda s: calls.append(("stage", s)))
        job = _finished(
            tmp_path,
            "preprocessing",
            success=True,
            result={"success": True},
            summary_metrics={},
            output_dir=str(tmp_path),
            output_folder="Raw_Denoised",
            lf_nuclei_channel_index=3,
            lf_cell_channel_index=None,
        )
        preprocessing._preprocessing_on_complete(job, primary_nuc_idx=0)
        assert calls[-1] == ("stage", "preprocessing")
        assert ("param", "preproc_output_folder", "Raw_Denoised") in calls
        assert ("param", "lf_nuclei_channel_index", "3") in calls
        assert not any(c[0] == "param" and c[1] == "lf_cell_channel_index" for c in calls)

    def test_merged_nuclei_channel_is_registered_and_noted(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app import params as params_mod
        from bfs2.ui.streamlit_app.pages import preprocessing

        updates: list[dict] = []
        monkeypatch.setattr(preprocessing, "set_state", lambda k, v: None)
        monkeypatch.setattr(preprocessing, "set_param", lambda k, v, save=True: None)
        monkeypatch.setattr(preprocessing, "add_completed_stage", lambda s: None)
        monkeypatch.setattr(params_mod, "batch_update_params", lambda d, save, backup: updates.append(d))
        job = _finished(
            tmp_path,
            "preprocessing",
            success=True,
            result={},
            summary_metrics={"merged_nuclei_channel_index": 4, "nuclei_merge_method": "max"},
            output_dir=str(tmp_path),
            output_folder="Raw",
        )
        preprocessing._preprocessing_on_complete(job, primary_nuc_idx=1)
        assert updates == [
            {
                "ch4_name": "nuclei_merged",
                "ch4_description": "Merged nuclei channel (method=max)",
                "merged_nuclei_channel_index": "4",
            }
        ]
        assert "C4" in job.result["merge_notice"] and "as C1" in job.result["merge_notice"]

    def test_failure_writes_nothing(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import preprocessing

        calls: list = []
        monkeypatch.setattr(preprocessing, "add_completed_stage", lambda s: calls.append(s))
        monkeypatch.setattr(preprocessing, "set_state", lambda k, v: calls.append(k))
        job = _finished(tmp_path, "preprocessing", success=False, error="boom", output_folder="Raw")
        preprocessing._preprocessing_on_complete(job, primary_nuc_idx=0)
        assert calls == []


@pytest.mark.unit
class TestFeaturesOnComplete:
    def test_all_sources_ok_marks_complete(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import features

        calls: list = []
        monkeypatch.setattr(features, "set_state", lambda k, v: calls.append(("state", k)))
        monkeypatch.setattr(features, "add_completed_stage", lambda s: calls.append(("stage", s)))
        job = _finished(tmp_path, "features", last_result={"n": 1}, any_failed=False, sources=[], stopped=False)
        features._features_on_complete(job)
        assert calls == [("state", "features_result"), ("stage", "features")]

    def test_a_failed_source_or_a_stop_leaves_stage_unmarked(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import features

        calls: list = []
        monkeypatch.setattr(features, "add_completed_stage", lambda s: calls.append(s))
        monkeypatch.setattr(features, "set_state", lambda k, v: calls.append(k))
        failed = _finished(tmp_path, "features", last_result={"n": 1}, any_failed=True)
        features._features_on_complete(failed)
        assert calls == []
        stopped = _finished(tmp_path, "features", status="stopped", last_result=None, any_failed=False)
        features._features_on_complete(stopped)
        assert calls == []


@pytest.mark.unit
class TestTrackingOnComplete:
    def test_success_marks_complete_and_failure_does_not(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import track

        calls: list = []
        monkeypatch.setattr(track, "set_state", lambda k, v: calls.append(("state", k)))
        monkeypatch.setattr(track, "add_completed_stage", lambda s: calls.append(("stage", s)))
        ok = _finished(tmp_path, "tracking", success=True, result={"num_tracks": 3}, num_tracks=3)
        track._tracking_on_complete(ok)
        assert calls == [("state", "tracking_result"), ("stage", "tracking")]
        calls.clear()
        bad = _finished(tmp_path, "tracking", success=False, error="x", result={})
        track._tracking_on_complete(bad)
        assert calls == []
