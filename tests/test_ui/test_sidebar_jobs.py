"""Sidebar notices for background jobs, and the panel header that refreshes.

After a reload the app lands on Home while the job's panel lives on its own
page (seen on the real-data check: the segmentation kept running but nothing on
Home said so). The sidebar now names every running or unshown job with a button
to its page, and the panel's counts moved inside the refreshing fragment.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app import stage_jobs  # noqa: E402
from bfs2.ui.streamlit_app.pages import pipeline  # noqa: E402


@pytest.fixture(autouse=True)
def _clear():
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
    def __init__(self, clicked: set[str] | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.clicked = clicked or set()

    def fragment(self, **_k):
        return lambda fn: fn

    def button(self, label, key=None, **_k):
        self.calls.append(("button", label))
        return label in self.clicked

    def __getattr__(self, name):
        def _call(msg="", *_a, **_k):
            self.calls.append((name, str(msg)))

        return _call


def _finish(job: bj.JobState) -> None:
    deadline = time.monotonic() + 5
    while job.is_active and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not job.is_active


@pytest.mark.unit
def test_jobs_for_project_lists_only_that_project_newest_first(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    j1 = bj.start_job("segmentation", a, lambda j: {})
    _finish(j1)
    j2 = bj.start_job("tracking", a, lambda j: {})
    _finish(j2)
    other = bj.start_job("segmentation", b, lambda j: {})
    _finish(other)
    assert [j.stage for j in bj.jobs_for_project(a)] == ["tracking", "segmentation"]
    assert [j.stage for j in bj.jobs_for_project(b)] == ["segmentation"]
    assert bj.jobs_for_project(tmp_path / "none") == []


@pytest.mark.unit
class TestSidebarNotices:
    def test_a_running_job_points_at_its_page(self, tmp_path):
        release = threading.Event()
        job = bj.start_job("zarr_conversion", tmp_path, lambda j: release.wait(5) and {})
        job.update(total=200, completed=40)
        try:
            notices = stage_jobs.sidebar_job_notices(tmp_path)
        finally:
            release.set()
            _finish(job)
        assert len(notices) == 1
        page, message, kind = notices[0]
        assert (page, kind) == ("postprocessing", "running")
        assert "OME-Zarr conversion is running in the background (40/200 done" in message

    def test_a_finished_but_unshown_job_is_listed_until_acknowledged(self, tmp_path):
        job = bj.start_job("segmentation", tmp_path, lambda j: {"ok": True})
        _finish(job)
        [(page, message, kind)] = stage_jobs.sidebar_job_notices(tmp_path)
        assert (page, kind) == ("segmentation", "completed")
        assert "Segmentation finished (completed)" in message
        assert job.claim_completion()
        assert stage_jobs.sidebar_job_notices(tmp_path) == []

    def test_a_failed_job_carries_its_status(self, tmp_path):
        def _boom(_j):
            raise RuntimeError("x")

        job = bj.start_job("classifier_training", tmp_path, _boom)
        _finish(job)
        [(page, message, kind)] = stage_jobs.sidebar_job_notices(tmp_path)
        assert (page, kind) == ("classification", "failed")
        assert "Classifier training finished (failed)" in message

    def test_a_detached_pipeline_run_is_listed(self, tmp_path):
        pipeline._remember_pending_run(tmp_path, pipeline.PendingPipelineRun(["segment", "track"], "segment", False))
        [(page, message, kind)] = stage_jobs.sidebar_job_notices(tmp_path)
        assert (page, kind) == ("pipeline", "running")
        assert "detached during segment" in message

    def test_every_job_stage_the_pages_register_has_a_page(self):
        import inspect
        import re

        from bfs2.ui.streamlit_app.pages import (
            classification,
            features,
            plugins,
            postprocessing,
            preprocessing,
            profiling,
            segment,
            track,
        )

        registered: set[str] = set()
        for mod in (classification, features, plugins, postprocessing, preprocessing, profiling, segment, track):
            registered |= set(re.findall(r'start_or_attach\(\s*"([a-z_]+)"', inspect.getsource(mod)))
        for stage in ("classify", "profiling", "plugins", "postprocess"):
            registered.add(pipeline._job_stage_name(stage))
        missing = registered - set(stage_jobs.JOB_PAGES)
        assert not missing, f"job stages without a sidebar page: {missing}"
        assert set(stage_jobs.PAGE_NAMES) >= {page for page, _ in stage_jobs.JOB_PAGES.values()}


@pytest.mark.unit
class TestRenderSidebarJobs:
    def test_nothing_to_show_draws_nothing(self, tmp_path, monkeypatch):
        rec = _RecordingSt()
        monkeypatch.setattr(stage_jobs, "st", rec)
        stage_jobs.render_sidebar_jobs(tmp_path, current_page="home")
        assert rec.calls == []

    def test_lists_the_job_with_a_button_to_its_page(self, tmp_path, monkeypatch):
        rec = _RecordingSt()
        monkeypatch.setattr(stage_jobs, "st", rec)
        job = bj.start_job("segmentation", tmp_path, lambda j: {"ok": True})
        _finish(job)
        stage_jobs.render_sidebar_jobs(tmp_path, current_page="home")
        kinds = [k for k, _ in rec.calls]
        assert kinds == ["subheader", "success", "button"]
        assert rec.calls[2] == ("button", "Open Segment")

    def test_a_finished_job_is_not_listed_on_its_own_page(self, tmp_path, monkeypatch):
        """The panel on that page shows the result; a sidebar line saying it was not shown yet would be wrong."""
        rec = _RecordingSt()
        monkeypatch.setattr(stage_jobs, "st", rec)
        job = bj.start_job("segmentation", tmp_path, lambda j: {"ok": True})
        _finish(job)
        stage_jobs.render_sidebar_jobs(tmp_path, current_page="segmentation")
        assert rec.calls == []

    def test_a_running_job_is_listed_on_its_own_page_without_a_button(self, tmp_path, monkeypatch):
        rec = _RecordingSt()
        monkeypatch.setattr(stage_jobs, "st", rec)
        release = threading.Event()
        job = bj.start_job("segmentation", tmp_path, lambda j: release.wait(5) and {})
        try:
            stage_jobs.render_sidebar_jobs(tmp_path, current_page="segmentation")
        finally:
            release.set()
            _finish(job)
        assert [k for k, _ in rec.calls] == ["subheader", "info"]

    def test_the_button_navigates(self, tmp_path, monkeypatch):
        rec = _RecordingSt(clicked={"Open Postprocess"})
        monkeypatch.setattr(stage_jobs, "st", rec)
        stored: list = []
        monkeypatch.setattr(stage_jobs, "set_state", lambda k, v: stored.append((k, v)))
        release = threading.Event()
        job = bj.start_job("postprocessing", tmp_path, lambda j: release.wait(5) and {})
        try:
            stage_jobs.render_sidebar_jobs(tmp_path, current_page="home")
        finally:
            release.set()
            _finish(job)
        assert stored == [("current_page", "postprocessing")]
        assert ("rerun", "") in rec.calls


@pytest.mark.unit
def test_job_panel_header_counts_refresh_with_the_fragment(tmp_path, monkeypatch):
    """The header used to be drawn once outside the fragment and read 1/25 for the whole run."""
    rec = _RecordingSt()
    monkeypatch.setattr(stage_jobs, "st", rec)
    fake = SimpleNamespace(
        is_active=True,
        completed=1,
        total=25,
        elapsed=lambda: 60.0,
        seconds_since_progress=lambda: 0.0,
        progress=lambda: 0.04,
        current="",
        messages=list,
    )
    monkeypatch.setattr(stage_jobs, "get_job", lambda *_a: fake)
    stage_jobs.render_job_panel("segmentation", tmp_path, label="segmentation")
    fake.completed = 13
    stage_jobs.render_job_panel("segmentation", tmp_path, label="segmentation")
    infos = [m for k, m in rec.calls if k == "info"]
    assert len(infos) == 2 and "(1/25 done" in infos[0] and "(13/25 done" in infos[1]
