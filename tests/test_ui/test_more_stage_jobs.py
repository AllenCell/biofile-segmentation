"""Postprocessing, plugins and classification actions as background jobs.

Same teardown as the stage pages: an OME-Zarr conversion of 8806 got through
every preprocessed folder and half of Raw, then stopped when the browser
websocket closed; the user had to click Convert again. Run All is now ONE job
so a lost session between conversion, copy and manifests cannot drop the later
steps.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")

from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_registry():
    with bj._registry_lock:
        bj._registry.clear()
    yield
    with bj._registry_lock:
        bj._registry.clear()


def _job(tmp_path: Path, stage: str = "postprocessing") -> bj.JobState:
    return bj.JobState(key="k", stage=stage, project_root=tmp_path)


def _capture_start(monkeypatch, module):
    """Replace start_or_attach with a recorder so the composed worker can be driven directly."""
    captured: dict = {}

    def fake_start(stage, project_root, target, *, on_complete, render_summary, label):
        captured.update(stage=stage, target=target, on_complete=on_complete, render_summary=render_summary)
        return None

    monkeypatch.setattr(module, "start_or_attach", fake_start)
    return captured


@pytest.mark.unit
class TestPostprocessSequence:
    def _plan(self, stage, ok=True, stopped=False, calls=None, on_complete=None):
        from bfs2.ui.streamlit_app.pages.postprocessing import StepPlan

        def target(job):
            (calls if calls is not None else []).append(stage)
            return {"ok": ok, "stopped": stopped}

        return StepPlan(
            stage=stage, label=stage, target=target, render_summary=lambda r, s: None, on_complete=on_complete
        )

    def test_runs_every_step_and_marks_the_stage_complete(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import postprocessing

        captured = _capture_start(monkeypatch, postprocessing)
        marked: list[str] = []
        monkeypatch.setattr(postprocessing, "add_completed_stage", lambda s: marked.append(s))
        calls: list[str] = []
        hooks: list[dict] = []
        plans = [
            self._plan("zarr_conversion", calls=calls, on_complete=lambda r: hooks.append(r)),
            self._plan("network_copy", calls=calls),
            self._plan("manifest_generation", calls=calls),
        ]
        postprocessing._run_postprocess_sequence(tmp_path, plans)
        assert captured["stage"] == "postprocessing"
        job = _job(tmp_path)
        result = captured["target"](job)
        assert calls == ["zarr_conversion", "network_copy", "manifest_generation"]
        assert result["ok"] is True and result["steps"] == calls
        job._finish("completed", result=result)
        captured["on_complete"](job)
        assert hooks == [{"ok": True, "stopped": False}]
        assert marked == ["postprocessing"]

    def test_stops_at_the_first_failed_step_and_does_not_mark_complete(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import postprocessing

        captured = _capture_start(monkeypatch, postprocessing)
        marked: list[str] = []
        monkeypatch.setattr(postprocessing, "add_completed_stage", lambda s: marked.append(s))
        calls: list[str] = []
        plans = [
            self._plan("zarr_conversion", ok=False, calls=calls),
            self._plan("network_copy", calls=calls),
        ]
        postprocessing._run_postprocess_sequence(tmp_path, plans)
        job = _job(tmp_path)
        result = captured["target"](job)
        assert calls == ["zarr_conversion"]
        assert result["ok"] is False
        assert [m.level for m in job.messages() if m.level == "error"] == ["error"]
        job._finish("completed", result=result)
        captured["on_complete"](job)
        assert marked == []

    def test_a_stop_request_halts_before_the_next_step(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import postprocessing

        captured = _capture_start(monkeypatch, postprocessing)
        calls: list[str] = []
        job = _job(tmp_path)

        def stopping_target(j):
            calls.append("first")
            j.request_stop()
            return {"ok": True}

        from bfs2.ui.streamlit_app.pages.postprocessing import StepPlan

        plans = [
            StepPlan(stage="a", label="a", target=stopping_target, render_summary=lambda r, s: None),
            self._plan("b", calls=calls),
        ]
        postprocessing._run_postprocess_sequence(tmp_path, plans)
        result = captured["target"](job)
        assert calls == ["first"]
        assert result["stopped"] is True

    def test_busy_reports_any_running_postprocess_job(self, tmp_path):
        import threading
        import time

        from bfs2.ui.streamlit_app.pages import postprocessing

        assert postprocessing._postprocess_busy(tmp_path) is None
        release = threading.Event()
        job = bj.start_job("network_copy", tmp_path, lambda j: release.wait(5) and {})
        try:
            assert postprocessing._postprocess_busy(tmp_path) == "network copy"
        finally:
            release.set()
            deadline = time.monotonic() + 5
            while job.is_active and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not job.is_active, "worker did not finish within 5s"


@pytest.mark.unit
class TestRunPlugins:
    def _plugin(self, success=True, raise_exc=None):
        def run(widget_params, project_root, input_images):
            if raise_exc:
                raise raise_exc
            return SimpleNamespace(
                success=success,
                error_message=None if success else "bad",
                output_paths={"a": project_root / "x"},
                summary={"n": 1},
            )

        return SimpleNamespace(run=run, output_layout=lambda root: root / "out")

    def test_each_plugin_is_recorded_and_manifest_failures_do_not_fail_the_run(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import plugins

        job = _job(tmp_path, "plugins")
        to_run = [
            ("good", self._plugin(), {}),
            ("bad", self._plugin(success=False), {}),
            ("boom", self._plugin(raise_exc=RuntimeError("x")), {}),
        ]
        import bfs2.postprocessing.plugin_manifest as manifest_mod

        def _boom_manifest(*_a, **_k):
            raise OSError("manifest dir is read-only")

        monkeypatch.setattr(manifest_mod, "write_plugin_manifest", _boom_manifest)
        result = plugins._run_plugins(job, to_run, tmp_path, input_images=None)
        names = [r["plugin_name"] for r in result["results"]]
        assert names == ["good", "bad", "boom"]
        assert [r["success"] for r in result["results"]] == [True, False, False]
        assert result["results"][0]["output_paths"] == {"a": str(tmp_path / "x")}
        assert result["results"][2]["error_message"] == "x"
        assert result["ok"] is False and result["stopped"] is False
        assert job.completed == 3

    def test_stop_request_halts_between_plugins(self, tmp_path):
        from bfs2.ui.streamlit_app.pages import plugins

        job = _job(tmp_path, "plugins")
        first = self._plugin()

        def stopping_run(widget_params, project_root, input_images):
            job.request_stop()
            return first.run(widget_params, project_root, input_images)

        stopping = SimpleNamespace(run=stopping_run, output_layout=first.output_layout)
        result = plugins._run_plugins(job, [("a", stopping, {}), ("b", self._plugin(), {})], tmp_path, None)
        assert [r["plugin_name"] for r in result["results"]] == ["a"]
        assert result["stopped"] is True

    def test_on_complete_stores_results_for_the_page(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import plugins

        stored: dict = {}
        monkeypatch.setattr(plugins, "set_state", lambda k, v: stored.update({k: v}))
        job = _job(tmp_path, "plugins")
        job._finish("completed", result={"results": [{"plugin_name": "p", "success": True}]})
        plugins._plugins_on_complete(job)
        assert stored == {"plugin_results": [{"plugin_name": "p", "success": True}]}


@pytest.mark.unit
def test_prediction_completion_marks_the_stage_only_on_success(tmp_path, monkeypatch):
    from bfs2.ui.streamlit_app.pages import classification

    marked: list = []
    monkeypatch.setattr(classification, "add_completed_stage", lambda s, save_to_csv=False: marked.append(s))
    ok = _job(tmp_path, "classifier_prediction")
    ok._finish("completed", result={"ok": True})
    classification._prediction_on_complete(ok)
    failed = _job(tmp_path, "classifier_prediction")
    failed._finish("failed", error="x")
    classification._prediction_on_complete(failed)
    assert marked == ["classification"]


@pytest.mark.unit
def test_training_and_prediction_workers_make_no_streamlit_calls():
    import inspect

    from bfs2.ui.streamlit_app.pages import classification, plugins, postprocessing, track

    for fn in (classification._train_classifier, classification._predict_all_cells, plugins._run_plugins):
        assert "st." not in inspect.getsource(fn), f"{fn.__name__} runs on a job thread; no st.* allowed"
    for page, name in (
        (track, "_autotune_worker"),
        (postprocessing, "_copy_worker"),
        (postprocessing, "_manifest_worker"),
    ):
        src = inspect.getsource(page)
        body = src[src.index(f"def {name}(") :].split("return StepPlan(")[0].split("start_or_attach(")[0]
        assert "st." not in body, f"{name} runs on a job thread; no st.* allowed"


class _RecordingSt:
    """Records st.* calls a summary renderer makes; ``st.fragment`` runs the body inline."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def fragment(self, **_k):
        return lambda fn: fn

    def __getattr__(self, name):
        def _call(msg="", *_a, **_k):
            self.calls.append((name, str(msg)))

        return _call


@pytest.mark.unit
class TestReviewFollowUps:
    def test_plugins_on_complete_keeps_prior_results_when_the_job_has_no_payload(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import plugins

        stored: list = []
        monkeypatch.setattr(plugins, "set_state", lambda k, v: stored.append((k, v)))
        job = _job(tmp_path, "plugins")
        job._finish("failed", error="boom")
        plugins._plugins_on_complete(job)
        assert stored == [], "a failed job with no payload must not erase the previous plugin_results"
        job2 = _job(tmp_path, "plugins")
        job2._finish("completed", result={"results": [{"plugin_name": "p", "success": True}]})
        plugins._plugins_on_complete(job2)
        assert stored == [("plugin_results", [{"plugin_name": "p", "success": True}])]

    def test_zarr_conversion_summary_reports_a_failed_job_instead_of_success(self, monkeypatch):
        from bfs2.ui.streamlit_app.pages import postprocessing

        rec = _RecordingSt()
        monkeypatch.setattr(postprocessing, "st", rec)
        postprocessing._render_zarr_conversion_result({}, "failed")
        kinds = [k for k, _ in rec.calls]
        assert kinds == ["error"], f"a failed job drew {rec.calls}"
        rec.calls.clear()
        postprocessing._render_zarr_conversion_result({"total": 2, "folders": [], "failed_folders": []}, "completed")
        assert [k for k, _ in rec.calls] == ["success"]

    @pytest.mark.parametrize(
        ("copy_result", "expected_error"),
        [
            ({"status": "error", "error": "Cannot create network directory"}, "Cannot create network directory"),
            ({"status": "no_files", "total": 0}, "no files matched the selected package items"),
        ],
    )
    def test_network_copy_worker_fails_on_non_completed_statuses(
        self, tmp_path, monkeypatch, copy_result, expected_error
    ):
        import bfs2.postprocessing.manifest_generator as mg
        from bfs2.ui.streamlit_app.pages import postprocessing

        monkeypatch.setattr(mg, "copy_to_network", lambda **_k: copy_result)
        monkeypatch.setattr(postprocessing, "_build_processing_params_item", lambda _root: None)
        plan = postprocessing._prepare_network_copy(
            project_root=tmp_path,
            package_items=[{"path": str(tmp_path / "a.zarr"), "type": "zarr", "relative_path": "a.zarr"}],
            dataset_name="ds",
            network_base=str(tmp_path / "share"),
            overwrite=False,
            n_workers=1,
        )
        assert plan is not None
        result = plan.target(_job(tmp_path, "network_copy"))
        assert result["ok"] is False
        assert result["error"] == expected_error
        rec = _RecordingSt()
        monkeypatch.setattr(postprocessing, "st", rec)
        postprocessing._render_network_copy_result(result, "completed")
        assert rec.calls == [("error", f"Network copy error: {expected_error}")]

    def test_network_copy_worker_passes_counts_through_on_completion(self, tmp_path, monkeypatch):
        import bfs2.postprocessing.manifest_generator as mg
        from bfs2.ui.streamlit_app.pages import postprocessing

        monkeypatch.setattr(
            mg, "copy_to_network", lambda **_k: {"status": "completed", "success": 3, "failed": 1, "total_mb": 2.5}
        )
        monkeypatch.setattr(postprocessing, "_build_processing_params_item", lambda _root: None)
        plan = postprocessing._prepare_network_copy(
            project_root=tmp_path,
            package_items=[{"path": str(tmp_path / "a.zarr"), "type": "zarr", "relative_path": "a.zarr"}],
            dataset_name="ds",
            network_base=str(tmp_path / "share"),
            overwrite=False,
            n_workers=1,
        )
        assert plan is not None
        result = plan.target(_job(tmp_path, "network_copy"))
        assert result == {"ok": False, "error": None, "success": 3, "failed": 1, "total_mb": 2.5}

    def test_training_summary_falls_back_to_the_job_error(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app.pages import classification

        rec = _RecordingSt()
        monkeypatch.setattr(classification, "st", rec)
        job = _job(tmp_path, "classifier_training")
        job._finish("completed", result={"ok": False})
        job.error = "cuML raised"
        classification._render_training_summary(job)
        assert rec.calls == [("error", "cuML raised")]

    def test_stopped_result_is_filed_as_stopped_by_the_job_runner(self, tmp_path):
        from bfs2.ui.streamlit_app.pages import classification

        job = _job(tmp_path, "classifier_training")
        bj._run(job, lambda j: classification._stopped_result(["note"]), ())
        assert job.status == "stopped"
        assert job.result["notes"] == ["note"]

    def test_classifier_workers_check_for_a_stop_request(self):
        import inspect

        from bfs2.ui.streamlit_app.pages import classification

        for worker in (classification._train_classifier, classification._predict_all_cells):
            assert "job.stop_requested" in inspect.getsource(worker), f"{worker.__name__} ignores Stop Processing"

    def test_job_panel_names_no_stop_control_for_an_unstoppable_worker(self, tmp_path, monkeypatch):
        from bfs2.ui.streamlit_app import stage_jobs

        job = bj.start_job("auto_tuning", tmp_path, lambda j: None)
        # Replacing get_job drives the panel's active branch regardless of the real worker.
        rec = _RecordingSt()
        monkeypatch.setattr(stage_jobs, "st", rec)
        monkeypatch.setattr(
            stage_jobs,
            "get_job",
            lambda *_a: SimpleNamespace(
                is_active=True,
                completed=0,
                total=1,
                elapsed=lambda: 0.0,
                seconds_since_progress=lambda: 0.0,
                progress=lambda: 0.0,
                current="",
                messages=list,
            ),
        )
        try:
            stage_jobs.render_job_panel("auto_tuning", tmp_path, label="auto-tuning", stoppable=False)
        except Exception:  # noqa: BLE001 - st.fragment is faked away; the info text is what matters
            pass
        info = [m for k, m in rec.calls if k == "info"]
        assert info and "cannot be stopped" in info[0] and "Stop Processing" not in info[0]
        deadline = time.monotonic() + 5
        while job.is_active and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not job.is_active, "worker did not finish within 5s"
