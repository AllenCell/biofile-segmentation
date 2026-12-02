"""Every entry point reaches run_profiling with the CSV's settings: ``bfs profile``, ``bfs batch``,
REST and the Streamlit page's worker."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from bfs2.types.results import ProfilingResult

pytestmark = pytest.mark.unit

_ROWS = [
    {"task": "PNSB", "status": "ok", "mAP": 0.5, "accuracy": 0.5, "n_groups": 2, "fraction_retrieved": 1.0},
    {"task": "NSCB", "status": "not scored: no pairs"},
]


@pytest.fixture
def captured(tmp_path):
    seen: dict = {}

    def fake(request, progress_callback=None, output_callback=None):
        seen["request"] = request
        if output_callback:
            output_callback("PNSB: mAP 0.5000")
        return ProfilingResult(success=True, output_dir=tmp_path / "profiling", n_profiles=3, metrics=_ROWS)

    with patch("bfs2.api.run_profiling", fake):
        yield seen


# --- bfs profile ---------------------------------------------------------------------


def test_console_routes_profile_and_applies_overrides(tmp_path, captured, capsys):
    import fire

    from bfs2.cli_entry import BFS2Console

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "processing_parameters.csv").write_text(
        "Parameter,Value,Stage,Description\nprof_tasks,PNSB,profiling,\nprof_seed,3,profiling,\n", encoding="utf-8"
    )
    rc = fire.Fire(
        BFS2Console,
        command=["profile", str(tmp_path), "--prof_feature_families=cp,gpu", "--prof_corrections=none"],
    )
    request = captured["request"]
    assert rc == 0
    assert request.output_dir == tmp_path.resolve()
    assert request.feature_families == ("cp", "gpu")
    assert request.corrections == ()
    assert request.tasks == ("PNSB",) and request.seed == 3  # from the project's CSV
    out = capsys.readouterr().out
    assert "PNSB: mAP 0.5000" in out and "3 profiles" in out


def test_profile_rejects_non_profiling_overrides(tmp_path, captured):
    from bfs2.cli import BFS2CLI

    assert BFS2CLI().profile(str(tmp_path), seg_model="cpsam") == 1
    assert "request" not in captured


def test_profile_reports_a_failed_run(tmp_path):
    from bfs2.cli import BFS2CLI

    with patch(
        "bfs2.api.run_profiling",
        lambda request, progress_callback=None, output_callback=None: ProfilingResult(
            success=False, error_message="boom"
        ),
    ):
        assert BFS2CLI().profile(str(tmp_path)) == 1


# --- bfs batch --stages profiling ---------------------------------------------------------------


def test_batch_stage_uses_the_features_table_from_the_run(tmp_path, captured, capsys):
    from bfs2.cli import BFS2CLI

    table = tmp_path / "features" / "run.parquet"
    table.parent.mkdir()
    table.write_bytes(b"")
    ok = BFS2CLI()._run_batch_pipeline(
        input_path="",
        output_dir=str(tmp_path),
        stages=["profiling"],
        params={"prof_tasks": "PNSB,NSCB"},
        gpu=False,
        verbose=False,
        features_path_hint=table,
    )
    assert ok["success"] is True
    assert captured["request"].feature_table == table
    assert captured["request"].tasks == ("PNSB", "NSCB")
    out = capsys.readouterr().out
    assert "    PNSB: mAP 0.5000" in out and "Profiling complete" in out


def test_batch_stage_ignores_a_features_directory_from_the_run(tmp_path, captured):
    from bfs2.cli import BFS2CLI

    BFS2CLI()._run_batch_pipeline(
        input_path="",
        output_dir=str(tmp_path),
        stages=["profiling"],
        params={},
        gpu=False,
        verbose=False,
        features_path_hint=tmp_path,
    )
    assert captured["request"].feature_table is None


def test_batch_stage_fails_on_a_failed_run(tmp_path):
    from bfs2.cli import BFS2CLI

    with patch(
        "bfs2.api.run_profiling",
        lambda request, progress_callback=None, output_callback=None: ProfilingResult(
            success=False, error_message="no table"
        ),
    ):
        ok = BFS2CLI()._run_batch_pipeline(
            input_path="", output_dir=str(tmp_path), stages=["profiling"], params={}, gpu=False, verbose=False
        )
    assert ok is False


# --- REST ----------------------------------------------------------------------------------------


def test_rest_job_builds_the_request_via_the_adapter(tmp_path, captured):
    pytest.importorskip("fastapi")
    from bfs2.service import app as service_app

    model = service_app.ProfilingRequestModel(output_dir=str(tmp_path), params={"prof_null_size": 5000})
    job = service_app._create_job("profiling", tmp_path)
    asyncio.run(service_app._run_profiling_job(job.job_id, model))
    assert captured["request"].null_size == 5000
    assert service_app._jobs[job.job_id].status == service_app.JobStatus.COMPLETED
    assert service_app._jobs[job.job_id].result["n_profiles"] == 3


def test_rest_job_reports_a_failed_run(tmp_path):
    pytest.importorskip("fastapi")
    from bfs2.service import app as service_app

    model = service_app.ProfilingRequestModel(output_dir=str(tmp_path))
    job = service_app._create_job("profiling", tmp_path)
    with patch(
        "bfs2.api.run_profiling",
        lambda request, progress_callback=None, output_callback=None: ProfilingResult(
            success=False, error_message="no table"
        ),
    ):
        asyncio.run(service_app._run_profiling_job(job.job_id, model))
    assert service_app._jobs[job.job_id].status == service_app.JobStatus.FAILED
    assert service_app._jobs[job.job_id].error == "no table"
    bad = service_app.ProfilingRequestModel(output_dir=str(tmp_path), params={"prof_engine": "fast"})
    job = service_app._create_job("profiling", tmp_path)
    asyncio.run(service_app._run_profiling_job(job.job_id, bad))
    assert "prof_engine" in service_app._jobs[job.job_id].error


def test_rest_route_is_registered_and_confines_the_feature_table(tmp_path):
    pytest.importorskip("fastapi")
    from bfs2.service import app as service_app

    paths = {r.path for r in service_app.create_app().routes if hasattr(r, "path")}
    assert "/api/v1/profile" in paths
    assert service_app._PARAM_PATH_BUILDERS["prof_feature_table"]("t.parquet", tmp_path) == tmp_path / "t.parquet"
    absolute = tmp_path / "x.parquet"
    assert service_app._PARAM_PATH_BUILDERS["prof_feature_table"](str(absolute), Path("/other")) == absolute


# --- Streamlit page ----------------------------------------------------------------------------


def test_page_summarizes_the_feature_table(tmp_path):
    from bfs2.ui.streamlit_app.pages.profiling import feature_table_summary

    frame = pd.DataFrame({"scene_id": ["a"], "Metadata_Plate": ["p"], "cp_x": [1.0], "gpu_y": [2.0], "emb_m_0": [3.0]})
    frame.to_parquet(tmp_path / "f.parquet")
    frame.to_csv(tmp_path / "f.csv", index=False)
    expected = {"metadata": 1, "cp": 1, "gpu": 1, "emb": 1}
    assert feature_table_summary(tmp_path / "f.parquet") == {"rows": 1, **expected}
    assert feature_table_summary(tmp_path / "f.csv") == {"rows": -1, **expected}
    (tmp_path / "broken.parquet").write_bytes(b"not parquet")
    assert feature_table_summary(tmp_path / "broken.parquet") is None
    assert feature_table_summary(tmp_path / "f.h5") is None


def test_page_worker_reports_progress_and_raises_on_failure(tmp_path, captured):
    from bfs2.types.requests import ProfilingRequest
    from bfs2.ui.streamlit_app.pages.profiling import profiling_worker

    job = SimpleNamespace(updates=[], logs=[])
    job.update = lambda **kw: job.updates.append(kw)
    job.log = lambda level, message: job.logs.append(message)
    out = profiling_worker(job, ProfilingRequest(output_dir=tmp_path))
    assert out["ok"] and out["result"]["n_profiles"] == 3

    with patch(
        "bfs2.api.run_profiling",
        lambda request, progress_callback=None, output_callback=None: ProfilingResult(
            success=False, error_message="no table"
        ),
    ):
        with pytest.raises(RuntimeError, match="no table"):
            profiling_worker(job, ProfilingRequest(output_dir=tmp_path))


def test_widget_sync_hydrates_the_profiling_multiselects_as_lists(monkeypatch):
    """The CSV holds "mad" / "all"; a multiselect handed that string renders empty."""
    import streamlit as st

    from bfs2.ui.streamlit_app import state

    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state["_params_widget_reload_required"] = True
    params = {"prof_feature_families": "cp,gpu", "prof_corrections": "none", "prof_tasks": "PNSB"}
    state.sync_widget_state_from_params(params)
    assert st.session_state["prof_feature_families"] == ["cp", "gpu"]
    assert st.session_state["prof_corrections"] == []
    assert st.session_state["prof_tasks"] == ["PNSB"]
    assert st.session_state["prof_embedding_methods"] == ["umap", "tsne"]


def test_clearing_a_step_list_saves_none_so_the_reload_shows_it_empty(monkeypatch):
    import streamlit as st

    from bfs2.ui.streamlit_app.pages import profiling as page

    saved = {}
    monkeypatch.setattr(page, "set_param", lambda key, value, save: saved.update({key: value}))
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    callback = page._save_step_list("prof_corrections")
    callback()  # widget not rendered yet: nothing to save
    assert saved == {}
    st.session_state["prof_corrections"] = []
    callback()
    assert saved == {"prof_corrections": "none"}
    st.session_state["prof_corrections"] = ["sphering", "mad"]
    callback()
    assert saved == {"prof_corrections": "sphering,mad"}
    st.session_state["_widget_callbacks_paused"] = True
    st.session_state["prof_corrections"] = []
    callback()
    assert saved == {"prof_corrections": "sphering,mad"}


def test_clearing_the_feature_families_saves_all(monkeypatch):
    import streamlit as st

    from bfs2.ui.streamlit_app.pages import profiling as page

    saved = {}
    monkeypatch.setattr(page, "set_param", lambda key, value, save: saved.update({key: value}))
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state["prof_feature_families"] = []
    page._save_step_list("prof_feature_families", empty="all")()
    assert saved == {"prof_feature_families": "all"}


def test_page_summarizes_a_directory_shaped_feature_table(tmp_path):
    """``resolve_feature_table`` can return a folder of part files; the page must read it, not call it unreadable."""
    from bfs2.ui.streamlit_app.pages.profiling import feature_table_summary

    parts = tmp_path / "features.parquet"
    parts.mkdir()
    frame = pd.DataFrame({"scene_id": ["a"], "Metadata_Plate": ["p"], "cp_x": [1.0]})
    frame.to_parquet(parts / "part-0.parquet")
    frame.to_parquet(parts / "part-1.parquet")
    assert feature_table_summary(parts) == {"rows": 2, "metadata": 1, "cp": 1, "gpu": 0, "emb": 0}
    (tmp_path / "empty").mkdir()
    assert feature_table_summary(tmp_path / "empty") is None


def test_page_has_no_stop_control_because_the_worker_has_no_stop_point():
    import inspect

    from bfs2.ui.streamlit_app.pages import profiling

    source = inspect.getsource(profiling)
    assert "stoppable=False" in source
    assert "stop_profiling_btn" not in source and "stop_active_job" not in source


def test_rest_job_treats_a_json_null_as_a_blank_cell(tmp_path, captured):
    pytest.importorskip("fastapi")
    from bfs2.service import app as service_app

    model = service_app.ProfilingRequestModel(output_dir=str(tmp_path), params={"prof_feature_table": None})
    job = service_app._create_job("profiling", tmp_path)
    asyncio.run(service_app._run_profiling_job(job.job_id, model))
    assert captured["request"].feature_table is None
    assert service_app._jobs[job.job_id].status == service_app.JobStatus.COMPLETED
