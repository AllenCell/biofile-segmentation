"""Claude drives the pages: every pressable button, the run mode the user picks, and page jobs it can see."""

from __future__ import annotations

import ast
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from bfs2.config.params_io import ensure_default_params, load_params_csv, update_params_in_csv
from bfs2.ui import assistant
from bfs2.ui.assistant import tools as tools_mod
from bfs2.ui.assistant.router import RUN_MODE_PROMPTS, SYSTEM_PROMPT, build_prompt
from bfs2.ui.assistant.session import AssistantSession
from bfs2.ui.assistant.tools import (
    BUTTON_SHOWN_WHEN,
    BUTTON_TABS,
    BUTTONS,
    AssistantTools,
    json_safe,
    press_refusal,
)
from bfs2.ui.streamlit_app import background_jobs
from bfs2.ui.streamlit_app.pages.pipeline import PIPELINE_TABS

APP_DIR = Path(__file__).resolve().parents[2] / "bfs2" / "ui" / "streamlit_app"
#: Page key (BUTTONS) -> the module that draws it.
PAGE_MODULES = {
    "load_data": "load_data",
    "pipeline": "pipeline",
    "preprocessing": "preprocessing",
    "segmentation": "segment",
    "features": "features",
    "classification": "classification",
    "tracking": "track",
    "plugins": "plugins",
    "postprocessing": "postprocessing",
    "visualization": "visualize",
}


# ---------------------------------------------------------------- the binding, read from the source
def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _name(call: ast.Call) -> str:
    return call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    return next((k.value for k in call.keywords if k.arg == name), None)


def _is_press_of(node: ast.expr, key_expr: ast.expr) -> bool:
    """``pressed_by_assistant(<the same key expression>, ...)``."""
    return (
        isinstance(node, ast.Call)
        and _name(node) == "pressed_by_assistant"
        and bool(node.args)
        and ast.dump(node.args[0]) == ast.dump(key_expr)
    )


def bound_button_keys(tree: ast.Module) -> set[str]:
    """Keys of buttons whose click is OR-ed with ``pressed_by_assistant(<same key>)``.

    A real binding: a ``*.button`` / ``*.form_submit_button`` call with ``key=K`` as one operand of
    an ``or`` whose other operand is ``pressed_by_assistant(K)``. A key merely mentioned in a string,
    a comment or an unrelated call does not count. A key built from an f-string is returned as the
    ``re:`` pattern BUTTONS registers it under (``f"apply_input_p99_ch{ch}"`` -> ``re:^apply_input_p99_ch.*$``).
    """
    from bfs2.ui.streamlit_app.setting_tabs import _key_pattern

    found: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)):
            continue
        for value in node.values:
            if not (isinstance(value, ast.Call) and _name(value) in ("button", "form_submit_button")):
                continue
            key = _keyword(value, "key")
            if key is not None and any(_is_press_of(other, key) for other in node.values if other is not value):
                if (pattern := _key_pattern(key)) is not None:
                    found.add(pattern)
    return found


def run_bar_keys(tree: ast.Module) -> set[str]:
    """Run and Stop keys passed to ``run_bar`` (which binds both, see the next test)."""
    keys: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _name(node) == "run_bar":
            for expr in (node.args[0] if node.args else None, _keyword(node, "stop_key")):
                if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                    keys.add(expr.value)
    return keys


def run_bar_bound_parameters() -> set[str]:
    """The ``run_bar`` parameters whose button is OR-ed with ``pressed_by_assistant`` of the same key."""
    run_bar = next(
        n for n in ast.walk(_tree(APP_DIR / "ui_kit.py")) if isinstance(n, ast.FunctionDef) and n.name == "run_bar"
    )
    bound = set()
    for node in ast.walk(run_bar):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for value in node.values:
                key = _keyword(value, "key") if isinstance(value, ast.Call) and _name(value) == "button" else None
                if key is not None and any(_is_press_of(o, key) for o in node.values if o is not value):
                    bound.add(ast.unparse(key))
    return bound


@pytest.mark.unit
def test_run_bar_reads_the_assistants_press_for_run_and_stop_only():
    assert run_bar_bound_parameters() == {"run_key", "stop_key"}, (
        "Save writes settings: Claude saves through bfs_propose_params"
    )


@pytest.mark.unit
@pytest.mark.parametrize("button", sorted(BUTTONS))
def test_every_pressable_button_is_bound_to_the_assistants_press_on_its_page(button):
    page, key = BUTTONS[button]
    tree = _tree(APP_DIR / "pages" / f"{PAGE_MODULES[page]}.py")
    if key in run_bar_keys(tree):
        assert {"run_key", "stop_key"} <= run_bar_bound_parameters(), f"{button}: run_bar does not read the press"
    else:
        assert key in bound_button_keys(tree), f"{button}: no button with key {key!r} reads the press"


@pytest.mark.unit
def test_the_binding_check_rejects_a_mention_that_is_not_a_binding():
    """The checker itself: a key in a string or an unrelated `or` must not pass."""
    tree = ast.parse(
        'st.caption("run_seg")\n'
        'x = st.button("Go", key="a") or pressed_by_assistant("b")\n'
        'y = st.button("Go", key="c") or other("c")\n'
        'z = st.button("Go", key="d") or pressed_by_assistant("d")\n'
        'w = st.button("Go", key=f"e_{ch}") or pressed_by_assistant(f"e_{ch}")\n'
        'v = st.button("Go", key=f"g_{ch}") or pressed_by_assistant(f"g_{other}")\n'
    )
    assert bound_button_keys(tree) == {"d", "re:^e_.*$"}


@pytest.mark.unit
def test_the_button_literal_tabs_and_hints_cover_exactly_the_pressable_buttons():
    assert set(tools_mod.Button.__args__) == set(BUTTONS)
    assert set(BUTTON_SHOWN_WHEN) == set(BUTTONS)
    assert set(BUTTON_TABS) <= set(BUTTONS)
    assert set(PAGE_MODULES) >= {page for page, _ in BUTTONS.values()}


@pytest.mark.unit
@pytest.mark.parametrize("button", sorted(BUTTON_TABS))
def test_a_buttons_tab_is_a_tab_of_its_pages_keyed_tabs(button):
    page = BUTTONS[button][0]
    tabs_key, label = BUTTON_TABS[button]
    tree = _tree(APP_DIR / "pages" / f"{PAGE_MODULES[page]}.py")
    labels: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _name(node) == "tabs":
            key = _keyword(node, "key")
            if key is not None and ast.unparse(key) in (repr(tabs_key), "PIPELINE_TAB_KEY"):
                assert ast.unparse(_keyword(node, "on_change")) == "'rerun'", "a keyed tab only tracks with on_change"
                arg = node.args[0]
                labels = list(PIPELINE_TABS) if isinstance(arg, ast.Call) else [e.value for e in arg.elts]  # type: ignore[attr-defined]
    assert label in labels, f"{button}: no st.tabs(key={tabs_key!r}) with a {label!r} tab"


@pytest.mark.unit
def test_page_job_literal_matches_the_pages_job_registry():
    from bfs2.ui.streamlit_app.stage_jobs import JOB_PAGES

    pages_jobs = {stage for stage in JOB_PAGES if not stage.startswith("assistant_")}
    assert set(tools_mod.PageJob.__args__) == pages_jobs


# ---------------------------------------------------------------- refusals and job views
@pytest.fixture
def project(tmp_path):
    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    yield tmp_path, csv
    key = str(tmp_path.resolve())
    with background_jobs._registry_lock:
        for job_key in [k for k in background_jobs._registry if k.endswith(key)]:
            del background_jobs._registry[job_key]
        background_jobs._pipeline_runs.pop(key, None)


@pytest.fixture
def tools(project):
    root, csv = project
    session = AssistantSession(root, csv)
    return AssistantTools(session, request_id=lambda: None)


# ---------------------------------------------------------------- Run presses: preflight and overwrite
def _segmented(root: Path) -> None:
    masks = root / "segmented" / "Raw_cpsam" / "a_S0"
    masks.mkdir(parents=True)
    (masks / "a_C0_T0001_cp_masks.tif").write_bytes(b"x")


@pytest.mark.unit
def test_a_run_press_that_would_fail_at_start_is_refused_with_the_fixes_and_never_queued(tools, monkeypatch):
    calls = []

    def failing_gate(self, stages, output_dir=None):
        calls.append(list(stages))
        return {"ok": False, "ready": False, "errors": [{"message": "no nuclei channel"}], "error": "Not started"}

    monkeypatch.setattr(tools_mod.AssistantTools, "preflight_gate", failing_gate)
    out = tools.bfs_press_button("run_segmentation")
    assert out["status"] == "refused" and out["ready"] is False and out["errors"] == [{"message": "no nuclei channel"}]
    assert calls == [["segment"]]
    assert not tools.session.press_waiting(), "a refused press must not reach the tab"
    # Stop buttons and non-run buttons never go through the gate.
    assert tools._run_press_refusal("stop_segmentation", "segmentation", False) is None
    assert tools._run_press_refusal("load_preview", "load_data", False) is None


@pytest.mark.unit
def test_a_run_press_in_the_default_folder_is_refused_until_a_project_is_set(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "project" / "configs" / "processing_parameters.csv"
    ensure_default_params(csv)
    tools = AssistantTools(AssistantSession(tmp_path / "project", csv), request_id=lambda: None)
    out = tools.bfs_press_button("run_preprocessing")
    assert out["status"] == "refused" and "bfs_set_project" in out["detail"]
    assert not tools.session.press_waiting()


@pytest.mark.unit
def test_run_pipeline_is_checked_for_the_stages_the_pipeline_page_would_run(tools, project, monkeypatch):
    _root, csv = project
    seen = []
    monkeypatch.setattr(
        tools_mod.AssistantTools, "preflight_gate", lambda self, stages, output_dir=None: seen.append(stages)
    )
    update_params_in_csv(
        csv,
        {
            "pipeline_run_preprocess": "True",
            "pipeline_run_segment": "True",
            "pipeline_run_track": "True",
            "pipeline_continue_from": "segmentation",
        },
    )
    assert tools._run_press_refusal("run_pipeline", "pipeline", False) is None
    assert seen[-1][0] == "segment" and "preprocess" not in seen[-1] and "track" in seen[-1]


@pytest.mark.unit
def test_a_run_press_that_would_replace_outputs_asks_first(tools, project, monkeypatch):
    root, csv = project
    monkeypatch.setattr(tools_mod.AssistantTools, "preflight_gate", lambda self, stages, output_dir=None: None)
    monkeypatch.setattr(tools_mod, "PRESS_WAIT_SECONDS", 0.2)
    _segmented(root)
    update_params_in_csv(csv, {"seg_skip_if_exists": "False"})
    out = tools.bfs_press_button("run_segmentation")
    assert out["status"] == "refused" and out["would_overwrite"] == ["segment"] and out["started"] is False
    assert any("segment" in note for note in out["existing_outputs"])
    assert "confirm_overwrite=True" in out["detail"] and not tools.session.press_waiting()
    # The user agreed: the press goes to the tab (none is open here, so nobody takes it).
    assert tools.bfs_press_button("run_segmentation", confirm_overwrite=True)["status"] == "no_tab"
    # A skip-if-exists setting keeps the outputs, so nothing is replaced and nothing is asked.
    update_params_in_csv(csv, {"seg_skip_if_exists": "True"})
    assert tools._run_press_refusal("run_segmentation", "segmentation", False) is None
    # Force Rerun All overrides it for a Pipeline-page run.
    update_params_in_csv(
        csv, {"pipeline_run_segment": "True", "pipeline_force_rerun": "True", "pipeline_run_preprocess": "False"}
    )
    assert tools._run_press_refusal("run_pipeline", "pipeline", False)["would_overwrite"] == ["segment"]


@pytest.mark.unit
def test_publishing_runs_are_refused_while_they_would_copy_out_or_overwrite(tmp_path):
    params = {"post_overwrite": "False", "post_network_base": "", "pipeline_run_postprocess": "True"}
    assert press_refusal("convert_to_omezarr", params, tmp_path) is None
    assert press_refusal("run_all_postprocessing", params, tmp_path) is None
    overwrite = {**params, "post_overwrite": "True"}
    assert "replace published OME-Zarr" in press_refusal("convert_to_omezarr", overwrite, tmp_path)
    network = {**params, "post_network_base": "//share/plates"}
    assert press_refusal("convert_to_omezarr", network, tmp_path) is None, "conversion stays in the project"
    assert "//share/plates" in press_refusal("run_all_postprocessing", network, tmp_path)
    assert "//share/plates" in press_refusal("run_pipeline", network, tmp_path)
    assert press_refusal("run_pipeline", {**network, "pipeline_run_postprocess": "False"}, tmp_path) is None
    assert press_refusal("run_segmentation", overwrite, tmp_path) is None
    assert "//share/plates" in press_refusal("generate_manifest", network, tmp_path), "manifests are copied out too"
    assert press_refusal("generate_manifest", overwrite, tmp_path) is None, "a manifest replaces no store"


@pytest.mark.unit
def test_a_pipeline_run_that_fails_preflight_is_not_left_in_progress(project, monkeypatch):
    """Recorded before preflight, a run that never started kept refusing every later Run Pipeline press."""
    import streamlit as st

    from bfs2.ui.streamlit_app.pages import pipeline

    root, _csv = project
    st.session_state["project_root"] = str(root)

    def no_input(*_a, **_k):
        raise ValueError("no input files")

    monkeypatch.setattr(pipeline, "_compute_enabled_stages", lambda _params: ["classify"])
    monkeypatch.setattr(pipeline, "_build_file_infos", no_input)
    pipeline.run_full_pipeline({}, root, "beginning", False)
    run = background_jobs.pipeline_run(root)
    assert run is None or run["outcome"] is not None
    assert press_refusal("run_pipeline", {}, root) is None


@pytest.mark.unit
def test_a_running_pipeline_refuses_presses_on_other_pages(project):
    root, _csv = project
    background_jobs.record_pipeline_run(root, stages=["preprocess", "segment"])
    background_jobs.record_pipeline_run(root, current="segment")
    assert "stage segment" in press_refusal("run_tracking", {}, root)
    assert press_refusal("stop_pipeline", {}, root) is None
    background_jobs.record_pipeline_run(root, outcome="detached: UI rerun during segment")
    assert press_refusal("run_tracking", {}, root) is not None, "a detached run resumes from the Pipeline page"
    background_jobs.record_pipeline_run(root, outcome="completed")
    assert press_refusal("run_tracking", {}, root) is None


@pytest.mark.unit
def test_a_run_detached_during_its_last_stage_stops_refusing_once_that_stage_ends(project, monkeypatch):
    """The lattice demo: segmentation (the last stage) finished long after the browser closed, and the run
    refused Run Tracking until the Pipeline page was drawn in full."""
    from bfs2.ui.streamlit_app.pages import pipeline

    root, _csv = project
    monkeypatch.setattr(pipeline, "save_run_history", lambda *_a: None)
    release = threading.Event()
    job = background_jobs.start_job("segmentation", root, lambda j: release.wait(5) and {"total_objects": 7297})
    background_jobs.record_pipeline_run(root, stages=["preprocess", "segment"])
    background_jobs.record_pipeline_run(root, current="segment", outcome="detached: UI session ended during segment")
    pipeline._remember_pending_run(root, pipeline.PendingPipelineRun(["preprocess", "segment"], "segment", False))
    try:
        assert "stage segment" in press_refusal("run_tracking", {}, root), "refused while segmentation runs"
    finally:
        release.set()
        while job.is_active:
            time.sleep(0.01)
    assert press_refusal("run_tracking", {}, root) is None
    assert background_jobs.pipeline_run(root)["outcome"] == "ended: segment finished in the background"
    assert pipeline.pending_run(root) is None


@pytest.mark.unit
def test_a_detached_run_with_stages_left_says_the_pipeline_page_starts_them(project, monkeypatch):
    from bfs2.ui.streamlit_app.pages import pipeline

    root, _csv = project
    job = background_jobs.start_job("segmentation", root, lambda j: {"total_objects": 7297})
    while job.is_active:
        time.sleep(0.01)
    background_jobs.record_pipeline_run(root, stages=["segment", "track"])
    background_jobs.record_pipeline_run(root, current="segment", outcome="detached: UI session ended during segment")
    pipeline._remember_pending_run(root, pipeline.PendingPipelineRun(["segment", "track"], "segment", False))
    try:
        refusal = press_refusal("run_tracking", {}, root)
        assert "segment finished in the background" in refusal and "bfs_focus_page(pipeline)" in refusal
        assert "(track)" in refusal
        assert press_refusal("stop_pipeline", {}, root) is None, "stopping it stays possible"
    finally:
        pipeline._take_pending_run(root)


@pytest.mark.unit
def test_a_detached_run_whose_stage_failed_does_not_wait_for_the_pipeline_page(project, monkeypatch):
    """The page would record the failure and start nothing, so the refusal must not promise the rest."""
    from bfs2.ui.streamlit_app.pages import pipeline

    root, _csv = project
    monkeypatch.setattr(pipeline, "save_run_history", lambda *_a: None)

    def _boom(_job):
        raise RuntimeError("cuda gone")

    job = background_jobs.start_job("segmentation", root, _boom)
    while job.is_active:
        time.sleep(0.01)
    background_jobs.record_pipeline_run(root, stages=["segment", "track"])
    background_jobs.record_pipeline_run(root, current="segment", outcome="detached: UI session ended during segment")
    pipeline._remember_pending_run(root, pipeline.PendingPipelineRun(["segment", "track"], "segment", False))
    assert press_refusal("run_tracking", {}, root) is None
    assert background_jobs.pipeline_run(root)["outcome"] == "failed: segment (failed)"
    assert pipeline.pending_run(root) is None


@pytest.mark.unit
def test_a_running_pipeline_refuses_a_second_run_pipeline_press(project):
    """A second press would start another stage sequence beside the one in flight or resuming."""
    root, _csv = project
    background_jobs.record_pipeline_run(root, stages=["preprocess", "segment"])
    background_jobs.record_pipeline_run(root, current="segment")
    assert "already in progress" in press_refusal("run_pipeline", {}, root)
    background_jobs.record_pipeline_run(root, outcome="detached: UI rerun during segment")
    assert "already in progress" in press_refusal("run_pipeline", {}, root)
    assert press_refusal("stop_pipeline", {}, root) is None
    background_jobs.record_pipeline_run(root, outcome="stopped")
    assert press_refusal("run_pipeline", {}, root) is None


@pytest.mark.unit
def test_a_refused_press_queues_nothing(tools):
    update_params_in_csv(tools.session.params_csv, {"post_overwrite": "True"})
    result = tools.bfs_press_button("convert_to_omezarr")
    assert result["status"] == "refused" and not result["ok"]
    assert tools.session.take_press() is None


@pytest.mark.unit
def test_a_press_carries_its_tab_and_when_the_page_draws_it(tools):
    def tab():
        while (press := tools.session.take_press()) is None:
            time.sleep(0.02)
        seen.update(press)
        tools.session.finish_press(press["id"], "pressed")

    seen: dict = {}
    thread = threading.Thread(target=tab, daemon=True)
    thread.start()
    result = tools.bfs_press_button("train_classifier")
    thread.join(5)
    assert result["status"] == "pressed" and result["page"] == "classification"
    assert seen["tab"] == ("classification_tab", "Train Model")
    assert seen["hint"] == BUTTON_SHOWN_WHEN["train_classifier"]


@pytest.mark.unit
def test_json_safe_reduces_page_results_to_json_types():
    import enum

    class Confidence(enum.Enum):
        HIGH = "high"

    class Estimate:
        def __init__(self) -> None:
            self.value = 12.5
            self.confidence = Confidence.HIGH
            self._private = object()

    out = json_safe({"result": Estimate(), "paths": (Path("a/b"),), "n": 3, "deep": [[[[[1]]]]]})
    assert out["result"] == {"value": 12.5, "confidence": "high"}
    assert out["paths"] == [str(Path("a/b"))] and out["n"] == 3
    assert isinstance(out["deep"][0][0][0], str), "nesting is capped"


@pytest.mark.unit
def test_job_status_reports_jobs_the_pages_started_and_the_pipeline_run(tools):
    release = threading.Event()

    class Result:
        def __init__(self) -> None:
            self.quality_score = 0.8

    def work(job):
        job.update(total=3, completed=1, current="scene S1")
        job.log("info", "segmented S0: 152 objects")
        release.wait(10)
        return {"ok": True, "result": Result()}

    job = background_jobs.start_job("segmentation", tools.project_root, work)
    background_jobs.record_pipeline_run(tools.project_root, stages=["preprocess", "segment"])
    background_jobs.record_pipeline_run(tools.project_root, current="segment")
    deadline = time.monotonic() + 5
    while job.current != "scene S1" and time.monotonic() < deadline:
        time.sleep(0.02)
    every = tools.bfs_job_status()
    view = next(j for j in every["jobs"] if j["job"] == "segmentation")
    assert view["started_by"] == "page" and view["page"] == "segmentation" and view["label"] == "Segmentation"
    assert view["status"] == "running" and view["progress"] == "1/3" and view["current"] == "scene S1"
    assert view["log_tail"] == ["segmented S0: 152 objects"]
    assert every["pipeline_run"]["current_stage"] == "segment" and every["pipeline_run"]["status"] == "running"
    assert tools.bfs_status()["pipeline_run"]["stages"] == ["preprocess", "segment"]
    release.set()
    done = tools.bfs_job_status("segmentation", wait_seconds=10)
    assert done["status"] == "completed" and done["result"] == {"ok": True, "result": {"quality_score": 0.8}}
    assert tools.bfs_job_status("auto_tuning")["status"] == "never started"
    assert "Unknown job" in tools.bfs_job_status("nonsense")["error"]  # type: ignore[arg-type]


@pytest.mark.unit
def test_a_preprocessing_job_with_no_steps_enabled_says_it_was_skipped(tools, monkeypatch, tmp_path):
    """Seen live: a run with every preprocessing step off reported channels_processed [] and stages_run [],
    and Claude told the user preprocessing "processed no channels" and was likely the problem."""
    from bfs2 import api
    from bfs2.types.results import PreprocessResult
    from bfs2.ui.streamlit_app import params as params_mod
    from bfs2.ui.streamlit_app import widget_collectors
    from bfs2.ui.streamlit_app.pages import preprocessing

    raw = tmp_path / "nuclei.tif"
    raw.write_bytes(b"x")
    saved = {**load_params_csv(tools.session.params_csv), "raw": str(raw)}
    state = {"project_root": str(tools.project_root)}
    workers: list = []
    monkeypatch.setattr(preprocessing, "active_job", lambda *_a: None)
    monkeypatch.setattr(preprocessing, "get_state", lambda key, default=None: state.get(key, default))
    monkeypatch.setattr(widget_collectors, "collect_preprocess_widgets", lambda: {})
    monkeypatch.setattr(params_mod, "batch_update_params", lambda *_a, **_k: None)
    monkeypatch.setattr(params_mod, "reload_params_from_csv", lambda: dict(saved))
    monkeypatch.setattr(preprocessing, "start_or_attach", lambda _stage, _root, worker, **_k: workers.append(worker))
    monkeypatch.setattr(
        api,
        "run_preprocessing",
        lambda request, progress_callback=None: PreprocessResult(
            analysis_id="a", run_id="r", success=True, summary_metrics={"stages_run": []}
        ),
    )

    preprocessing.run_preprocessing_action(saved)
    job = background_jobs.start_job("preprocessing", tools.project_root, workers[0])
    view = tools.bfs_job_status("preprocessing", wait_seconds=10)
    assert job.status == "completed", job.error
    report = view["preprocessing"]
    assert report["steps_enabled"] == [] and report["stages_run"] == [] and report["skipped"] is True
    assert "skipped: no preprocessing steps are enabled" in report["note"]
    assert "channels_processed" not in view["result"]["result"], "an always-empty list read as 'no channels'"

    saved["zatt_enabled"] = "True"
    preprocessing.run_preprocessing_action(saved)
    background_jobs.start_job("preprocessing", tools.project_root, workers[1])
    report = tools.bfs_job_status("preprocessing", wait_seconds=10)["preprocessing"]
    assert report == {"steps_enabled": ["Z-attenuation"], "stages_run": []}

    # Staging the raw images failed: the note must not call that expected.
    saved["zatt_enabled"] = "False"
    monkeypatch.setattr(
        api,
        "run_preprocessing",
        lambda request, progress_callback=None: PreprocessResult(
            analysis_id="a", run_id="r", success=False, error_message="disk full", summary_metrics={"stages_run": []}
        ),
    )
    preprocessing.run_preprocessing_action(saved)
    background_jobs.start_job("preprocessing", tools.project_root, workers[2])
    report = tools.bfs_job_status("preprocessing", wait_seconds=10)["preprocessing"]
    assert report["skipped"] is True and "not a failure" not in report["note"]
    assert "did not finish" in report["note"]


# ---------------------------------------------------------------- the run mode
@pytest.mark.unit
def test_the_run_mode_defaults_to_driving_the_app_and_survives_a_restart(project):
    root, csv = project
    session = AssistantSession(root, csv)
    assert session.run_mode == "app"
    session.set_run_mode("background")
    assert AssistantSession(root, csv).run_mode == "background"
    with pytest.raises(ValueError, match="Unknown run mode"):
        session.set_run_mode("sometimes")
    request = session.submit_request("go", model=None, effort=None)
    assert request["run_mode"] == "background", "a message carries the mode it was sent with"
    session.set_run_mode("app")
    assert session.request_run_mode(request["id"]) == "background"
    assert session.request_run_mode(None) == "app"


@pytest.mark.unit
def test_background_run_tools_are_refused_while_claude_drives_the_app(tools):
    refused = tools.bfs_run_pipeline(["segment"])
    assert refused["status"] == "refused" and "bfs_press_button" in refused["error"]
    assert "Run in the background" in refused["error"], "names the switch the user can flip"
    tuned = tools.bfs_auto_tune_tracking()
    assert tuned["status"] == "refused" and "auto_tune_tracking" in tuned["error"]
    assert background_jobs.get_job("assistant_run", tools.project_root) is None


@pytest.mark.unit
def test_background_run_tools_run_in_background_mode(tools):
    tools.session.set_run_mode("background")
    # No input: the run gets past the mode check and stops at the start-of-stage checks instead.
    out = tools.bfs_run_pipeline(["segment"])
    assert out.get("status") != "refused" and "would fail at start" in out["error"]
    tuned = tools.bfs_auto_tune_tracking()
    assert tuned.get("status") != "refused" and "does not exist" in tuned["error"]


@pytest.mark.unit
def test_the_mode_a_message_was_sent_with_is_the_one_enforced(project):
    root, csv = project
    session = AssistantSession(root, csv)
    request = session.submit_request("trial please", model=None, effort=None, run_mode="background")
    tools = AssistantTools(session, request_id=lambda: request["id"])
    assert tools.run_mode() == "background"
    assert tools.bfs_run_pipeline(["segment"]).get("status") != "refused"


@pytest.mark.unit
def test_the_prompt_names_the_run_mode_and_how_to_run_in_it(project):
    root, csv = project
    session = AssistantSession(root, csv)
    app_request = session.submit_request("run it", model=None, effort=None)
    assert RUN_MODE_PROMPTS["app"] in build_prompt(app_request, session)
    background = session.submit_request("trial", model=None, effort=None, run_mode="background")
    assert RUN_MODE_PROMPTS["background"] in build_prompt(background, session)
    for phrase in ("bfs_press_button", "run_pipeline", "bfs_job_status", "assistant_trials/", "overwritten"):
        assert phrase in SYSTEM_PROMPT
    # Background runs write into the project; only a separate trial goes to assistant_trials/.
    assert "project folder" in RUN_MODE_PROMPTS["background"] and "separate_trial" in RUN_MODE_PROMPTS["background"]
    assert (
        "write into the PROJECT folder" in SYSTEM_PROMPT
        and "trials, which write to assistant_trials" not in SYSTEM_PROMPT
    )


# ---------------------------------------------------------------- Pipeline page helpers
@pytest.mark.unit
def test_pipeline_tab_for_names_the_tab_holding_the_changed_settings():
    from bfs2.ui.streamlit_app.pages.pipeline import pipeline_tab_for

    assert pipeline_tab_for({"pipeline_run_track", "pipeline_force_rerun"}) == "Pipeline Steps"
    assert pipeline_tab_for({"pipeline_force_rerun"}) == "Run Pipeline"
    assert pipeline_tab_for({"pipeline_selected_scenes"}) == "Data Selection"
    assert pipeline_tab_for({"seg_diameter"}) is None


@pytest.mark.unit
def test_selected_scenes_come_from_the_saved_setting():
    from bfs2.ui.streamlit_app.pages.pipeline import selected_scenes_for

    assert selected_scenes_for({"pipeline_selected_scenes": "1, 3"}, [0, 1, 2, 3]) == [1, 3]
    assert selected_scenes_for({"pipeline_selected_scenes": ""}, [0, 1]) == [0, 1]
    assert selected_scenes_for({"pipeline_selected_scenes": "9"}, [0, 1]) == [0, 1], "a stale pick selects all"


@pytest.mark.unit
def test_the_pipeline_run_record_tracks_stages_and_outcome(tmp_path):
    background_jobs.record_pipeline_run(tmp_path, current="segment")
    assert background_jobs.pipeline_run(tmp_path) is None, "nothing to advance before a run starts"
    background_jobs.record_pipeline_run(tmp_path, stages=["segment", "track"])
    background_jobs.record_pipeline_run(tmp_path, current="track")
    run = background_jobs.pipeline_run(tmp_path)
    assert run["current"] == "track" and run["outcome"] is None and run["finished_at"] is None
    background_jobs.record_pipeline_run(tmp_path, outcome="completed")
    assert background_jobs.pipeline_run(tmp_path)["finished_at"] is not None
    background_jobs._pipeline_runs.pop(str(tmp_path.resolve()), None)


@pytest.mark.unit
def test_stop_pipeline_drops_a_detached_run_and_stops_its_stage(project, monkeypatch):
    import streamlit as st

    from bfs2.ui.streamlit_app.pages import pipeline
    from bfs2.utils.stop_flag import is_stop_requested

    root, _csv = project
    release = threading.Event()

    def work(job):
        while not job.stop_requested and not release.is_set():
            time.sleep(0.02)
        return {"ok": False, "stopped": True}

    job = background_jobs.start_job("segmentation", root, work)
    background_jobs.record_pipeline_run(root, stages=["segment", "track"])
    background_jobs.record_pipeline_run(root, outcome="detached: UI rerun during segment")
    pipeline._remember_pending_run(root, pipeline.PendingPipelineRun(["segment", "track"], "segment", False))
    st.session_state["project_root"] = str(root)
    try:
        pipeline.stop_pipeline(root)
        assert job.stop_requested and pipeline.pending_run(root) is None
        assert background_jobs.pipeline_run(root)["outcome"] == "stopped"
        assert is_stop_requested(root), "the action stages stop at the flag between items"
    finally:
        release.set()


# ---------------------------------------------------------------- the pages, rendered
PAGE_APP = """
import importlib
import streamlit as st
from bfs2.ui.streamlit_app.assistant_panel import consume_assistant_updates, finish_assistant_press
from bfs2.ui.streamlit_app.params import get_params
from bfs2.ui.streamlit_app.script_control import SCRIPT_CONTROL_EXCEPTIONS, is_rerun
from bfs2.ui.streamlit_app.state import sync_widget_state_from_params

RENDER = {
    "pipeline": ("pipeline", "render_pipeline_page"),
    "preprocessing": ("preprocessing", "render_preprocessing_page"),
    "segmentation": ("segment", "render_segment_page"),
    "features": ("features", "render_features_page"),
    "classification": ("classification", "render_classification_page"),
    "tracking": ("track", "render_track_page"),
    "plugins": ("plugins", "render_plugins_page"),
    "postprocessing": ("postprocessing", "render_postprocessing_page"),
    "visualization": ("visualize", "render_visualize_page"),
}
consume_assistant_updates()
sync_widget_state_from_params(get_params())
try:
    module, render = RENDER[st.session_state.get("current_page", "pipeline")]
    getattr(importlib.import_module("bfs2.ui.streamlit_app.pages." + module), render)()
except SCRIPT_CONTROL_EXCEPTIONS as exc:
    if not is_rerun(exc):
        finish_assistant_press()
    raise
else:
    finish_assistant_press()
"""


class _Router:
    """What the pages need of the router: its session."""

    def __init__(self, session: AssistantSession) -> None:
        self.session = session


@pytest.fixture
def app(project, monkeypatch):
    root, csv = project
    monkeypatch.chdir(root)
    session = AssistantSession(root, csv)
    key = str(root.resolve())
    assistant._routers[key] = _Router(session)  # type: ignore[assignment]
    at = AppTest.from_string(PAGE_APP, default_timeout=120)
    at.session_state["project_root"] = str(root)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(root)
    at.session_state["params"] = load_params_csv(csv)
    yield at, session, root, csv
    assistant._routers.pop(key, None)


def _press(session: AssistantSession, button: str) -> str:
    """Queue Claude's press as bfs_press_button does (the tab's half is consume_assistant_updates)."""
    page, key = BUTTONS[button]
    return session.request_press(page, key, tab=BUTTON_TABS.get(button), hint=BUTTON_SHOWN_WHEN[button])


#: button -> (page module, action the button calls, params that make the page draw it)
RUNS = {
    "run_pipeline": ("pipeline", "run_full_pipeline", {}),
    "run_preprocessing": (
        "preprocessing",
        "run_preprocessing_action",
        {"raw": "D:/data/a.nd2", "zatt_enabled": "True"},
    ),
    "run_segmentation": ("segment", "run_segmentation_action", {}),
    "train_classifier": ("classification", "run_training", {}),
    "run_tracking": ("track", "run_tracking_action", {}),
    "generate_manifest": ("postprocessing", "_run_manifest_generation", {}),
}


@pytest.mark.integration
@pytest.mark.parametrize("button", sorted(RUNS))
def test_claudes_press_runs_the_stage_on_its_page(app, monkeypatch, button):
    import importlib

    at, session, _root, csv = app
    module_name, action, params = RUNS[button]
    if params:
        update_params_in_csv(csv, params)
        at.session_state["params"] = load_params_csv(csv)
    calls: list[tuple] = []
    module = importlib.import_module(f"bfs2.ui.streamlit_app.pages.{module_name}")
    monkeypatch.setattr(module, action, lambda *a, **k: calls.append(a))
    at.session_state["current_page"] = "home"
    press_id = _press(session, button)
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["current_page"] == BUTTONS[button][0], "the tab opens the button's page"
    assert session.press_result(press_id) == {"status": "pressed", "detail": ""}
    assert len(calls) == 1, f"{action} ran {len(calls)} times"
    if button in BUTTON_TABS:
        tabs_key, label = BUTTON_TABS[button]
        assert at.session_state[tabs_key] == label, "the button's tab is open, so its progress is in view"
    at.run()
    assert len(calls) == 1, "one click, not one per rerun"


@pytest.mark.integration
def test_a_button_the_page_does_not_draw_is_reported_with_when_it_is_drawn(app):
    at, session, _root, _csv = app
    press_id = _press(session, "run_preprocessing")  # no input and no preprocessed outputs yet
    at.run()
    assert not at.exception
    result = session.press_result(press_id)
    assert result["status"] == "not_shown" and BUTTON_SHOWN_WHEN["run_preprocessing"] in result["detail"]


@pytest.mark.integration
def test_a_disabled_button_is_reported_failed_and_not_clicked(app, monkeypatch):
    from bfs2.ui.streamlit_app.pages import features

    at, session, _root, _csv = app
    calls: list = []
    monkeypatch.setattr(features, "run_features_action", lambda *a, **k: calls.append(a))
    press_id = _press(session, "run_features")  # no masks: the page disables Run
    at.run()
    assert not at.exception
    result = session.press_result(press_id)
    assert result["status"] == "failed" and "disabled" in result["detail"] and not calls


@pytest.mark.integration
def test_pipeline_steps_claude_saves_show_on_the_steps_tab(app):
    at, session, _root, csv = app
    at.session_state["current_page"] = "pipeline"
    at.run()
    assert at.checkbox(key="step_pipeline_run_track").value is True
    session.propose(
        [
            {"name": n, "stage": "pipeline", "value": v, "reason": "r", "evidence": "e"}
            for n, v in (
                ("pipeline_run_track", "False"),
                ("pipeline_run_classify", "True"),
                ("pipeline_use_gpu", "False"),
            )
        ],
        request_id=None,
    )
    assert load_params_csv(csv)["pipeline_run_track"] == "False"
    at.run()
    assert not at.exception
    assert at.checkbox(key="step_pipeline_run_track").value is False
    assert at.checkbox(key="step_pipeline_run_classify").value is True
    assert at.checkbox(key="pipeline_use_gpu").value is False, "every run option is a control on the page"
    assert at.session_state["pipeline_tab"] == "Pipeline Steps", "the steps are on their own tab: open it"


@pytest.mark.integration
def test_proposing_a_label_free_setting_opens_preprocessing_on_the_label_free_tab(app, monkeypatch):
    """The reported case: the setting changed while Preprocessing showed another tab, out of sight."""
    from bfs2.ui.assistant.tools import ParamChange

    monkeypatch.setattr(tools_mod, "TAB_WAIT_SECONDS", 0.2)  # this AppTest tab polls only when run below
    monkeypatch.setattr(tools_mod, "TAB_DRAW_WAIT_SECONDS", 0.2)
    at, session, _root, _csv = app
    at.session_state["current_page"] = "preprocessing"
    at.session_state["preprocessing_tab"] = "Black Reference"
    at.run()
    assert not at.exception, at.exception
    tools = AssistantTools(session, request_id=lambda: None)
    out = tools.bfs_propose_params(
        [ParamChange(name="label_free_enabled", value=True, reason="Brightfield only.", evidence="user")]
    )
    assert out["ok"] and out["status"] == "applied", out
    at.run()
    assert not at.exception, at.exception
    assert at.session_state["current_page"] == "preprocessing"
    assert at.session_state["preprocessing_tab"] == "Label-Free Prediction", "the tab drawing the setting opens"
    assert at.checkbox(key="label_free_enabled").value is True
    # From another page, the same change opens Preprocessing on that tab too.
    at.session_state["current_page"] = "segmentation"
    at.session_state["preprocessing_tab"] = "Denoise"
    at.run()
    tools.bfs_propose_params([ParamChange(name="label_free_enabled", value=False, reason="r", evidence="user")])
    at.run()
    assert at.session_state["current_page"] == "preprocessing"
    assert at.session_state["preprocessing_tab"] == "Label-Free Prediction"


@pytest.mark.integration
def test_the_label_free_tab_says_pytorch_is_missing_instead_of_failing_the_page(app, monkeypatch):
    """An install without torch (CI, no gpu extra) still draws Preprocessing; the tab names what is missing."""
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` now raises ImportError
    monkeypatch.delitem(sys.modules, "bfs2.preprocessing.label_free_prediction", raising=False)
    at, _session, _root, csv = app
    update_params_in_csv(csv, {"label_free_enabled": "True"})
    at.session_state["params"] = load_params_csv(csv)
    at.session_state["current_page"] = "preprocessing"
    at.session_state["preprocessing_tab"] = "Label-Free Prediction"
    at.run()
    assert not at.exception, at.exception
    assert at.checkbox(key="label_free_enabled").value is True
    assert any("Label-free prediction is not available in this install" in w.value for w in at.warning)


@pytest.mark.integration
def test_a_press_taken_with_new_settings_keeps_its_buttons_tab_open(app, monkeypatch):
    """Claude saves the steps and presses Run before the tab polls: the run's tab, not the steps', opens."""
    from bfs2.ui.streamlit_app.pages import pipeline

    at, session, _root, _csv = app
    monkeypatch.setattr(pipeline, "run_full_pipeline", lambda *a, **k: None)
    at.session_state["current_page"] = "pipeline"
    at.run()
    session.propose(
        [{"name": "pipeline_run_track", "stage": "pipeline", "value": "False", "reason": "r", "evidence": "e"}],
        request_id=None,
    )
    press_id = _press(session, "run_pipeline")
    at.run()
    assert not at.exception, at.exception
    assert session.press_result(press_id) == {"status": "pressed", "detail": ""}
    assert at.session_state["pipeline_tab"] == "Run Pipeline", "the run's progress is drawn on Run Pipeline"


@pytest.mark.integration
def test_the_scene_selection_claude_saves_shows_in_the_scene_picker(app):
    at, session, _root, csv = app
    update_params_in_csv(csv, {"input_mode": "CSV File of Paths"})
    at.session_state["params"] = load_params_csv(csv)
    at.session_state["dataset_paths"] = pd.DataFrame({"path": ["a.nd2", "a.nd2", "b.nd2"], "scene": [0, 1, 2]})
    at.session_state["current_page"] = "pipeline"
    at.run()
    assert at.multiselect(key="pipeline_scenes").value == [0, 1, 2]
    session.propose(
        [{"name": "pipeline_selected_scenes", "stage": "pipeline", "value": "1", "reason": "r", "evidence": "e"}],
        request_id=None,
    )
    at.run()
    assert not at.exception
    assert at.multiselect(key="pipeline_scenes").value == [1]
    assert at.session_state["pipeline_tab"] == "Data Selection"


JOB_APP = """
import time
import streamlit as st
from bfs2.ui.streamlit_app.assistant_panel import consume_assistant_updates, finish_assistant_press, pressed_by_assistant
from bfs2.ui.streamlit_app.background_jobs import get_job, start_job
from bfs2.ui.streamlit_app.stage_jobs import attach_to_job

def work(job):
    deadline = time.monotonic() + 15
    while not job.stop_requested and time.monotonic() < deadline:
        time.sleep(0.05)
    return {"stopped": job.stop_requested}

consume_assistant_updates()
root = st.session_state["project_root"]
job = get_job("segmentation", root) or start_job("segmentation", root, work)
if st.button("Stop", key="stop_seg") or pressed_by_assistant("stop_seg"):
    job.request_stop()
if job.is_active:
    attach_to_job(job, st.progress(0.0), label="segmentation")
finish_assistant_press()
"""


@pytest.mark.integration
def test_a_tab_blocked_on_a_running_job_takes_claudes_stop(project):
    """The run that started a job blocks on it; without a rerun Claude's Stop was never taken."""
    root, csv = project
    session = AssistantSession(root, csv)
    key = str(root.resolve())
    assistant._routers[key] = _Router(session)  # type: ignore[assignment]
    at = AppTest.from_string(JOB_APP, default_timeout=60)
    at.session_state["project_root"] = str(root)
    at.session_state["current_page"] = "segmentation"
    press: dict = {}
    timer = threading.Timer(1.0, lambda: press.update(id=session.request_press("segmentation", "stop_seg")))
    timer.start()
    try:
        at.run()
        assert not at.exception, at.exception
        job = background_jobs.get_job("segmentation", root)
        assert session.press_result(press["id"]) == {"status": "pressed", "detail": ""}
        assert job.status == "stopped" and job.elapsed() < 10
    finally:
        timer.cancel()
        assistant._routers.pop(key, None)


@pytest.mark.unit
def test_existing_router_never_creates_one(project):
    root, csv = project
    assert assistant.existing_router(root) is None
    router = assistant.get_router(root, csv)
    try:
        assert assistant.existing_router(root) is router
    finally:
        assistant._routers.pop(str(root.resolve()), None)


@pytest.mark.unit
def test_stop_pipeline_without_a_pipeline_run_leaves_a_page_started_stage_alone(project):
    import streamlit as st

    from bfs2.ui.streamlit_app.pages import pipeline
    from bfs2.utils.stop_flag import is_stop_requested

    root, _csv = project
    release = threading.Event()

    def work(job):
        release.wait(10)
        return {"ok": True}

    job = background_jobs.start_job("segmentation", root, work)
    st.session_state["project_root"] = str(root)
    try:
        pipeline.stop_pipeline(root)
        assert not job.stop_requested and not is_stop_requested(root)
    finally:
        release.set()
