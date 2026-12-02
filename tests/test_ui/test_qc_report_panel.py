"""The Visualize page's QC report panel: projects, the qc_* bindings, the background job and its summary.

The panel builds ``bfs qc_report`` from the same ``qc_*`` rows the CLI reads, so its request is
asserted to come from the shared adapter and every row to be bound by a real ``sm.*`` widget. The
run goes through ``start_or_attach`` like every other stage: the worker is pure (no ``st.*``) and
the AppTest runs drive it with a patched ``run_qc_report``, then reload the page to check that
the finished job and its summary are still shown.
"""

from __future__ import annotations

import ast
import re
import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from bfs2.config._default_params import DEFAULT_PARAMS  # noqa: E402
from bfs2.config.params_io import ensure_default_params, load_params_csv  # noqa: E402
from bfs2.types.requests import QCReportRequest  # noqa: E402
from bfs2.types.results import QCReportResult  # noqa: E402
from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app import stage_jobs  # noqa: E402
from bfs2.ui.streamlit_app.pages import qc_report_panel as panel  # noqa: E402

pytestmark = pytest.mark.unit

APP_DIR = Path(__file__).resolve().parents[2] / "bfs2" / "ui" / "streamlit_app"
PANEL = APP_DIR / "pages" / "qc_report_panel.py"
QC_KEYS = {str(row["Parameter"]) for row in DEFAULT_PARAMS if str(row["Parameter"]).startswith("qc_")}
REGISTRY = {str(row["Parameter"]): str(row["Value"]) for row in DEFAULT_PARAMS}


# --------------------------------------------------------------------------- fixtures
def _project(root: Path, table: str = "features.csv") -> Path:
    (root / "features").mkdir(parents=True)
    (root / "features" / table).write_text("object_id,scene_id\n1,S0\n", encoding="utf-8")
    return root


@pytest.fixture(autouse=True)
def _fresh_caches():
    panel._cached_project_problem.clear()
    panel._cached_sibling_projects.clear()


@pytest.fixture
def plate(tmp_path):
    """A project with a params CSV and a features table, a sibling project and a non-project folder."""
    root = _project(tmp_path / "plate_a")
    csv = root / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    _project(tmp_path / "plate_b", "BROffsetCorrected_Crop_features.csv")
    (tmp_path / "notes").mkdir()
    yield root, csv
    keys = {str(p.resolve()) for p in (root, tmp_path / "plate_b")}
    with bj._registry_lock:
        for key in [k for k in bj._registry if k.split(":", 1)[1] in keys]:
            del bj._registry[key]


# --------------------------------------------------------------------------- projects
def test_has_features_table_accepts_the_tables_the_viewer_reads(tmp_path):
    assert panel.has_features_table(_project(tmp_path / "a"))
    assert panel.has_features_table(_project(tmp_path / "b", "BROffsetCorrected_Crop_features_20260420_115729.csv"))
    assert panel.has_features_table(_project(tmp_path / "c", "features.parquet"))
    assert not panel.has_features_table(_project(tmp_path / "d", "cp_features_S0.csv"))
    assert not panel.has_features_table(tmp_path / "missing")


def test_sibling_projects_lists_folders_with_a_features_table_beside_the_project(tmp_path):
    current = _project(tmp_path / "P1")
    _project(tmp_path / "p2")
    _project(tmp_path / "P3", "Raw_features.csv")
    _project(tmp_path / ".hidden")
    (tmp_path / "notes").mkdir()
    (tmp_path / "file.csv").write_text("x", encoding="utf-8")
    assert panel.sibling_projects(current) == [tmp_path / "p2", tmp_path / "P3"]
    # Only the first folders by name are inspected (P1, notes), so a share's root stays fast.
    assert panel.sibling_projects(current, limit=2) == []


def test_sibling_projects_of_an_unreadable_parent_is_empty(tmp_path):
    assert panel.sibling_projects(tmp_path / "gone" / "project") == []


def test_parse_project_paths_takes_lines_semicolons_and_quotes():
    text = "\"C:/data/P1\"\n\n  D:/P2 ; 'E:/P 3'\n;"
    assert panel.parse_project_paths(text) == [Path("C:/data/P1"), Path("D:/P2"), Path("E:/P 3")]
    assert panel.parse_project_paths("") == []


def test_project_problem_names_each_reason(tmp_path):
    good = _project(tmp_path / "good", "BROffsetCorrected_Crop_features.csv")
    assert panel.project_problem(good, "") is None
    assert panel.project_problem(good, "BROffsetCorrected_Crop") is None
    assert "not an absolute folder" in panel.project_problem(Path("relative/P1"), "")
    assert "is not a folder" in panel.project_problem(tmp_path / "missing", "")
    (tmp_path / "empty").mkdir()
    assert "no features table" in panel.project_problem(tmp_path / "empty", "")
    problem = panel.project_problem(good, "Raw")
    assert "no `Raw` features table" in problem and "BROffsetCorrected_Crop" in problem


def test_resolve_qc_projects_puts_the_current_project_first_once(tmp_path):
    a, b = _project(tmp_path / "a"), _project(tmp_path / "b")
    roots, problems = panel.resolve_qc_projects(a, [b, a], [b, tmp_path / "missing"], "")
    assert roots == [a, b, tmp_path / "missing"]
    assert problems == [f"`{tmp_path / 'missing'}` is not a folder."]


# --------------------------------------------------------------------------- batches and the request
def test_batch_labels_from_rows_keeps_the_typed_labels_by_project():
    roots = [Path("C:/p/a"), Path("C:/p/b"), Path("C:/p/c")]
    assert panel.batch_labels_from_rows(roots, [" Nikon1 ", None, "nan"]) == {str(roots[0]): "Nikon1"}
    assert panel.batch_labels_from_rows(roots, ["x", "y", ""]) == {str(roots[0]): "x", str(roots[1]): "y"}


def test_batch_label_problem_requires_every_project_and_two_batches():
    roots = [Path("C:/p/a"), Path("C:/p/b")]
    assert panel.batch_label_problem(roots, {}) is None
    assert "every project" in panel.batch_label_problem(roots, {str(roots[0]): "x"})
    assert "single batch" in panel.batch_label_problem(roots, {str(roots[0]): "x", str(roots[1]): "x"})
    assert panel.batch_label_problem(roots, {str(roots[0]): "x", str(roots[1]): "y"}) is None


def test_the_written_batch_map_is_the_one_the_report_reads(tmp_path):
    from bfs2.api import _read_batch_map

    roots = {"a": tmp_path / "a", "b": tmp_path / "b"}
    path = panel.write_batch_map(tmp_path / "out" / "map.csv", {str(roots["a"]): "Nikon1", str(roots["b"]): "Nikon2"})
    assert path.read_bytes().startswith(b"project,batch\n")
    assert _read_batch_map(path, roots) == {"a": "Nikon1", "b": "Nikon2"}


def test_the_request_from_registry_rows_equals_the_dataclass_defaults(tmp_path):
    root = _project(tmp_path / "a")
    request = panel.build_qc_report_request(REGISTRY, [root], None, None)
    default = QCReportRequest(project_roots=[root])
    skip = {"analysis_id", "run_id"}
    assert {k: v for k, v in vars(request).items() if k not in skip} == {
        k: v for k, v in vars(default).items() if k not in skip
    }
    assert request.output_dir == root / "qc_reports"


def test_typed_batch_labels_replace_the_batch_rows_for_the_run_only(tmp_path):
    roots = [_project(tmp_path / "a"), _project(tmp_path / "b")]
    params = {**REGISTRY, "qc_batch_columns": "dataset_id", "qc_batch_map": "maps/x.csv"}
    request = panel.build_qc_report_request(params, roots, tmp_path / "out", tmp_path / "out" / "m.csv")
    assert request.batch_columns == ("auto",) and request.batch_map == tmp_path / "out" / "m.csv"
    assert request.output_dir == tmp_path / "out"
    assert params["qc_batch_columns"] == "dataset_id", "the saved rows are not changed"
    with pytest.raises(ValueError, match="both define the batch"):
        panel.build_qc_report_request(params, roots, None, None)


def test_the_request_refuses_a_report_folder_inside_features(tmp_path):
    root = _project(tmp_path / "a")
    with pytest.raises(ValueError, match="inside"):
        panel.build_qc_report_request(REGISTRY, [root], root / "features" / "qc", None)


# --------------------------------------------------------------------------- the job
def _job(tmp_path: Path) -> bj.JobState:
    return bj.JobState(key="k", stage="qc_report", project_root=tmp_path)


def test_job_progress_moves_the_bar_on_the_reports_own_steps_only(tmp_path):
    job = _job(tmp_path)
    progress = panel.job_progress(job)
    progress("qc_report", 3, 4, "Measuring batch effects")
    assert (job.completed, job.total, job.current) == (3, 4, "Measuring batch effects")
    progress("batch_qc", 2, 9, "Scoring features")
    assert (job.completed, job.total, job.current) == (3, 4, "Scoring features (2/9)")


def _result(out: Path, **fields) -> QCReportResult:
    out.mkdir(parents=True, exist_ok=True)
    html = out / "report.html"
    html.write_text("<html>report</html>", encoding="utf-8")
    values = {
        "success": True,
        "output_dir": out,
        "html_path": html,
        "json_path": out / "report.json",
        "n_batches": 2,
        "n_objects": 12345,
        "n_features_scored": 56,
        "overall_grade": "moderate",
        "overall_group": "intensity:C0",
        "severity_counts": {"none": 2, "moderate": 1},
        "batch_classifier_balanced_accuracy": 0.81,
        "chance_accuracy": 0.5,
        "recommendations": [
            {"title": "Nothing to do for morphology", "plain_text": "fine", "action_kind": "none"},
            {
                "title": "Normalise intensity per batch",
                "plain_text": "robust z",
                "action_kind": "correct",
                "cli": "bfs batch_correct X",
            },
            {"title": "Re-image a bridge well", "plain_text": "design", "action_kind": "design"},
        ],
        "warnings": ["one"],
        "skipped_sections": {"pdf": "no renderer"},
    }
    values.update(fields)
    return QCReportResult(**values)


def test_the_worker_writes_the_batch_map_runs_the_report_and_returns_its_dict(tmp_path, monkeypatch):
    import bfs2.api

    roots = [_project(tmp_path / "a"), _project(tmp_path / "b")]
    labels = {str(roots[0]): "x", str(roots[1]): "y"}
    request = panel.build_qc_report_request(REGISTRY, roots, tmp_path / "out", tmp_path / "out" / "map.csv")
    seen = {}

    def fake(req, progress_callback=None, output_callback=None):
        seen["map"] = req.batch_map.read_text(encoding="utf-8")
        progress_callback("qc_report", 4, 4, "Writing the report")
        output_callback("Overall: moderate")
        return _result(tmp_path / "out" / "r1")

    monkeypatch.setattr(bfs2.api, "run_qc_report", fake)
    job = _job(tmp_path)
    out = panel.qc_report_worker(job, request, labels)
    assert out["ok"] and out["result"]["overall_grade"] == "moderate"
    assert out["result"]["html_path"] == str(tmp_path / "out" / "r1" / "report.html")
    assert seen["map"].splitlines()[1:] == [f"{roots[0]},x", f"{roots[1]},y"]
    assert [m.text for m in job.messages()][-1] == "Overall: moderate"
    assert job.progress() == 1.0


def test_a_failed_report_fails_the_job_with_its_message(tmp_path, monkeypatch):
    import bfs2.api

    monkeypatch.setattr(
        bfs2.api,
        "run_qc_report",
        lambda req, **_k: QCReportResult(success=False, error_message="Project 'a' has no features table."),
    )
    request = panel.build_qc_report_request(REGISTRY, [_project(tmp_path / "a")], None, None)
    with pytest.raises(RuntimeError, match="has no features table"):
        panel.qc_report_worker(_job(tmp_path), request)


def test_the_completion_hook_stores_the_result_and_ignores_a_failure(tmp_path, monkeypatch):
    stored = {}
    monkeypatch.setattr(panel, "set_state", lambda key, value: stored.update({key: value}))
    job = _job(tmp_path)
    job._finish("failed", error="x")
    panel._qc_report_on_complete(job)
    assert stored == {}
    job = _job(tmp_path)
    job._finish("completed", result={"ok": True, "result": {"html_path": "r.html"}})
    panel._qc_report_on_complete(job)
    assert stored == {"qc_report_result": {"html_path": "r.html"}}


# --------------------------------------------------------------------------- the summary
def test_the_headline_carries_the_grade_and_what_was_covered(tmp_path):
    result = _result(tmp_path / "r").to_dict()
    kind, text = panel.qc_headline(result)
    assert kind == "warning"
    assert text == (
        "Overall batch effect: **moderate** (worst feature group: intensity:C0). "
        "2 batches, 12,345 objects, 56 features scored."
    )
    assert panel.qc_headline({"overall_grade": "severe"})[0] == "error"
    assert panel.qc_headline({})[0] == "info"


def test_the_detail_lines_order_grades_from_worst(tmp_path):
    result = _result(tmp_path / "r").to_dict()
    assert panel.qc_detail_lines(result) == [
        "Feature groups by grade: 1 moderate, 2 none",
        "A classifier tells the batches apart with balanced accuracy 0.81 (chance 0.50).",
        "1 warning(s) and 1 skipped section(s) are listed in the report.",
    ]
    assert panel.qc_detail_lines({}) == []


def test_top_recommendations_skip_no_action_unless_nothing_else(tmp_path):
    result = _result(tmp_path / "r").to_dict()
    assert [r["title"] for r in panel.top_recommendations(result)] == [
        "Normalise intensity per batch",
        "Re-image a bridge well",
    ]
    assert [r["title"] for r in panel.top_recommendations(result, n=1)] == ["Normalise intensity per batch"]
    only_none = {"recommendations": [{"title": "No correction warranted", "action_kind": "none"}]}
    assert [r["title"] for r in panel.top_recommendations(only_none)] == ["No correction warranted"]


@pytest.mark.parametrize(("shell", "language"), [("powershell", "powershell"), ("posix", "bash")])
def test_a_recommended_command_is_labelled_by_the_shell_it_was_quoted_for(monkeypatch, shell, language):
    from bfs2.analytics.batch_qc import recommend

    class _St:
        def __init__(self):
            self.codes = []

        def code(self, body, language=None):
            self.codes.append((body, language))

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    fake = _St()
    monkeypatch.setattr(panel, "st", fake)
    monkeypatch.setattr(recommend, "COMMAND_SHELL", shell)
    rec = {"title": "Correct", "plain_text": "Run it.", "action_kind": "correct", "cli": "bfs batch_correct x"}
    panel.render_qc_result({"overall_grade": "moderate", "recommendations": [rec]})
    assert fake.codes == [("bfs batch_correct x", language)]


@pytest.mark.parametrize(
    ("shell", "cli", "caption"),
    [
        ("powershell", "bfs batch_correct 'a$b'", "PowerShell:"),
        ("powershell", "bfs batch_correct x", "PowerShell or cmd:"),
        ("posix", "bfs batch_correct 'a$b'", None),
    ],
)
def test_a_recommended_command_says_which_shell_it_is_for(monkeypatch, shell, cli, caption):
    """The syntax highlighting is not a label anyone reads: a PowerShell command says so above it."""
    from bfs2.analytics.batch_qc import recommend

    shown = []

    class _St:
        def caption(self, text):
            shown.append(("caption", text))

        def code(self, body, language=None):
            shown.append(("code", body))

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    monkeypatch.setattr(panel, "st", _St())
    monkeypatch.setattr(recommend, "COMMAND_SHELL", shell)
    rec = {"title": "Correct", "plain_text": "Run it.", "action_kind": "correct", "cli": cli}
    panel.render_qc_result({"overall_grade": "moderate", "recommendations": [rec]})
    at = shown.index(("code", cli))
    if caption is None:
        assert not any("PowerShell" in str(text) for _, text in shown)
    else:
        assert shown[at - 1] == ("caption", caption)


def test_open_local_path_hands_a_file_uri_to_the_browser(tmp_path, monkeypatch):
    import webbrowser

    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda uri: opened.append(uri) or True)
    assert panel.open_local_path(tmp_path / "report.html")
    assert opened == [(tmp_path / "report.html").resolve().as_uri()]

    def boom(uri):
        raise webbrowser.Error("no browser")

    monkeypatch.setattr(webbrowser, "open", boom)
    assert not panel.open_local_path(tmp_path)


def test_report_download_is_deferred_and_size_guarded(tmp_path):
    html = tmp_path / "report.html"
    html.write_bytes(b"x" * 10)
    reader = panel.report_download(html)
    assert reader is not None and reader() == b"x" * 10
    assert panel.report_download(html, max_bytes=9) is None
    assert panel.report_download(tmp_path / "missing.html") is None


# --------------------------------------------------------------------------- wiring (read from the source)
def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _sm_keys(tree: ast.AST) -> set[str]:
    """Keys passed as ``args[1]`` of a real ``sm.<widget>`` call."""
    return {
        node.args[1].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "sm"
        and node.func.attr != "get"
        and len(node.args) > 1
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    }


def test_every_qc_row_is_bound_by_an_sm_widget_and_every_sm_key_is_registered():
    """A GUI save keeps only registered rows, so an unregistered sm key would be dropped on save."""
    bound = _sm_keys(_tree(PANEL))
    assert bound == QC_KEYS, (sorted(QC_KEYS - bound), sorted(bound - QC_KEYS))
    assert len(QC_KEYS) == 21


def test_the_session_only_keys_are_not_rows_and_survive_the_widget_sync():
    from bfs2.ui.streamlit_app.state import sync_widget_state_from_params

    source = PANEL.read_text(encoding="utf-8")
    session_keys = {panel.SIBLINGS_KEY, panel.EXTRA_ROOTS_KEY, panel.OUTPUT_DIR_KEY}
    assert all(k.startswith("qcr_") for k in session_keys | {panel.RUN_KEY})
    assert not any(str(row["Parameter"]).startswith("qcr_") for row in DEFAULT_PARAMS)
    patterns = re.findall(r'r"(\^[^"]+\$)"', _function_source(sync_widget_state_from_params))
    assert patterns, "the sync's derived-key patterns moved"
    assert not [k for k in session_keys if any(re.match(p, k) for p in patterns)]
    assert "qcr_batch_labels_" in source


def _function_source(fn) -> str:
    import inspect

    return inspect.getsource(fn)


def test_the_request_is_built_by_the_shared_adapter_and_never_by_hand():
    tree = _tree(PANEL)
    calls = {
        c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "")
        for c in ast.walk(tree)
        if isinstance(c, ast.Call)
    }
    assert "params_to_qc_report_request" in calls
    assert "QCReportRequest" not in calls, "the panel must not build a QCReportRequest of its own"
    action = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_qc_report_action")
    action_calls = {getattr(c.func, "id", "") for c in ast.walk(action) if isinstance(c, ast.Call)}
    assert {"reload_params_from_csv", "build_qc_report_request", "start_or_attach"} <= action_calls


def test_the_worker_and_its_helpers_make_no_streamlit_calls():
    tree = _tree(PANEL)
    pure = {"qc_report_worker", "job_progress", "write_batch_map", "build_qc_report_request"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in pure:
            offenders = [ast.unparse(n) for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in {"st", "sm"}]
            assert not offenders, f"{node.name} touches Streamlit: {offenders}"


def test_the_qc_report_stage_has_a_sidebar_page():
    started = set(re.findall(r'start_or_attach\(\s*"([a-z_]+)"', PANEL.read_text(encoding="utf-8")))
    assert started == {panel.STAGE} == {"qc_report"}
    assert stage_jobs.JOB_PAGES["qc_report"] == ("visualization", "QC report")
    assert "visualization" in stage_jobs.PAGE_NAMES


def test_visualize_draws_the_panel_on_the_napari_tab_before_the_mask_guard():
    tree = _tree(APP_DIR / "pages" / "visualize.py")
    tab = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "render_napari_tab")
    panel_line = next(
        n.lineno
        for n in ast.walk(tab)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "render_qc_report_panel"
    )
    guard_line = next(n.lineno for n in tab.body if isinstance(n, ast.If) and ast.unparse(n.test) == "not mask_dirs")
    launcher_line = next(
        n.lineno
        for n in ast.walk(tab)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "render_data_viewer_launcher"
    )
    assert launcher_line < panel_line < guard_line


class _RecordingSt:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __getattr__(self, name):
        def _call(msg="", *_a, **_k):
            self.calls.append((name, str(msg)))

        return _call


def test_a_failed_job_is_named_by_its_label_not_its_stage_key(tmp_path, monkeypatch):
    rec = _RecordingSt()
    monkeypatch.setattr(stage_jobs, "st", rec)
    job = _job(tmp_path)
    job._finish("failed", error="RuntimeError: boom")
    stage_jobs.finish_render(job)
    assert rec.calls[0] == ("error", "QC report failed: RuntimeError: boom")
    other = bj.JobState(key="k2", stage="not_registered", project_root=tmp_path)
    other._finish("failed", error="x")
    stage_jobs.finish_render(other)
    assert ("error", "Not_registered failed: x") in rec.calls


def test_sentence_keeps_acronyms():
    assert stage_jobs._sentence("QC report") == "QC report"
    assert stage_jobs._sentence("OME-Zarr conversion") == "OME-Zarr conversion"
    assert stage_jobs._sentence("profiling") == "Profiling"
    assert stage_jobs._sentence("") == ""


# --------------------------------------------------------------------------- the page (AppTest)
_PANEL_APP = """
from pathlib import Path

import streamlit as st

from bfs2.ui.streamlit_app.pages.qc_report_panel import render_qc_report_panel
from bfs2.ui.streamlit_app.params import get_params
from bfs2.ui.streamlit_app.state import sync_widget_state_from_params

sync_widget_state_from_params(get_params())
render_qc_report_panel(Path(st.session_state["project_root"]))
"""


def _app(root: Path, csv: Path, *, sync: bool = False) -> AppTest:
    at = AppTest.from_string(_PANEL_APP, default_timeout=60)
    at.session_state["project_root"] = str(root)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(root)
    at.session_state["params"] = load_params_csv(csv)
    if sync:
        at.session_state["_params_widget_reload_required"] = True
    return at


@pytest.mark.parametrize("sync", [False, True], ids=["fresh", "after-csv-sync"])
def test_the_panel_draws_every_qc_row_with_its_registry_value(plate, sync):
    root, csv = plate
    at = _app(root, csv, sync=sync)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    for key in (
        "qc_batch_columns",
        "qc_biology_columns",
        "qc_feature_families",
        "qc_eps2_thresholds",
        "qc_unit_column",
    ):
        assert at.text_input(key=key).value == REGISTRY[key], key
    assert at.multiselect(key="qc_candidate_corrections").value == REGISTRY["qc_candidate_corrections"].split(",")
    assert at.multiselect(key="qc_embedding_methods").value == ["pca"]
    assert at.multiselect(key="qc_report_formats").value == ["html", "json", "csv"]
    assert at.number_input(key="qc_max_cells_per_batch").value == 3000
    assert at.selectbox(key="qc_hash_inputs").value == "fast"
    assert at.checkbox(key="qc_run_classifier_gap").value is True
    assert at.multiselect(key=panel.SIBLINGS_KEY).options == ["plate_b"]
    assert not at.button(key=panel.RUN_KEY).disabled
    assert not at.warning


def test_a_project_without_features_cannot_run(tmp_path):
    root = tmp_path / "empty"
    csv = root / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    at = _app(root, csv)
    at.run()
    assert not at.exception
    assert at.button(key=panel.RUN_KEY).disabled
    assert any("no features table" in w.value for w in at.warning)


def test_widget_edits_are_saved_as_rows_the_cli_reads(plate):
    root, csv = plate
    at = _app(root, csv)
    at.run()
    at.text_input(key="qc_batch_columns").set_value("dataset_id").run()
    at.multiselect(key="qc_candidate_corrections").set_value([]).run()
    at.multiselect(key="qc_report_formats").set_value([]).run()
    assert not at.exception
    saved = load_params_csv(csv)
    assert saved["qc_batch_columns"] == "dataset_id"
    assert saved["qc_candidate_corrections"] == "none", "a cleared list saves none, not the default"
    assert saved["qc_report_formats"] == "html,json,csv", "no formats runs the default formats"


def _wait_for_job(root: Path) -> bj.JobState:
    deadline = time.monotonic() + 30
    while (job := bj.get_job("qc_report", root)) is None or job.is_active:
        assert time.monotonic() < deadline, "the QC report job did not finish"
        time.sleep(0.05)
    return job


def test_run_builds_the_report_in_the_background_and_a_reload_still_shows_it(plate, monkeypatch):
    import bfs2.api

    root, csv = plate
    requests: list[QCReportRequest] = []

    def fake(req, progress_callback=None, output_callback=None):
        requests.append(req)
        progress_callback("qc_report", 0, 4, "Opening 2 project(s)")
        output_callback("46,094 objects from 2 project(s)")
        return _result(req.output_dir / "qc_report_2_projects_20261112_120000")

    monkeypatch.setattr(bfs2.api, "run_qc_report", fake)
    at = _app(root, csv)
    at.run()
    at.multiselect(key=panel.SIBLINGS_KEY).set_value(["plate_b"]).run()
    assert any("2 project(s)" in c.value for c in at.caption)
    at.button(key=panel.RUN_KEY).click().run()
    assert not at.exception, [str(e) for e in at.exception]

    job = _wait_for_job(root)
    assert job.status == "completed" and job.acknowledged
    [request] = requests
    assert request.project_roots == [root, root.parent / "plate_b"]
    assert request.output_dir == root / "qc_reports" and request.batch_map is None
    assert at.session_state["qc_report_result"]["overall_grade"] == "moderate"
    assert [w.value for w in at.warning] == [
        "Overall batch effect: **moderate** (worst feature group: intensity:C0). "
        "2 batches, 12,345 objects, 56 features scored."
    ]
    assert any("Normalise intensity per batch" in m.value for m in at.markdown)
    assert [c.value for c in at.code] == [
        "bfs batch_correct X",
        str(root / "qc_reports" / "qc_report_2_projects_20261112_120000" / "report.html"),
    ]
    assert {b.label for b in at.button} >= {"Open report", "Open folder"}

    # F5: a new session on the same project finds the finished job and shows its summary.
    reloaded = _app(root, csv)
    reloaded.run()
    assert not reloaded.exception
    assert any("Overall batch effect: **moderate**" in w.value for w in reloaded.warning)


def test_open_report_opens_the_html_from_the_summary(plate, monkeypatch):
    import webbrowser

    import bfs2.api

    root, csv = plate
    monkeypatch.setattr(bfs2.api, "run_qc_report", lambda req, **_k: _result(req.output_dir / "r1"))
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", lambda uri: opened.append(uri) or True)
    at = _app(root, csv)
    at.run()
    at.button(key=panel.RUN_KEY).click().run()
    _wait_for_job(root)
    at.run()
    [open_report] = [b for b in at.button if b.label == "Open report"]
    open_report.click().run()
    assert not at.exception
    assert opened == [(root / "qc_reports" / "r1" / "report.html").resolve().as_uri()]


def test_a_relative_report_folder_blocks_the_run(plate):
    root, csv = plate
    at = _app(root, csv)
    at.run()
    at.text_input(key=panel.OUTPUT_DIR_KEY).set_value("reports").run()
    assert at.button(key=panel.RUN_KEY).disabled
    assert any("not an absolute path" in w.value for w in at.warning)
