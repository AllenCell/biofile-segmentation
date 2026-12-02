"""The Classify page's feature-family picker and Benchmark tab.

The picker is a registered ``sm.multiselect`` whose value reaches the training loader as a column
filter (the same ``cls_feature_families`` row ``bfs batch`` reads), and the benchmark runs
``run_classifier_benchmark`` on a background job whose worker makes no Streamlit calls and whose
summary draws the tables and confusion plots from the output folder.
"""

from __future__ import annotations

import ast
import inspect
import logging
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("streamlit")

from bfs2.config._default_params import DEFAULT_PARAMS  # noqa: E402
from bfs2.config.parameter_schema import ClassificationParameters  # noqa: E402
from bfs2.ui.streamlit_app import background_jobs as bj  # noqa: E402
from bfs2.ui.streamlit_app import stage_jobs  # noqa: E402
from bfs2.ui.streamlit_app.pages import classification  # noqa: E402

pytestmark = pytest.mark.unit

PAGE = Path(classification.__file__)
REGISTRY = {str(r["Parameter"]): str(r["Value"]) for r in DEFAULT_PARAMS}
BENCH_KEYS = {k for k in REGISTRY if k.startswith("cls_bench_")}


@pytest.fixture(autouse=True)
def _clear_registry():
    with bj._registry_lock:
        bj._registry.clear()
    yield
    with bj._registry_lock:
        bj._registry.clear()


def _sm_widget_keys(tree: ast.AST) -> dict[str, set[str]]:
    bound: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "sm"
            and len(node.args) > 1
            and isinstance(node.args[1], ast.Constant)
        ):
            bound.setdefault(str(node.args[1].value), set()).add(node.func.attr)
    return bound


# ---------------------------------------------------------------- registration


def test_the_family_and_benchmark_rows_are_registered_at_every_layer():
    """A GUI save writes only registered rows, and the adapter reads the schema's defaults."""
    assert REGISTRY["cls_feature_families"] == ""
    assert BENCH_KEYS == {
        "cls_bench_feature_sets",
        "cls_bench_extra_tables",
        "cls_bench_gold_model",
        "cls_bench_model_type",
        "cls_bench_folds",
        "cls_bench_repeats",
        "cls_bench_seed",
        "cls_bench_merge_classes",
        "cls_bench_output_dir",
    }
    schema = ClassificationParameters()
    for key in {"cls_feature_families", *BENCH_KEYS}:
        assert str(getattr(schema, key)) == REGISTRY[key], key


def test_the_picker_and_every_benchmark_key_are_bound_by_real_sm_widgets():
    bound = _sm_widget_keys(ast.parse(PAGE.read_text(encoding="utf-8")))
    assert bound["cls_feature_families"] == {"multiselect"}
    missing = sorted(k for k in BENCH_KEYS if k not in bound)
    assert not missing, f"cls_bench_* rows with no sm.* widget: {missing}"
    assert bound["cls_bench_gold_model"] == {"selectbox", "text_input"}, "project pickles when there are any"
    assert bound["cls_bench_folds"] == bound["cls_bench_repeats"] == bound["cls_bench_seed"] == {"number_input"}


def test_the_benchmark_tab_is_the_last_tab_and_draws_the_benchmark_renderer():
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    render = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render_classification_page")
    tabs_call = next(
        n
        for n in ast.walk(render)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "tabs"
    )
    labels = [e.value for e in tabs_call.args[0].elts]  # type: ignore[attr-defined]
    assert labels[-1] == "Benchmark"
    tab = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render_benchmark_tab")
    assert BENCH_KEYS <= set(_sm_widget_keys(tab))


def test_the_job_stage_is_registered_for_the_sidebar_and_the_assistant():
    from bfs2.ui.assistant import tools as tools_mod

    assert stage_jobs.JOB_PAGES["classifier_benchmark"] == ("classification", "Classifier benchmark")
    assert "classifier_benchmark" in tools_mod.PageJob.__args__  # type: ignore[attr-defined]


def test_the_benchmark_worker_makes_no_streamlit_calls():
    for fn in (classification._run_benchmark, classification._JobLogHandler.emit):
        assert "st." not in inspect.getsource(fn), f"{fn.__qualname__} runs on a job thread"


def test_training_passes_the_families_to_the_streaming_loader():
    """The picker's value is a column filter on the SAME loader, not a second loader."""
    tree = ast.parse(PAGE.read_text(encoding="utf-8"))
    train = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_train_classifier")
    loaders = [
        c
        for c in ast.walk(train)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == "StreamingFeatureLoader"
    ]
    assert len(loaders) == 1
    assert {k.arg for k in loaders[0].keywords} == {"feature_families"}
    assert "feature_families" in {a.arg for a in train.args.kwonlyargs}


# ---------------------------------------------------------------- picker options


def test_feature_family_options_add_the_tables_embedding_models_and_the_stored_value(tmp_path):
    pytest.importorskip("pyarrow")
    table = pd.DataFrame(
        {
            "object_id": [1, 2],
            "timepoint": [1, 1],
            "gpu_a": [1.0, 2.0],
            "emb_celldino3d_mitotic_v1_0": [0.1, 0.2],
            "emb_dinov2_0": [0.3, 0.4],
        }
    )
    path = tmp_path / "features.parquet"
    table.to_parquet(path, index=False)
    assert classification.feature_family_options(str(path), "") == [
        "gpu",
        "cp",
        "emb",
        "emb:celldino3d_mitotic_v1",
        "emb:dinov2",
    ]
    assert classification.feature_family_options(None, "emb:saved,gpu") == ["gpu", "cp", "emb", "emb:saved"]
    assert classification.feature_family_options(str(tmp_path / "missing.csv")) == ["gpu", "cp", "emb"]


# ---------------------------------------------------------------- inputs


def _params(**overrides) -> dict:
    params = {k: v for k, v in REGISTRY.items() if k.startswith("cls_")}
    params.update(overrides)
    return params


def test_benchmark_inputs_resolve_relative_paths_under_the_project_and_refuse_missing_files(tmp_path):
    (tmp_path / "features").mkdir()
    (tmp_path / "annotations").mkdir()
    features = tmp_path / "features" / "f.csv"
    annotations = tmp_path / "annotations" / "a.json"
    features.write_text("x", encoding="utf-8")
    annotations.write_text("{}", encoding="utf-8")
    (tmp_path / "models").mkdir()
    gold = tmp_path / "models" / "rf.pkl"
    gold.write_bytes(b"x")
    extra = tmp_path / "emb.parquet"
    extra.write_bytes(b"x")

    inputs = classification.benchmark_inputs(
        _params(
            cls_bench_feature_sets=" gold, gpu+cp ,emb:celldino3d_mitotic_v1",
            cls_bench_extra_tables=f"emb.parquet;{extra}",
            cls_bench_gold_model="models/rf.pkl",
            cls_bench_folds="3.0",
            cls_bench_repeats="2",
            cls_bench_seed="7",
            cls_bench_merge_classes="default",
            cls_bench_output_dir="reports/bench",
        ),
        tmp_path,
        str(features),
        str(annotations),
    )
    assert inputs.feature_sets == ("gold", "gpu+cp", "emb:celldino3d_mitotic_v1")
    assert inputs.extra_tables == (extra, extra)
    assert inputs.gold_model == gold
    assert (inputs.folds, inputs.repeats, inputs.seed) == (3, 2, 7)
    assert inputs.merge_classes == "default"
    assert inputs.out_dir.parent == tmp_path / "reports" / "bench"

    with pytest.raises(ValueError, match="features file"):
        classification.benchmark_inputs(_params(), tmp_path, None, str(annotations))
    with pytest.raises(ValueError, match="annotations file"):
        classification.benchmark_inputs(_params(), tmp_path, str(features), str(tmp_path / "gone.json"))
    csv_annotations = tmp_path / "annotations" / "a.csv"
    csv_annotations.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="reads the annotation JSON"):
        classification.benchmark_inputs(_params(), tmp_path, str(features), str(csv_annotations))
    with pytest.raises(ValueError, match="'gold' needs a gold model"):
        classification.benchmark_inputs(
            _params(cls_bench_feature_sets="gold,gpu"), tmp_path, str(features), str(annotations)
        )
    with pytest.raises(ValueError, match="Extra table"):
        classification.benchmark_inputs(
            _params(cls_bench_extra_tables="nope.parquet"), tmp_path, str(features), str(annotations)
        )
    with pytest.raises(ValueError, match="Gold model pickle not found"):
        classification.benchmark_inputs(
            _params(cls_bench_gold_model="models/other.pkl"), tmp_path, str(features), str(annotations)
        )


def test_extra_tables_accept_the_clis_commas_as_well_as_semicolons(tmp_path):
    features = tmp_path / "f.csv"
    annotations = tmp_path / "a.json"
    features.write_text("x", encoding="utf-8")
    annotations.write_text("{}", encoding="utf-8")
    for name in ("e1.parquet", "e2.parquet"):
        (tmp_path / name).write_bytes(b"x")
    inputs = classification.benchmark_inputs(
        _params(cls_bench_extra_tables="e1.parquet,e2.parquet"), tmp_path, str(features), str(annotations)
    )
    assert inputs.extra_tables == (tmp_path / "e1.parquet", tmp_path / "e2.parquet")


def test_project_model_pickles_are_project_relative_posix_paths_newest_first(tmp_path):
    import os
    import time

    (tmp_path / "models" / "sub").mkdir(parents=True)
    older = tmp_path / "models" / "sub" / "old.pkl"
    newer = tmp_path / "models" / "new.pkl"
    older.write_bytes(b"x")
    newer.write_bytes(b"x")
    now = time.time()
    os.utime(older, (now - 100, now - 100))
    os.utime(newer, (now, now))
    assert classification._project_model_pickles(tmp_path) == ["models/new.pkl", "models/sub/old.pkl"]
    assert classification._project_model_pickles(tmp_path / "none") == []


def test_feature_table_columns_reads_the_header_only(tmp_path, monkeypatch):
    """The picker draws on every rerun; the preview's row count re-read a whole CSV once a minute."""
    from bfs2.classification import feature_table

    path = tmp_path / "f.csv"
    path.write_text("object_id,gpu_a,emb_m_0\n1,2.0,0.1\n", encoding="utf-8")

    def no_profile(self):
        raise AssertionError("the row count must not be computed for the picker")

    monkeypatch.setattr(feature_table.FeatureTable, "_profile_csv", no_profile)
    classification._feature_table_columns.clear()
    assert classification._feature_table_columns(str(path), 1) == ["object_id", "gpu_a", "emb_m_0"]
    assert classification.feature_family_options(str(path)) == ["gpu", "cp", "emb", "emb:m"]


def test_benchmark_inputs_default_merge_is_none_and_default_sets_are_the_registry_value(tmp_path):
    features = tmp_path / "f.csv"
    annotations = tmp_path / "a.json"
    features.write_text("x", encoding="utf-8")
    annotations.write_text("{}", encoding="utf-8")
    inputs = classification.benchmark_inputs(_params(), tmp_path, str(features), str(annotations))
    assert inputs.merge_classes is None
    assert inputs.gold_model is None
    assert inputs.feature_sets == ("gpu+cp", "gpu", "cp")
    assert inputs.model_type == "random_forest"
    assert inputs.out_dir.parent == tmp_path / "reports" / "classifier_benchmark"


# ---------------------------------------------------------------- worker and summary


def _inputs(tmp_path: Path) -> classification.BenchmarkInputs:
    return classification.BenchmarkInputs(
        annotations=tmp_path / "a.json",
        features=tmp_path / "f.csv",
        feature_sets=("gpu+cp", "gpu"),
        extra_tables=(tmp_path / "e.parquet",),
        gold_model=None,
        model_type="random_forest",
        folds=3,
        repeats=2,
        seed=1,
        merge_classes="default",
        out_dir=tmp_path / "out",
    )


def test_worker_forwards_the_inputs_and_the_benchmark_log_to_the_job(tmp_path, monkeypatch):
    import bfs2.classification.benchmark as bench

    captured: dict = {}

    def fake_run(annotations, features, **kwargs):
        captured.update(annotations=annotations, features=features, **kwargs)
        logging.getLogger("bfs2.classification.benchmark").info("Benchmarking gpu+cp (657 features)")
        logging.getLogger("bfs2.classification.benchmark").warning("3 labelled objects dropped")
        return SimpleNamespace(
            out_dir=kwargs["out_dir"],
            files=[kwargs["out_dir"] / "summary.csv"],
            n_objects=1904,
            n_scenes=198,
            n_unmatched_annotations=17,
            feature_sets={"gpu+cp": ["a"] * 657, "gpu": ["b"] * 24},
            class_names=["interphase", "mitotic"],
        )

    monkeypatch.setattr(bench, "run_classifier_benchmark", fake_run)
    job = bj.JobState(key="k", stage="classifier_benchmark", project_root=tmp_path)
    result = classification._run_benchmark(job, _inputs(tmp_path))

    assert captured["feature_sets"] == ["gpu+cp", "gpu"]
    assert captured["extra_tables"] == [tmp_path / "e.parquet"]
    assert (captured["folds"], captured["repeats"], captured["seed"]) == (3, 2, 1)
    assert captured["merge_classes"] == "default"
    assert captured["gold_model"] is None
    assert captured["out_dir"] == tmp_path / "out"
    assert result["ok"] and result["n_objects"] == 1904 and result["feature_sets"] == {"gpu+cp": 657, "gpu": 24}
    levels = [(m.level, m.text) for m in job.messages()]
    assert ("info", "Benchmarking gpu+cp (657 features)") in levels
    assert ("warning", "3 labelled objects dropped") in levels
    assert job.completed == job.total == 1
    assert not any(
        isinstance(h, classification._JobLogHandler)
        for h in logging.getLogger("bfs2.classification.benchmark").handlers
    )


def test_job_log_handler_ignores_records_from_another_jobs_thread(tmp_path):
    import threading

    job = bj.JobState(key="k", stage="classifier_benchmark", project_root=tmp_path)
    handler = classification._JobLogHandler(job)
    log = logging.getLogger("bfs2.classification.benchmark")
    log.addHandler(handler)
    try:
        log.info("Benchmarking mine")
        other = threading.Thread(target=lambda: log.info("Benchmarking theirs"))
        other.start()
        other.join()
    finally:
        log.removeHandler(handler)
    assert [m.text for m in job.messages()] == ["Benchmarking mine"]


def test_worker_removes_its_log_handler_when_the_benchmark_raises(tmp_path, monkeypatch):
    import bfs2.classification.benchmark as bench

    def boom(*_a, **_k):
        raise ValueError("Feature set 'emb' matches no feature column")

    monkeypatch.setattr(bench, "run_classifier_benchmark", boom)
    job = bj.JobState(key="k", stage="classifier_benchmark", project_root=tmp_path)
    with pytest.raises(ValueError, match="matches no feature column"):
        classification._run_benchmark(job, _inputs(tmp_path))
    assert not any(
        isinstance(h, classification._JobLogHandler)
        for h in logging.getLogger("bfs2.classification.benchmark").handlers
    )


def test_run_benchmark_starts_the_classifier_benchmark_job_without_a_completion_hook(tmp_path, monkeypatch):
    captured: dict = {}

    def fake_start(stage, project_root, target, *, on_complete, render_summary, label):
        captured.update(stage=stage, project_root=project_root, on_complete=on_complete, render_summary=render_summary)

    monkeypatch.setattr(classification, "start_or_attach", fake_start)
    classification.run_benchmark(tmp_path, _inputs(tmp_path))
    assert captured["stage"] == "classifier_benchmark"
    assert captured["project_root"] == tmp_path
    assert captured["on_complete"] is None
    assert captured["render_summary"] is classification._render_benchmark_summary


def _summary_frame() -> pd.DataFrame:
    rows = []
    for feature_set, means in (("gpu+cp", (0.664, 0.618, 0.414)), ("gpu", (0.628, 0.724, 0.423))):
        for model, mean in zip(("random_forest", "linear_probe", "knn"), means, strict=True):
            for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
                rows.append(
                    {
                        "feature_set": feature_set,
                        "model": model,
                        "metric": metric,
                        "mean": mean,
                        "sd": 0.041,
                        "ci_low": mean - 0.045,
                        "ci_high": mean + 0.045,
                        "n_folds": 25,
                    }
                )
    return pd.DataFrame(rows)


def test_benchmark_headline_pivots_one_row_per_set_in_benchmark_order():
    table = classification.benchmark_headline(_summary_frame(), "balanced_accuracy")
    assert list(table.index) == ["gpu+cp", "gpu"]
    assert list(table.columns) == ["random_forest", "linear_probe", "knn"]
    assert table.loc["gpu+cp", "random_forest"] == "0.664 ± 0.041 [0.619, 0.709]"


class _RecordingSt:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def columns(self, n):
        return [self] * (n if isinstance(n, int) else len(n))

    def expander(self, label, **_k):
        self.calls.append(("expander", str(label)))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        def _call(msg="", *_a, **_k):
            self.calls.append((name, str(msg)))

        return _call


def test_summary_draws_the_tables_the_confusion_plots_and_the_report_from_the_output_folder(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    _summary_frame().to_csv(out / "summary.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": "random_forest",
                "set_a": "gpu+cp",
                "set_b": "gpu",
                "metric": metric,
                "mean_diff": 0.036,
                "ci_low": -0.007,
                "ci_high": 0.079,
                "p_corrected_t": 0.09,
                "mcnemar_p": 0.2,
            }
            for metric in ("accuracy", "balanced_accuracy", "macro_f1")
        ]
    ).to_csv(out / "pairwise.csv", index=False)
    (out / "confusion_gpu+cp.png").write_bytes(b"png")
    (out / "confusion_gpu.png").write_bytes(b"png")
    (out / "report.md").write_text("# Classifier benchmark\n", encoding="utf-8")

    rec = _RecordingSt()
    monkeypatch.setattr(classification, "st", rec)
    monkeypatch.setattr(classification, "subsection", lambda title, **_k: rec.calls.append(("subsection", title)))
    job = bj.JobState(key="k", stage="classifier_benchmark", project_root=tmp_path)
    job._finish(
        "completed",
        result={
            "ok": True,
            "out_dir": str(out),
            "n_objects": 1904,
            "n_scenes": 198,
            "n_unmatched_annotations": 17,
            "feature_sets": {"gpu+cp": 657, "gpu": 24},
        },
    )
    classification._render_benchmark_summary(job)

    kinds = [k for k, _ in rec.calls]
    assert kinds.count("dataframe") == 6, "headline x3 metrics, summary.csv, pairwise view, pairwise.csv"
    assert kinds.count("image") == 2
    assert ("subsection", "Confusion matrices") in rec.calls
    assert ("expander", "report.md") in rec.calls
    assert any(k == "markdown" and m.startswith("# Classifier benchmark") for k, m in rec.calls)
    assert rec.calls[0][0] == "success" and "1904 objects over 198 scenes" in rec.calls[0][1]


_PAGE_APP = """
from bfs2.ui.streamlit_app.pages.classification import render_classification_page
from bfs2.ui.streamlit_app.params import get_params
from bfs2.ui.streamlit_app.state import sync_widget_state_from_params
sync_widget_state_from_params(get_params())
render_classification_page()
"""


def test_the_classify_page_renders_the_picker_and_the_benchmark_tab(tmp_path, monkeypatch):
    """Both new controls drawn through Streamlit's AppTest on a project with a features table and a pickle."""
    import pandas as pd
    from streamlit.testing.v1 import AppTest

    from bfs2.config.params_io import ensure_default_params, load_params_csv

    csv = tmp_path / "configs" / "processing_parameters.csv"
    csv.parent.mkdir(parents=True)
    ensure_default_params(csv)
    (tmp_path / "features").mkdir()
    pd.DataFrame({"object_id": [1], "timepoint": [1], "gpu_a": [1.0], "emb_cd3d_0": [0.1]}).to_csv(
        tmp_path / "features" / "f.csv", index=False
    )
    (tmp_path / "annotations").mkdir()
    (tmp_path / "annotations" / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "rf.pkl").write_bytes(b"x")
    monkeypatch.chdir(tmp_path)
    at = AppTest.from_string(_PAGE_APP, default_timeout=120)
    at.session_state["project_root"] = str(tmp_path)
    at.session_state["params_csv_path"] = csv
    at.session_state["params_project_root"] = str(tmp_path)
    at.session_state["params"] = load_params_csv(csv)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    picker = at.multiselect(key="cls_feature_families")
    assert picker.options == ["gpu", "cp", "emb", "emb:cd3d"] and picker.value == []
    assert at.text_input(key="cls_bench_feature_sets").value == "gpu+cp,gpu,cp"
    gold = at.selectbox(key="cls_bench_gold_model")
    assert gold.options == ["(none)", "models/rf.pkl"] and gold.value == ""  # AppTest reports the formatted labels
    assert at.number_input(key="cls_bench_folds").value == 5
    assert at.text_input(key="cls_bench_output_dir").value == "reports/classifier_benchmark"


def test_summary_reports_a_failed_job_instead_of_tables(tmp_path, monkeypatch):
    rec = _RecordingSt()
    monkeypatch.setattr(classification, "st", rec)
    job = bj.JobState(key="k", stage="classifier_benchmark", project_root=tmp_path)
    job._finish("failed", error="Feature set 'emb' matches no feature column")
    classification._render_benchmark_summary(job)
    assert rec.calls == [("error", "Feature set 'emb' matches no feature column")]
