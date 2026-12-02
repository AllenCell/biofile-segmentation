"""Viewer exports (P3-16/17/18): background data exports, the banner and size guard, the view snapshot.

The regression tests at the end exercise the registered callbacks the way a click
does, so they also run against the tree before this change (where they fail): the
outlier download was never sent, a missing kaleido raised out of the callback, a
preset export with nothing picked did nothing, and chart files had a generic name.
"""

from __future__ import annotations

import importlib.util
import json
import time
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from bfs2.ui.dashboard.context import DashboardConfig
from bfs2.ui.dashboard.filter_state import FilterState
from tests.test_ui.test_dashboard_app import _make_store, _registered_callback
from tests.test_ui.test_dashboard_kpi_strip import VOL, _plate_store

_HAS_DASH = all(
    importlib.util.find_spec(m) is not None
    for m in ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
)
_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")


def _build(store, root: Path):
    from bfs2.ui.dashboard.app import build_dash_app

    return build_dash_app(store, DashboardConfig(project_root=str(root), session_id="s"))


def _trigger(fn, prop_id: str, value=1, **kwargs):
    """Call a callback closure as if ``prop_id`` changed to ``value``."""
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop_id, "value": value}]))
    try:
        return fn(**kwargs)
    finally:
        context_value.reset(token)


def _wait(jobs, job_id: str, timeout: float = 30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = jobs.get(job_id)
        if job is not None and job.state != "running":
            return job
        time.sleep(0.05)
    raise AssertionError(f"export job {job_id} did not finish within {timeout} s")


def _token(path: Path) -> str:
    """The project token export_basename puts in a file name."""
    return path.name.replace("_", "-")


def _callback_with_input(input_id: str):
    """The inner closure of the registered callback that takes ``input_id`` as an Input."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    entry = next(e for e in GLOBAL_CALLBACK_MAP.values() if any(i.get("id") == input_id for i in e.get("inputs", [])))
    return entry["callback"].__wrapped__


def _vctx(store, root: Path):
    from bfs2.ui.dashboard.app import build_viewer_context

    return build_viewer_context(store, DashboardConfig(project_root=str(root), session_id="s"))


def _apply(value: list, out) -> list:
    """The pending-job list after a callback's output: a Patch's list edits, a whole list, or no change."""
    from dash import Patch, no_update

    if out is no_update:
        return value
    if not isinstance(out, Patch):
        return list(out)
    value = list(value)
    for op in out.to_plotly_json()["operations"]:
        if op["operation"] == "Append":
            value.append(op["params"]["value"])
        elif op["operation"] == "Remove":
            value = [v for v in value if v != op["params"]["value"]]
        else:
            raise AssertionError(f"unexpected Patch operation {op}")
    return value


# ---------------------------------------------------------------- jobs, poll, guard
@pytest.mark.unit
def test_export_jobs_record_success_and_errors(tmp_path):
    from bfs2.ui.dashboard.export_data_callbacks import ExportJobs

    jobs = ExportJobs()
    out = tmp_path / "a.csv"
    out.write_bytes(b"x,")
    ok = jobs.start("Rows", lambda: (out, "1 rows"), background=False)
    assert jobs.get(ok).state == "done" and jobs.get(ok).n_bytes == 2 and jobs.get(ok).path == str(out)

    def boom():
        raise ValueError("disk full")

    bad = jobs.start("Rows", boom, background=False)
    assert jobs.get(bad).state == "error" and "disk full" in jobs.get(bad).error
    threaded = jobs.start("Rows", lambda: (out, "1 rows"))
    assert _wait(jobs, threaded).state == "done"


@pytest.mark.unit
def test_export_jobs_drop_finished_jobs_after_the_ttl(tmp_path, monkeypatch):
    from bfs2.ui.dashboard import export_data_callbacks as mod

    jobs = mod.ExportJobs()
    out = tmp_path / "a.csv"
    out.write_bytes(b"x")
    old = jobs.start("Rows", lambda: (out, "1 rows"), background=False)
    monkeypatch.setattr(mod, "JOB_TTL_S", -1.0)
    new = jobs.start("Rows", lambda: (out, "1 rows"), background=False)
    assert jobs.get(old) is None and jobs.get(new) is not None


@pytest.mark.unit
@_dash
def test_poll_delivers_a_finished_file_and_keeps_the_running_ones(tmp_path):
    import threading

    from bfs2.ui.dashboard.export_data_callbacks import ExportJobs, poll_export_jobs

    jobs = ExportJobs()
    out = tmp_path / "rows.csv"
    out.write_bytes(b"a,1")
    gate = threading.Event()

    def slow():
        gate.wait(10)
        return out, "1 rows"

    running = jobs.start("Table rows", slow)
    done = jobs.start("Filtered objects", lambda: (out, "1 rows × 1 columns"), background=False)
    ready, remaining, banner = poll_export_jobs([running, done], jobs)
    assert ready == done and remaining == [running]
    hide, title, _children, color = banner
    assert hide is False and title == "Filtered objects exported (1 more running)" and color == "teal"
    # Dash drops a poll response a newer tick overtook: the next tick, holding the
    # same pending list, must report the finished job again.
    assert poll_export_jobs([running, done], jobs)[0] == done
    ready, remaining, banner = poll_export_jobs(remaining, jobs)
    assert ready is None and remaining == [running] and banner[1].startswith("Exporting table rows")
    gate.set()
    _wait(jobs, running)
    assert poll_export_jobs(remaining, jobs)[1] == []
    assert poll_export_jobs([], jobs) == (None, [], None)
    assert poll_export_jobs(["gone"], jobs) == (None, [], None)


@pytest.mark.unit
@_dash
def test_poll_keeps_files_over_the_download_guard_in_the_folder(tmp_path, monkeypatch):
    from bfs2.ui.dashboard import export_data_callbacks as mod

    jobs = mod.ExportJobs()
    out = tmp_path / "big.csv"
    out.write_bytes(b"x" * 2048)
    job = jobs.start("Filtered objects", lambda: (out, "9 rows × 1 columns"), background=False)
    monkeypatch.setattr(mod, "DOWNLOAD_MAX_BYTES", 1024)  # simulate the 200 MiB guard
    ready, remaining, banner = mod.poll_export_jobs([job], jobs)
    assert ready is None and remaining == []
    _hide, title, children, color = banner
    assert title == "Filtered objects saved" and color == "yellow"
    text = children.children[0].children
    assert "2.0 KiB" in text and "is over the 1.0 KiB browser-download limit" in text
    assert children.children[1].children == str(out)


@pytest.mark.unit
@_dash
def test_poll_reports_a_failed_job():
    from bfs2.ui.dashboard.export_data_callbacks import ExportJobs, poll_export_jobs

    jobs = ExportJobs()

    def boom():
        raise RuntimeError("ConnectionException: store closed")

    job = jobs.start("Class fractions", boom, background=False)
    ready, remaining, banner = poll_export_jobs([job], jobs)
    assert ready is None and remaining == [] and banner[1] == "Class fractions failed" and banner[3] == "red"
    assert "store closed" in banner[2]


@pytest.mark.unit
def test_export_scope_spec_drops_only_the_scene():
    from bfs2.analytics.store_filters import FilterSpec
    from bfs2.ui.dashboard.export_data_callbacks import export_scope_spec

    spec = FilterSpec(scene="S0", scenes=("S0",), classes=("M",))
    assert export_scope_spec(spec, "view") is spec
    assert export_scope_spec(spec, "all") == FilterSpec(classes=("M",))


# ---------------------------------------------------------------- data exports on a real store
@pytest.mark.unit
@_dash
def test_start_data_export_rows_summary_and_classes(tmp_path):
    from bfs2.analytics.store_filters import FilterSpec
    from bfs2.ui.dashboard.export_data_callbacks import ExportJobs, start_data_export

    store = _plate_store(tmp_path, n_scenes=6)
    vctx = _vctx(store, tmp_path)
    jobs = ExportJobs()
    rows = jobs.get(start_data_export(vctx, "rows", FilterSpec(classes=("G1",)), jobs=jobs, background=False))
    written = pd.read_csv(rows.path)
    assert rows.state == "done" and set(written["predicted_class"]) == {"G1"}
    assert len(written) == sum(1 + s % 3 for s in range(6)) and len(written.columns) == len(store.all_columns())
    assert Path(rows.path).parent == tmp_path / "visualizations" / "exports"
    assert Path(rows.path).name.startswith(f"bfs_objects_{_token(tmp_path)}_all-scenes_")
    summary = jobs.get(start_data_export(vctx, "summary", FilterSpec(scene="S1"), jobs=jobs, background=False))
    frame = pd.read_csv(summary.path)
    assert list(frame["scene_key"]) == [f"S{i}" for i in range(6)]  # every scene, whatever the scene filter
    assert list(frame["n_objects"]) == [2 + s % 3 for s in range(6)] and f"{VOL}_median" in frame
    assert "6 scenes" in summary.detail and "scene-summary" in Path(summary.path).name
    classes = jobs.get(start_data_export(vctx, "classes", FilterSpec(), fmt="parquet", jobs=jobs, background=False))
    fractions = pd.read_parquet(classes.path)
    assert (fractions[["G1_fraction", "M_fraction"]].sum(axis=1).round(12) == 1.0).all()
    assert list(fractions["M_n"]) == [1] * 6
    table = jobs.get(
        start_data_export(vctx, "table", FilterSpec(), columns=["scene_key", VOL], jobs=jobs, background=False)
    )
    assert list(pd.read_csv(table.path).columns) == ["scene_key", VOL]
    with pytest.raises(ValueError, match="Unknown export kind"):
        start_data_export(vctx, "pdf", FilterSpec(), jobs=jobs)


@pytest.mark.unit
@_dash
def test_class_fraction_export_needs_a_classifier(tmp_path):
    from bfs2.analytics.store_filters import FilterSpec
    from bfs2.analytics.track_data import TrackDataStore, discover_sources
    from bfs2.ui.dashboard.export_data_callbacks import ExportJobs, start_data_export

    (tmp_path / "features").mkdir()
    pd.DataFrame({"scene_id": ["S0"], "timepoint": [0], "object_id": [1], VOL: [1.0]}).to_parquet(
        tmp_path / "features" / "features.parquet"
    )
    vctx = _vctx(TrackDataStore(discover_sources(tmp_path)), tmp_path)
    with pytest.raises(ValueError, match="No classifier run"):
        start_data_export(vctx, "classes", FilterSpec(), jobs=ExportJobs(), background=False)


@pytest.mark.unit
@_dash
def test_data_export_buttons_start_a_job_and_the_poll_downloads_it(tmp_path):
    from dash import no_update

    from bfs2.ui.dashboard.export_data_callbacks import EXPORT_JOBS

    _build(_plate_store(tmp_path), tmp_path)
    start = _callback_with_input("dv-export-rows")
    args = {
        "_rows": 1,
        "_summary": 0,
        "_classes": 0,
        "tables": [],
        "fmt": "csv",
        "scope": "all",
        "filter_data": FilterState(scenes=("S0",)).to_store(),
        "y": [VOL],
    }
    added, hide, title, _msg, _color, reset = _trigger(start, "dv-export-rows.n_clicks", **args)
    pending = _apply(["older"], added)
    assert pending[0] == "older" and hide is False and title == "Exporting filtered objects…"
    # The poll runs while a job is pending, and stops once none is.
    running = _callback_with_input("dv-export-jobs")
    assert running(pending) is False and running([]) is True
    # Wildcard (ALL) outputs take a list (a bare no_update is an HTTP 500): one entry per table button.
    assert reset == [no_update] * len(args["tables"])
    job = _wait(EXPORT_JOBS, pending[1])
    assert len(pd.read_csv(job.path)) == sum(2 + s % 3 for s in range(5))  # "All scenes" ignores S0
    # A table panel mounting reports n_clicks 0: no export.
    assert _trigger(
        start, '{"panel":"panel-3","type":"dv-panel-table-export-all"}.n_clicks', 0, **{**args, "tables": [0, 0]}
    ) == (*(no_update,) * 5, [no_update, no_update])
    poll = _registered_callback("dv-export-ready.data")
    ready, removed, *banner = poll(1, [pending[1]])
    assert ready == pending[1] and _apply([pending[1]], removed) == []
    assert banner[1] == "Filtered objects exported"
    # A tick with nothing finished leaves the list alone.
    assert poll(1, [])[:2] == (no_update, no_update)
    deliver = _registered_callback("dv-data-download.data")
    assert deliver(ready)["filename"] == Path(job.path).name
    assert deliver(None) is no_update and deliver("job-unknown") is no_update


@pytest.mark.unit
@_dash
@pytest.mark.parametrize("poll_lands_last", [True, False])
def test_a_poll_overlapping_an_export_click_keeps_the_new_job_and_polls_it(tmp_path, poll_lands_last):
    """W2-69: the start and the poll each wrote the whole pending list from a stale State.

    A poll in flight with ``[A]`` (A finished) and a click that adds B: the poll's ``[]``
    and ``disabled=True`` landing last lost B (never delivered, the banner stuck at
    "Exporting…"); the click's ``[A, B]`` landing last brought A back, so the next tick
    downloaded it again. Each now writes only its own change, and the poll runs while
    the merged list holds a job.
    """
    import inspect

    from bfs2.ui.dashboard.export_data_callbacks import EXPORT_JOBS

    _build(_plate_store(tmp_path), tmp_path)
    out = tmp_path / "a.csv"
    out.write_text("a\n1\n", encoding="utf-8")
    finished = EXPORT_JOBS.start("Filtered objects", lambda: (out, "1 rows"), background=False)
    start = _callback_with_input("dv-export-rows")
    poll = _registered_callback("dv-export-ready.data")
    args = {
        "_rows": 1,
        "_summary": 0,
        "_classes": 0,
        "tables": [],
        "fmt": "csv",
        "scope": "all",
        "filter_data": FilterState().to_store(),
        "y": [VOL],
    }
    if "pending" in inspect.signature(start).parameters:  # the list as the click's request read it
        args["pending"] = [finished]
    click_out = _trigger(start, "dv-export-rows.n_clicks", **args)[0]
    poll_out = poll(1, [finished])[1]  # the tick that began before the click
    added = _apply([], click_out)[-1]
    pending = [finished]
    for landed in (click_out, poll_out) if poll_lands_last else (poll_out, click_out):
        pending = _apply(pending, landed)
    assert pending == [added]
    # The poll keeps running for the new job, whichever response landed last.
    assert _callback_with_input("dv-export-jobs")(pending) is False
    _wait(EXPORT_JOBS, added)


@pytest.mark.unit
@_dash
def test_table_all_rows_button_exports_the_tables_columns(tmp_path):
    from bfs2.ui.dashboard.export_data_callbacks import EXPORT_JOBS

    _build(_make_store(tmp_path), tmp_path)
    start = _callback_with_input("dv-export-rows")
    added, *_rest, reset = _trigger(
        start,
        '{"panel":"panel-3","type":"dv-panel-table-export-all"}.n_clicks',
        1,
        _rows=0,
        _summary=0,
        _classes=0,
        tables=[1],
        fmt="csv",
        scope="view",
        filter_data=FilterState(scenes=("S0",), tp_range=(0, 0)).to_store(),
        y=["volume"],
    )
    pending = _apply([], added)
    # The button is reset, so the grid re-mounting it never re-starts the export.
    assert reset == [0]
    written = pd.read_csv(_wait(EXPORT_JOBS, pending[0]).path)
    assert list(written.columns) == ["scene_key", "timepoint", "object_id", "track_id", "predicted_class", "volume"]
    assert len(written) == 2


# ---------------------------------------------------------------- view snapshot
@pytest.mark.unit
def test_snapshot_panels_follow_the_grid_order_and_note_what_they_skip():
    from bfs2.ui.dashboard.view_snapshot_callbacks import snapshot_panels

    panels = [
        {"id": "panel-chart", "type": "chart"},
        {"id": "panel-lineage", "type": "lineage"},
        {"id": "panel-1", "type": "histogram"},
        {"id": "panel-2", "type": "table"},
        {"id": "panel-3", "type": "plate_map"},
    ]
    layout = [
        {"i": "panel-chart", "x": 6, "y": 0, "w": 6, "h": 8},
        {"i": "panel-lineage", "x": 0, "y": 0, "w": 6, "h": 8},
        {"i": "panel-1", "x": 0, "y": 8, "w": 6, "h": 8},
        {"i": "panel-2", "x": 6, "y": 8, "w": 6, "h": 8},
        {"i": "panel-3", "x": 0, "y": 16, "w": 12, "h": 8},
    ]
    fig = {"data": [{"type": "bar"}], "layout": {"title": {"text": "Volume histogram"}}}
    snap = snapshot_panels(
        panels,
        layout,
        main_figure={"data": [{"type": "scatter"}], "layout": {}},
        lineage_figure={},
        graph_figures={"panel-1": fig},
        tables={"panel-2": (["a", "b"], [{"a": i, "b": -i} for i in range(300)])},
        max_table_rows=5,
    )
    assert [p.kind for p in snap] == ["lineage", "main chart", "histogram", "table", "plate_map"]
    assert snap[0].figure is None and snap[0].note == "not drawn when the snapshot was taken"
    assert snap[1].title == "Main chart" and snap[2].title == "Volume histogram"
    assert snap[3].table == (("a", "b"), tuple((i, -i) for i in range(5))) and snap[3].note == "first 5 loaded rows"
    assert snap[4].note == "this panel type has no figure to capture"


@pytest.mark.unit
@_dash
def test_view_snapshot_writes_every_panel_kpis_filters_and_config(tmp_path):
    pytest.importorskip("plotly")
    from bfs2.ui.dashboard.export_data_callbacks import EXPORT_JOBS

    _build(_plate_store(tmp_path), tmp_path)
    snap = _callback_with_input("dv-export-snapshot-html")
    fig = {"data": [{"type": "scatter", "x": [1], "y": [2]}], "layout": {"title": {"text": "Chart"}}}
    from bfs2.ui.dashboard.view_config import PRESET_CONTROL_IDS

    kwargs = {
        "_html": 1,
        "_zip": 0,
        "filter_data": FilterState(classes=("M",)).to_store(),
        "y": [VOL],
        "mode_data": {"mode": "plate"},
        "rail_interval": None,
        "panels": [{"id": "panel-chart", "type": "chart"}, {"id": "panel-1", "type": "histogram"}],
        "grid_layout": [],
        "main_figure": fig,
        "lineage_figure": None,
        "graph_figs": [fig],
        "graph_ids": [{"type": "dv-panel-graph", "panel": "panel-1"}],
        "table_rows": [],
        "table_cols": [],
        "table_ids": [],
        # The filter rows' published predicates (dvfr-spec / dvfr-cspec), not the v1 sliders.
        "numeric": [{"column": VOL, "lo": 1.0, "hi": None, "mode": "value"}],
        "categorical": [{"column": "predicted_class", "values": ["M"], "exclude": False}],
        "clf_vals": [],
        "clf_ids": [],
    }
    fn = snap
    values = [None] * len(PRESET_CONTROL_IDS)
    settings = [None, {}, [], []]  # the fit card's, the KPI strip's and the embedding panels' settings

    def call(prop):
        from dash._callback_context import context_value
        from dash._utils import AttributeDict

        token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop, "value": 1}]))
        try:
            return fn(*kwargs.values(), *values, *settings)
        finally:
            context_value.reset(token)

    added, _disabled, *_banner = call("dv-export-snapshot-html.n_clicks")
    job = _wait(EXPORT_JOBS, _apply([], added)[0])
    html = Path(job.path).read_text(encoding="utf-8")
    assert job.path.endswith(".html") and "bfs_view_" in job.path and "_all-scenes_plate_" in job.path
    assert html.count('class="plot-spec"') == 2 and html.count('id="plotlyjs"') == 1
    assert "Class (predicted_class): M" in html and "Objects" in html and "Plate KPIs · all 5 scenes" in html
    assert "view_config.json" in html and job.detail == "2 panel(s), 1 active filter(s)"
    added, *_ = call("dv-export-snapshot-zip.n_clicks")
    zipped = _wait(EXPORT_JOBS, _apply([], added)[0])
    with zipfile.ZipFile(zipped.path) as zf:
        assert {"snapshot.html", "kpis.csv", "filters.txt", "view_config.json"} <= set(zf.namelist())
        assert zf.read("filters.txt").decode() == "Class (predicted_class): M\n"
        filters = json.loads(zf.read("view_config.json"))["filters"]
    # The snapshot's view config carries the v2 filter rows a Load restores.
    assert [r["column"] for r in filters["numeric"]] == [VOL]
    assert filters["categorical"][0]["values"] == ["M"]


@pytest.mark.unit
@_dash
def test_view_snapshot_records_the_selected_classifier_and_the_view_settings(tmp_path, monkeypatch):
    # Regression: after the user picked another classifier run, the snapshot's
    # provenance still named the run the viewer launched with (the figures used the
    # picked one), and its view_config.json left out the fit card's, the KPI strip's
    # and the embedding panels' settings that a saved view carries.
    pytest.importorskip("plotly")
    from bfs2.ui.dashboard import view_snapshot_callbacks as vsc
    from bfs2.ui.dashboard.export_data_callbacks import EXPORT_JOBS
    from bfs2.ui.dashboard.fit_panel import fit_settings_from_controls
    from bfs2.ui.dashboard.view_config import FIT_SETTINGS_KEY, KPI_VIEW_KEY, PRESET_CONTROL_KEYS

    _build(_plate_store(tmp_path), tmp_path)
    provenance: dict = {}
    real = vsc.build_view_snapshot_html

    def spy(*args, **kwargs):
        provenance.update(kwargs["provenance"])
        return real(*args, **kwargs)

    monkeypatch.setattr(vsc, "build_view_snapshot_html", spy)
    controls = dict.fromkeys(PRESET_CONTROL_KEYS)
    controls["primary_classifier"] = "classifier_predictions/m2"  # launched with .../m1
    fit = fit_settings_from_controls({})
    kpi = {"cards": {"plate": ["objects"]}, "settings": {}}
    embed_ids = [{"type": "dv-embed-config", "panel": "panel-e"}]
    args = [
        *(0, 1, FilterState().to_store(), [VOL], {"mode": "plate"}, None),
        [{"id": "panel-chart", "type": "chart"}, {"id": "panel-e", "type": "embedding"}],
        *([], None, None, [], [], [], [], [], None, None, [], []),
        *controls.values(),
        *(fit, kpi, [{"method": "tsne"}], embed_ids),
    ]
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    fn = _callback_with_input("dv-export-snapshot-zip")
    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": "dv-export-snapshot-zip.n_clicks"}]))
    try:
        added, *_ = fn(*args)
    finally:
        context_value.reset(token)
    job = _wait(EXPORT_JOBS, _apply([], added)[0])
    assert job.state == "done", job.detail
    assert provenance["classifier run"] == "classifier_predictions/m2"
    with zipfile.ZipFile(job.path) as zf:
        config = json.loads(zf.read("view_config.json"))
    assert config[FIT_SETTINGS_KEY] == fit and config[KPI_VIEW_KEY] == kpi
    item = next(i for i in config["layout"] if i["i"] == "panel-e")
    assert item["embedding"]["method"] == "tsne"


# ---------------------------------------------------------------- regressions (fail before this change)
@pytest.mark.unit
@_dash
def test_outlier_export_downloads_the_written_csv(tmp_path):
    from tests.test_ui.test_dashboard_split import _store

    _build(_store(tmp_path), tmp_path)
    export = _registered_callback("dv-export-outliers-status.children")
    out = export(1, FilterState(scenes=("S0",)).to_store(), 1.2, "above", 1)
    status, download = out[0], out[1]
    assert status.startswith("Wrote ") and download["filename"].startswith("qc_outlier_rows_")


@pytest.mark.unit
@_dash
def test_outlier_export_zips_both_files(tmp_path):
    from tests.test_ui.test_dashboard_split import _store

    _build(_store(tmp_path), tmp_path)
    export = _registered_callback("dv-export-outliers-status.children")
    out = export(1, FilterState(scenes=("S0",)).to_store(), 1.2, "above", 5)
    assert out[1]["filename"].startswith("qc_outliers_") and out[1]["filename"].endswith(".zip")
    with zipfile.ZipFile(next((tmp_path / "visualizations" / "exports").glob("qc_outliers_*.zip"))) as zf:
        assert sorted(n.split("_2")[0] for n in zf.namelist()) == ["qc_outlier_rows", "qc_short_tracks"]


@pytest.mark.unit
@_dash
@pytest.mark.parametrize("min_track_length", [1, 5])  # the outlier CSV alone, then the zip of both
def test_outlier_export_over_the_download_guard_stays_in_the_folder(tmp_path, monkeypatch, min_track_length):
    """W2-68: the outlier export sent its CSV or zip whatever its size.

    The chart and MP4 exports check the browser-download guard before ``dcc.send_file``
    (which holds the whole file base64-encoded in memory); a large project's outlier
    rows went to the browser regardless.
    """
    from dash import no_update

    from bfs2.ui.dashboard import export_callbacks
    from tests.test_ui.test_dashboard_split import _store

    sizes: list[int] = []
    monkeypatch.setattr(export_callbacks, "download_allowed", lambda n: sizes.append(n) or False)
    _build(_store(tmp_path), tmp_path)
    export = _registered_callback("dv-export-outliers-status.children")
    status, download, _hide, title, _children, color = export(
        1, FilterState(scenes=("S0",)).to_store(), 1.2, "above", min_track_length
    )
    assert download is no_update and title == "QC outliers saved" and color == "yellow"
    assert status.startswith("Wrote ") and status.endswith("(too large to download; open it from that folder)")
    exports = tmp_path / "visualizations" / "exports"
    sent = next(exports.glob("qc_outliers_*.zip")) if min_track_length > 1 else next(exports.glob("qc_outlier_rows_*"))
    assert sizes == [sent.stat().st_size]


@pytest.mark.unit
@_dash
def test_figure_export_reports_a_missing_image_backend_instead_of_raising(tmp_path, monkeypatch):
    from dash import no_update

    from bfs2.analytics.figure_export import FigureExportUnavailable
    from bfs2.ui.dashboard import export_callbacks

    def unavailable(*_a, **_k):
        raise FigureExportUnavailable("PNG export needs Google Chrome. HTML export works without it.")

    monkeypatch.setattr(export_callbacks, "export_figure_image", unavailable)
    _build(_make_store(tmp_path), tmp_path)
    export = _registered_callback("dv-download.data", "dv-export-status.children")
    from tests.test_ui.test_dashboard_app import _call_with_trigger

    out = _call_with_trigger(
        export,
        "dv-export-png-btn.n_clicks",
        _h=0,
        _p=1,
        _s=0,
        figure={"data": [], "layout": {}},
        filter_data=FilterState(scenes=("S0",)).to_store(),
        chart_type="scatter",
        y=["volume"],
    )
    assert out[0] is no_update and "Google Chrome" in out[1]


@pytest.mark.unit
@_dash
def test_chart_html_export_names_the_project_scene_chart_and_feature(tmp_path):
    pytest.importorskip("plotly")
    from tests.test_ui.test_dashboard_app import _call_with_trigger

    _build(_make_store(tmp_path), tmp_path)
    export = _registered_callback("dv-download.data", "dv-export-status.children")
    out = _call_with_trigger(
        export,
        "dv-export-btn.n_clicks",
        _h=1,
        _p=0,
        _s=0,
        figure={"data": [], "layout": {}},
        filter_data=FilterState(scenes=("S0",)).to_store(),
        chart_type="box",
        y=["volume"],
    )
    assert out[0]["filename"].startswith(f"bfs_chart_{_token(tmp_path)}_S0_box_volume_")
    assert out[0]["filename"].endswith(".html")


@pytest.mark.unit
@_dash
def test_preset_export_without_a_pick_says_what_to_do(tmp_path):
    from dash import no_update

    _build(_make_store(tmp_path), tmp_path)
    export = _registered_callback("dv-config-download.data")
    out = export(1, None)
    assert out[0] is no_update and out[1] is False and "Select a saved view" in out[3]


@pytest.mark.unit
@_dash
def test_views_menu_holds_the_export_section_and_names_both_folders(tmp_path):
    from tests.test_ui.test_dashboard_app import _find_component

    app = _build(_make_store(tmp_path), tmp_path)
    for cid in (
        "dv-export-rows",
        "dv-export-summary",
        "dv-export-classes",
        "dv-export-snapshot-html",
        "dv-export-snapshot-zip",
        "dv-export-banner",
    ):
        assert _find_component(app.layout, cid) is not None, cid
    assert str(tmp_path / "visualizations" / "exports") in _find_component(app.layout, "dv-export-folder").children
    assert ".data_viewer" in _find_component(app.layout, "dv-preset-paths").children


# ---------------------------------------------------------------- export follow-ups (fail before this change)
def _write(path: Path) -> Path:
    path.write_bytes(b"x")
    return path


@pytest.mark.unit
def test_export_jobs_claim_a_free_name_and_release_it_when_the_job_ends(tmp_path):
    from bfs2.ui.dashboard.export_data_callbacks import ExportJobs

    jobs = ExportJobs()
    base = tmp_path / "bfs_objects_P_all-scenes_20261113_120000.csv"
    assert jobs.claim(base) == base
    held = jobs.claim(base)  # the first is still claimed
    assert held.name == "bfs_objects_P_all-scenes_20261113_120000-2.csv"

    def fail():
        raise OSError("disk full")

    jobs.start("Rows", lambda: (_write(base), "1 rows"), background=False, claimed=base)
    jobs.start("Rows", fail, background=False, claimed=held)
    # base now exists on disk; the failed job's name is free again.
    assert jobs.claim(base) == held


@pytest.mark.unit
@_dash
def test_two_data_exports_in_one_second_write_their_own_files(tmp_path, monkeypatch):
    # REV-15: a double click starts two exports whose names carry the same one-second
    # timestamp. They shared one file and one .partial, so one job could fail on, or
    # rename over, the other's.
    import threading

    from bfs2.analytics.figure_export import export_basename
    from bfs2.analytics.store_filters import FilterSpec
    from bfs2.ui.dashboard import export_data_callbacks as mod

    monkeypatch.setattr(mod, "export_basename", lambda kind, **kw: export_basename(kind, ts="20261113_120000", **kw))
    gate = threading.Event()
    real = mod.export_filtered

    def held(*args, **kwargs):
        gate.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(mod, "export_filtered", held)
    vctx = _vctx(_plate_store(tmp_path), tmp_path)
    jobs = mod.ExportJobs()
    first = mod.start_data_export(vctx, "rows", FilterSpec(classes=("G1",)), jobs=jobs)
    second = mod.start_data_export(vctx, "rows", FilterSpec(classes=("M",)), jobs=jobs)  # while the first runs
    gate.set()
    a, b = _wait(jobs, first), _wait(jobs, second)
    # The first two files now exist, so a third export in the same second takes the next name.
    c = jobs.get(mod.start_data_export(vctx, "rows", FilterSpec(), jobs=jobs, background=False))
    assert [j.state for j in (a, b, c)] == ["done"] * 3, [j.error for j in (a, b, c)]
    stem = f"bfs_objects_{_token(tmp_path)}_all-scenes_20261113_120000"
    assert [Path(j.path).name for j in (a, b, c)] == [f"{stem}.csv", f"{stem}-2.csv", f"{stem}-3.csv"]
    assert set(pd.read_csv(a.path)["predicted_class"]) == {"G1"}
    assert set(pd.read_csv(b.path)["predicted_class"]) == {"M"}
    assert not list(Path(a.path).parent.glob("*.partial"))


@pytest.mark.unit
@_dash
def test_mp4_poll_reports_a_movie_deleted_before_its_download(tmp_path):
    # REV-17: the poll stat()ed the finished movie and raised when it was moved or
    # deleted before the next tick; it reports a failed export instead.
    from dash import no_update

    from bfs2.ui.dashboard.export_callbacks import mp4_status_path, write_mp4_status

    _build(_make_store(tmp_path), tmp_path)
    poll = _registered_callback("dv-download-mp4.data")
    gone = tmp_path / "visualizations" / "S0_track100_volume.mp4"
    write_mp4_status(mp4_status_path(str(tmp_path), "s"), {"state": "done", "path": str(gone), "track_id": 100})
    download, message, stop = poll(1)
    assert download is no_update and stop is True
    assert message.startswith("MP4 export failed: S0_track100_volume.mp4 is no longer in")
    assert "export it again" in message


@pytest.mark.unit
def test_outlier_export_stamp_skips_a_stamp_an_earlier_export_wrote(tmp_path):
    from bfs2.ui.dashboard.export_callbacks import outlier_export_stamp

    assert outlier_export_stamp(tmp_path, "20261113_120000") == "20261113_120000"
    (tmp_path / "qc_outlier_rows_20261113_120000.csv").write_text("a\n", encoding="utf-8")
    assert outlier_export_stamp(tmp_path, "20261113_120000") == "20261113_120000-2"
    (tmp_path / "qc_short_tracks_20261113_120000-2.csv").write_text("a\n", encoding="utf-8")
    assert outlier_export_stamp(tmp_path, "20261113_120000") == "20261113_120000-3"


@pytest.mark.unit
@_dash
def test_two_outlier_exports_in_one_second_keep_their_own_files(tmp_path, monkeypatch):
    # A double click wrote both exports' CSVs and zip under one by-the-second name.
    from tests.test_ui.test_dashboard_split import _store

    monkeypatch.setattr(time, "strftime", lambda _fmt, *_a: "20261113_120000")
    _build(_store(tmp_path), tmp_path)
    export = _registered_callback("dv-export-outliers-status.children")
    state = FilterState(scenes=("S0",)).to_store()
    first, second = (export(n, state, 1.2, "above", 5)[1]["filename"] for n in (1, 2))
    assert (first, second) == ("qc_outliers_20261113_120000.zip", "qc_outliers_20261113_120000-2.zip")
    assert len(list((tmp_path / "visualizations" / "exports").glob("qc_*.csv"))) == 4


@pytest.mark.unit
@_dash
def test_concurrent_outlier_exports_each_send_a_whole_zip(tmp_path):
    # Two clicks served at once wrote one zip over the other: about one download in
    # five was a corrupt zip on Windows.
    import base64
    import io
    import threading

    from bfs2.ui.dashboard.launch import _StoreProxy
    from tests.test_ui.test_dashboard_split import _store

    _build(_StoreProxy(_store(tmp_path)), tmp_path)
    export = _registered_callback("dv-export-outliers-status.children")
    state = FilterState(scenes=("S0",)).to_store()
    downloads: list = []

    def click():
        downloads.append(export(1, state, 1.2, "above", 5)[1])

    for _ in range(10):
        threads = [threading.Thread(target=click) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert len(downloads) == 20
    for data in downloads:
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(data["content"]))) as zf:
            assert zf.testzip() is None and len(zf.namelist()) == 2
    assert len({d["filename"] for d in downloads}) == 20


def _wait_mp4_idle(mod, status_path: Path, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while status_path in mod._MP4_RUNNING:
        assert time.time() < deadline, "the MP4 export job did not finish"
        time.sleep(0.05)


@pytest.mark.unit
@_dash
def test_a_second_mp4_click_while_one_runs_starts_no_second_export(tmp_path, monkeypatch):
    # A double click started two jobs rendering the same movie file and writing one
    # status file, so the poll could send a movie the other job was still writing.
    import threading

    from bfs2.ui.dashboard import export_callbacks as mod

    gate = threading.Event()
    calls: list[int] = []

    def slow(store, cfg, scene, track_id, feature, color_by, on_progress=None, fps=7):
        calls.append(track_id)
        gate.wait(10)
        return _write(tmp_path / "m.mp4")

    monkeypatch.setattr(mod, "_export_track_movie", slow)
    _build(_make_store(tmp_path), tmp_path)
    start = _callback_with_input("dv-mp4-btn")
    args = {
        "filter_data": FilterState(scenes=("S0",)).to_store(),
        "feature": ["volume"],
        "color_by": None,
        "tracks": [100],
        "fps": 7,
    }
    status_path = mod.mp4_status_path(str(tmp_path), "s")
    assert start(1, **args) == ("Exporting MP4… preparing", False)
    message, polling = start(2, **args)
    assert polling is False and message.startswith("An MP4 export is already running")
    gate.set()
    _wait_mp4_idle(mod, status_path)
    assert calls == [100] and mod.read_mp4_status(status_path)["state"] == "done"
    # Once it has finished, the next click exports again.
    assert start(3, **args) == ("Exporting MP4… preparing", False)
    _wait_mp4_idle(mod, status_path)
    assert calls == [100, 100]


class _ComparisonStore:
    """What the MP4 export reads of a two-project MultiProjectDataStore."""

    def __init__(self, a: Path, b: Path) -> None:
        from bfs2.analytics.workspace import ProjectEntry

        self.entries = (ProjectEntry(root=a, dataset_id="A"), ProjectEntry(root=b, dataset_id="B"))
        self.queried: list = []

    def datasets(self):
        return ["A", "B"]

    def dataset_labels(self):
        return {"A": "A", "B": "B"}

    def all_columns(self):
        return ["volume"]

    def get_track_timeseries(self, track_ids, columns, scene=None, spec=None):
        self.queried.append(scene)
        return pd.DataFrame()


def _two_projects(tmp_path: Path) -> tuple[Path, Path, DashboardConfig]:
    a, b = tmp_path / "A", tmp_path / "B"
    for root in (a, b):
        (root / "raw").mkdir(parents=True)
        (root / "tracked").mkdir()
    cfg = DashboardConfig(
        project_root=str(a), session_id="s", image_dirs=[str(a / "raw")], mask_dirs=[str(a / "tracked")]
    )
    return a, b, cfg


@pytest.mark.unit
def test_mp4_export_reads_the_composite_scenes_own_project(tmp_path, monkeypatch):
    # REV-16: in a comparison the MP4 read '<project>::<scene>' against the launch
    # config's (the first project's) image and mask folders. It now routes like the
    # napari push: the scene's project's folders and scene key, the composite query.
    import bfs2.visualization.track_movie as movie_mod
    from bfs2.ui.dashboard import export_callbacks as mod

    captured: dict = {}

    def fake_export(store, **kwargs):
        # export_track_movie's own store calls: the column list and the track query.
        captured.update(kwargs, columns=store.all_columns())
        store.get_track_timeseries([5], ["volume"], scene=kwargs["scene"])
        return Path(kwargs["output_path"])

    monkeypatch.setattr(movie_mod, "export_track_movie", fake_export)
    monkeypatch.setattr(mod, "_resolve_scene_folder", lambda folder, scene, _src: f"Position_{scene}")
    a, b, cfg = _two_projects(tmp_path)
    store = _ComparisonStore(a, b)
    mod._export_track_movie(store, cfg, "B::S0", 5, "volume", None)
    assert captured["raw_dir"] == (b / "raw").as_posix() and captured["mask_dir"] == (b / "tracked").as_posix()
    assert captured["scene"] == "Position_S0" and store.queried == ["B::S0"] and captured["columns"] == ["volume"]
    assert Path(captured["output_path"]) == a / "visualizations" / "B_S0_track5_volume.mp4"


@pytest.mark.unit
def test_mp4_export_refuses_a_scene_of_no_compared_project(tmp_path, monkeypatch):
    import bfs2.visualization.track_movie as movie_mod
    from bfs2.ui.dashboard import export_callbacks as mod

    def rendered(*_a, **_k):
        pytest.fail("a movie was rendered for a scene of no compared project")

    monkeypatch.setattr(movie_mod, "export_track_movie", rendered)
    a, b, cfg = _two_projects(tmp_path)
    for scene in ("Nope::S0", "S0"):
        with pytest.raises(ValueError, match="names no project of this comparison"):
            mod._export_track_movie(_ComparisonStore(a, b), cfg, scene, 5, "volume", None)
    status_path = mod.mp4_status_path(str(a), "s")
    mod.run_mp4_export_job(status_path, _ComparisonStore(a, b), cfg, "Nope::S0", 5, "volume", None)
    status = mod.read_mp4_status(status_path)
    assert status["state"] == "error" and "scene picker" in status["error"]


@pytest.mark.unit
def test_mp4_export_of_one_project_keeps_its_bare_scene_key(tmp_path, monkeypatch):
    import bfs2.visualization.track_movie as movie_mod
    from bfs2.ui.dashboard import export_callbacks as mod

    captured: dict = {}
    store = object()

    def fake_export(store_arg, **kwargs):
        captured.update(kwargs, store=store_arg)
        return Path(kwargs["output_path"])

    monkeypatch.setattr(movie_mod, "export_track_movie", fake_export)
    monkeypatch.setattr(mod, "_resolve_scene_folder", lambda folder, scene, _src: f"Position_{scene}")
    a, _b, cfg = _two_projects(tmp_path)
    mod._export_track_movie(store, cfg, "S0", 5, "volume", None)
    assert captured["store"] is store and captured["scene"] == "Position_S0"
    assert captured["raw_dir"] == str(a / "raw") and captured["mask_dir"] == str(a / "tracked")
    assert Path(captured["output_path"]).name == "A_S0_track5_volume.mp4"
