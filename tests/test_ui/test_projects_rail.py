"""The multi-project viewer wiring (P3-11): Projects section, composite scenes, Dataset colour, napari routing."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from bfs2.analytics.multi_store import MultiProjectDataStore
from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.analytics.workspace import ProjectEntry, project_entries
from bfs2.ui.dashboard import projects_rail
from bfs2.ui.dashboard.context import DashboardConfig
from bfs2.ui.dashboard.filter_spec_builder import make_filter_spec_fn, narrowed_datasets
from bfs2.ui.dashboard.filter_state import FilterState
from bfs2.ui.dashboard.modes import ALL_SCENES
from bfs2.ui.dashboard.projects_rail import (
    DATASET_COLOR_COLUMN,
    dataset_options,
    default_color,
    default_datasets,
    is_multi_project,
    napari_pusher,
    project_napari_config,
    rebase_dirs,
    scene_after_dataset_change,
    scene_labels,
    store_generation,
    with_dataset_colour,
)

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
needs_dash = pytest.mark.skipif(
    not all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS), reason="dash/dmc not installed"
)
pytestmark = pytest.mark.unit

CHAIN = "BROffsetCorrected_Crop"


def _project(root: Path, offset: float, scenes=("S0", "S1", "S2", "S10"), n: int = 3) -> Path:
    fdir = root / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "scene_id": f"plate_{s}",
            "timepoint": 0,
            "object_id": i,
            f"gpu_int_mean_C0_nuclei_{CHAIN}": offset + i,
            f"gpu_volume_um3_C0_nuclei_{CHAIN}": 100.0 + i,
        }
        for s in scenes
        for i in range(1, n + 1)
    ]
    pd.DataFrame(rows).to_parquet(fdir / f"{CHAIN}_features.parquet", index=False)
    return root


@pytest.fixture
def two(tmp_path) -> tuple[MultiProjectDataStore, Path, Path]:
    a = _project(tmp_path / "Laser_3.15", 10.0)
    b = _project(tmp_path / "Laser_25", 50.0, scenes=("S0", "S1"))
    store = MultiProjectDataStore(project_entries([a, b]))
    yield store, a, b
    store.close()


def _single(tmp_path) -> TrackDataStore:
    return TrackDataStore(discover_sources(_project(tmp_path / "solo", 10.0)), use_cache=False)


# ------------------------------------------------------------------ pure helpers
def test_dataset_options_and_defaults_list_every_project_in_order(two):
    store, _a, _b = two
    assert is_multi_project(store)
    assert dataset_options(store) == [
        {"value": "Laser_3.15", "label": "3.15"},
        {"value": "Laser_25", "label": "25"},
    ]
    assert default_datasets(store) == ["Laser_3.15", "Laser_25"]
    assert default_color(store, "predicted_class") == DATASET_COLOR_COLUMN


def test_a_single_project_store_gets_no_projects_selector(tmp_path):
    store = _single(tmp_path)
    try:
        assert not is_multi_project(store)
        assert dataset_options(store) == [] and default_datasets(store) == []
        assert default_color(store, "predicted_class") == "predicted_class"
        assert scene_labels(store) == {}
        assert store_generation(store) == 0
    finally:
        store.close()


def test_composite_scenes_are_labelled_with_the_project_name(two):
    store, _a, _b = two
    assert store.scenes()[:4] == ["Laser_3.15::S0", "Laser_3.15::S1", "Laser_3.15::S2", "Laser_3.15::S10"]
    labels = scene_labels(store)
    assert labels["Laser_3.15::S10"] == "3.15 :: S10" and labels["Laser_25::S0"] == "25 :: S0"


def test_scene_after_dataset_change_resets_only_a_scene_whose_project_was_dropped():
    values = [ALL_SCENES, "A::S0", "A::S1", "B::S0"]
    assert scene_after_dataset_change("A::S1", values, ["A", "B"]) is None
    assert scene_after_dataset_change("A::S1", values, ["B"]) == ALL_SCENES
    assert scene_after_dataset_change("A::S1", values[1:], ["B"]) == "B::S0"
    # Nothing ticked shows every project; a plain scene or All scenes never moves.
    assert scene_after_dataset_change("A::S1", values, []) is None
    assert scene_after_dataset_change(ALL_SCENES, values, ["B"]) is None
    assert scene_after_dataset_change("S0", values, ["B"]) is None
    assert scene_after_dataset_change("A::S1", ["A::S0"], ["C"]) is None


def test_narrowed_datasets_is_no_clause_when_every_or_no_project_is_ticked():
    assert narrowed_datasets(["A", "B"], ["A", "B"]) == ()
    assert narrowed_datasets([], ["A", "B"]) == ()
    assert narrowed_datasets(None, ["A", "B"]) == ()
    assert narrowed_datasets(["B", "B"], ["A", "B"]) == ("B",)
    assert narrowed_datasets(["A"], []) == ("A",)


def test_filter_state_datasets_reach_the_filter_spec_and_narrow_the_rows(two):
    store, _a, _b = two
    spec_fn = make_filter_spec_fn(store, has_confidence=False, size_col=None)
    state = FilterState.from_controls(datasets=["Laser_25"])
    assert state.datasets == ("Laser_25",)
    assert FilterState.from_store(state.to_store()) == state
    spec = state.to_filter_spec(spec_fn)
    assert spec.datasets == ("Laser_25",)
    rows = store.get_object_rows(["dataset_id"], spec=spec, limit=1000)
    assert set(rows["dataset_id"]) == {"Laser_25"} and len(rows) == 6
    # Every project ticked builds the unfiltered spec.
    every = FilterState.from_controls(datasets=default_datasets(store)).to_filter_spec(spec_fn)
    assert every.datasets == () and len(store.get_object_rows(["dataset_id"], spec=every, limit=1000)) == 18


def test_with_dataset_colour_opens_a_comparison_on_the_dataset(two, tmp_path):
    store, _a, _b = two
    config = {"mode": "plate", "filters": {"chart_type": "box", "color_by": "(none)"}, "layout": []}
    coloured = with_dataset_colour(config, store)
    assert coloured["filters"] == {"chart_type": "box", "color_by": DATASET_COLOR_COLUMN}
    assert config["filters"]["color_by"] == "(none)"  # the mode default itself is not changed
    single = _single(tmp_path)
    try:
        assert with_dataset_colour(config, single) is config
    finally:
        single.close()


@pytest.mark.parametrize("chart_type", ["histogram", "box", "violin"])
def test_distribution_charts_carry_the_dataset_colour(two, chart_type):
    # Their frame held only predicted_class/track_id/scene_key, so the figure dropped
    # any other colour ("Color by 'dataset_name' is not available for histogram charts").
    from bfs2.analytics.track_plots import build_figure
    from bfs2.ui.dashboard.chart_spec import build_chart_spec, query_for_spec

    store, _a, _b = two
    y = "gpu_int_mean_C0_nuclei"
    spec = build_chart_spec(chart_type, "scene_key", [y], DATASET_COLOR_COLUMN, None)
    frame = query_for_spec(store, spec, None, None)
    assert DATASET_COLOR_COLUMN in frame.columns and "scene_key" in frame.columns
    fig = build_figure(frame, spec)
    assert {t.name for t in fig.data} == {"3.15", "25"}
    # "(none)" adds nothing.
    plain = build_chart_spec(chart_type, "scene_key", [y], "(none)", None)
    assert DATASET_COLOR_COLUMN not in query_for_spec(store, plain, None, None).columns


def test_rebase_dirs_moves_relative_and_in_project_dirs_onto_the_target(tmp_path):
    a, b = tmp_path / "A", tmp_path / "B"
    for root in (a, b):
        (root / "segmented" / "Crop").mkdir(parents=True)
    (a / "preprocessed").mkdir()
    dirs = [str(a / "segmented" / "Crop"), "segmented/Crop", str(a / "preprocessed"), str(tmp_path / "elsewhere")]
    assert rebase_dirs(dirs, [a, b], b) == [(b / "segmented" / "Crop").as_posix()]


def test_project_napari_config_uses_the_project_and_its_own_session(tmp_path):
    a, b = tmp_path / "A", tmp_path / "B"
    (b / "tracked").mkdir(parents=True)
    cfg = DashboardConfig(
        project_root=str(tmp_path / "home"),
        session_id="sess",
        mask_dirs=[str(a / "tracked")],
        image_dirs=["missing"],
    )
    entry = ProjectEntry(root=b, dataset_id="B", source_type="zarr")
    pcfg = project_napari_config(cfg, entry, 1, [a, b])
    assert pcfg.project_root == b.as_posix() and pcfg.session_id == "sess-p1"
    assert pcfg.mask_dirs == [(b / "tracked").as_posix()] and pcfg.image_dirs == []
    assert pcfg.source_type == "zarr"
    named = ProjectEntry(root=b, dataset_id="B", image_dirs=("X:/raw",), mask_dirs=("X:/masks",))
    assert project_napari_config(cfg, named, 1, [a, b]).image_dirs == ["X:/raw"]


def test_napari_pusher_binds_one_project_and_routes_a_comparison(two, tmp_path):
    store, a, b = two
    calls: list[tuple] = []

    def push(cfg, scene, track_ids, *args, **kwargs):
        calls.append((cfg, scene, track_ids, kwargs))

    cfg = DashboardConfig(project_root=str(tmp_path / "home"), session_id="s")
    single = _single(tmp_path)
    try:
        bound = napari_pusher(cfg, single, push)
        assert bound.func is push and bound.args == (cfg,)
    finally:
        single.close()
    route = napari_pusher(cfg, store, push)
    route("Laser_25::S1", [3], timepoint=0, zoom=True)
    route("Laser_25::S0", [4])
    route(ALL_SCENES, [1])  # no project to open: dropped
    route("Nope::S0", [1])
    assert [(c[1], c[2]) for c in calls] == [("S1", [3]), ("S0", [4])]
    assert calls[0][0].project_root == b.as_posix() and calls[0][0].session_id == "s-p1"
    assert calls[0][3] == {"timepoint": 0, "zoom": True}
    # One config per project for the viewer's life (napari's launch guard lives on it).
    assert calls[0][0] is calls[1][0]


# ------------------------------------------------------------------ the app
def _layout_by_id(node, out=None):
    from dash.development.base_component import Component

    out = {} if out is None else out
    if isinstance(node, (list, tuple)):
        for child in node:
            _layout_by_id(child, out)
        return out
    if not isinstance(node, Component):
        return out
    cid = getattr(node, "id", None)
    if cid is not None:
        out[json.dumps(cid, sort_keys=True) if isinstance(cid, dict) else cid] = node
    for prop in node._prop_names:
        value = getattr(node, prop, None)
        if isinstance(value, (Component, list, tuple)):
            _layout_by_id(value, out)
    return out


@needs_dash
def test_a_multi_project_viewer_shows_projects_composite_scenes_and_the_dataset_colour(two, tmp_path):
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.launch import _StoreProxy
    from bfs2.ui.dashboard.rail import DV_RAIL_SECTION

    store, a, b = two
    cfg = DashboardConfig(project_root=str(tmp_path / "home"), session_id="s", project_roots=[str(a), str(b)])
    ids = _layout_by_id(build_dash_app(_StoreProxy(store), cfg).layout)
    datasets = ids[projects_rail.DATASETS_ID]
    assert [o["value"] for o in datasets.data] == ["Laser_3.15", "Laser_25"]
    assert datasets.value == ["Laser_3.15", "Laser_25"]
    assert ids[json.dumps({"key": "projects", "type": DV_RAIL_SECTION}, sort_keys=True)].style == {}
    scene_opts = ids["dv-scene"].data
    assert {"label": "3.15 :: S10", "value": "Laser_3.15::S10"} in scene_opts
    color = ids["dv-color"]
    assert color.data[1] == {"label": "Dataset", "value": DATASET_COLOR_COLUMN}
    assert ids[projects_rail.STORE_GEN_ID].data == 0
    assert ids["bq-open"] is not None and ids["bq-drawer"] is not None


@needs_dash
def test_a_single_project_viewer_parks_the_projects_section(tmp_path):
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.rail import DV_RAIL_SECTION

    store = _single(tmp_path)
    try:
        ids = _layout_by_id(build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s")).layout)
    finally:
        store.close()
    assert ids[projects_rail.DATASETS_ID].data == [] and ids[projects_rail.DATASETS_ID].value == []
    assert ids[json.dumps({"key": "projects", "type": DV_RAIL_SECTION}, sort_keys=True)].style == {"display": "none"}
    assert all(o["label"] != "Dataset" for o in ids["dv-color"].data)


@needs_dash
def test_projects_callbacks_reset_a_dropped_scene_and_follow_a_store_swap(two, tmp_path):
    from dash import no_update
    from dash._callback import GLOBAL_CALLBACK_MAP

    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.launch import _StoreProxy

    store, a, b = two
    proxy = _StoreProxy(store)
    build_dash_app(proxy, DashboardConfig(project_root=str(tmp_path / "home"), session_id="s"))
    follow = next(
        v["callback"].__wrapped__
        for k, v in GLOBAL_CALLBACK_MAP.items()
        if k.startswith("dv-scene.value@") and [d["id"] for d in v["inputs"]] == [projects_rail.DATASETS_ID]
    )
    options = [{"value": ALL_SCENES}, {"value": "Laser_3.15::S0"}, {"value": "Laser_25::S0"}]
    assert follow(["Laser_25"], "Laser_3.15::S0", options) == ALL_SCENES
    assert follow(["Laser_25"], "Laser_25::S0", options) is no_update

    refresh = next(
        v["callback"].__wrapped__
        for k, v in GLOBAL_CALLBACK_MAP.items()
        if projects_rail.STORE_GEN_ID in k and [d["id"] for d in v["inputs"]] == ["dv-heartbeat"]
    )
    # The column pickers and the filter state, which the refresh resets where the new store dropped a column.
    states = (None,) * 6
    assert refresh(1, 0, 4, *states) == (no_update,) * 13
    proxy.swap(MultiProjectDataStore(project_entries([b, a])))
    data, value, generation, rev, *resets = refresh(2, 0, 4, *states)
    assert [o["value"] for o in data] == value == ["Laser_25", "Laser_3.15"]
    assert (generation, rev) == (1, 5)
    assert resets == [no_update] * 9


@needs_dash
def test_the_napari_button_pushes_through_the_routed_pusher(two, tmp_path, monkeypatch):
    from dash._callback import GLOBAL_CALLBACK_MAP

    from bfs2.ui.dashboard import app as app_module

    store, a, b = two
    pushed: list[tuple] = []
    monkeypatch.setattr(
        app_module.projects_rail, "napari_pusher", lambda cfg, s, push: lambda *a, **k: pushed.append((a, k))
    )
    app_module.build_dash_app(store, DashboardConfig(project_root=str(tmp_path / "home"), session_id="s"))
    from bfs2.ui.dashboard.filter_state import FilterState

    key = next(k for k in GLOBAL_CALLBACK_MAP if k.startswith("..dv-napari-btn.n_clicks..."))
    send = GLOBAL_CALLBACK_MAP[key]["callback"].__wrapped__
    # The button reads the scene from the filter state (C5).
    assert send(1, None, FilterState.from_controls(scene="Laser_25::S1").to_store())[0] == 0
    assert pushed == [(("Laser_25::S1", []), {})]


def _chart_point(store, project: str, scene: str):
    """A main-chart point of ``project``'s ``scene`` under All scenes, as the browser's clickData sends it."""
    import plotly.io as pio

    from bfs2.analytics.track_plots import ChartSpec
    from bfs2.ui.dashboard.chart_spec import chart_figure

    # The comparison store strips the chain suffix, so the columns align across projects.
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="gpu_volume_um3_C0_nuclei")
    fig, _df, _agg = chart_figure(store, spec, ALL_SCENES, None)
    rows = [row for trace in json.loads(pio.to_json(fig))["data"] for row in trace.get("customdata") or []]
    row = next(r for r in rows if r[4] == f"{project}::{scene}")
    return {"points": [{"customdata": row, "curveNumber": 0, "pointNumber": 0}]}, row


def _callback(output_part: str, input_key: str):
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key in reversed(list(GLOBAL_CALLBACK_MAP)):
        entry = GLOBAL_CALLBACK_MAP[key]
        if output_part in key and input_key in [f"{d['id']}.{d['property']}" for d in entry["inputs"]]:
            return entry["callback"].__wrapped__
    raise LookupError(f"no callback writes {output_part} from {input_key}")


@needs_dash
def test_a_comparison_routes_a_double_click_and_show_in_napari_to_the_points_project(two, tmp_path, monkeypatch):
    # Regression: with All scenes selected there is no composite scene, so the router dropped
    # every double-click push and the embedding's "Show in napari" (it passed a plain S0).
    from bfs2.ui.dashboard import app as app_module
    from bfs2.ui.dashboard import embedding_panel as ep
    from bfs2.ui.dashboard.context import PRIMARY_CHART_PANEL_ID

    store, a, b = two
    pushed: list[tuple] = []
    monkeypatch.setattr(
        app_module, "_push_to_napari", lambda cfg, scene, tracks, **kw: pushed.append((cfg, scene, tracks, kw))
    )
    app = app_module.build_dash_app(store, DashboardConfig(project_root=str(tmp_path / "home"), session_id="s"))
    click, row = _chart_point(store, "Laser_25", "S1")
    dblclick = _callback("dv-napari-dblclick-sink.data", "dv-napari-dblclick.data")
    all_scenes = FilterState.from_controls(scene=ALL_SCENES).to_store()
    dblclick({"panel": PRIMARY_CHART_PANEL_ID, "n": 1}, click, "timepoint", [], [], all_scenes)
    assert len(pushed) == 1
    cfg, scene, tracks, kwargs = pushed[0]
    assert (cfg.project_root, cfg.session_id) == (b.as_posix(), "s-p1")
    assert (scene, tracks) == ("S1", [])
    assert kwargs == {"timepoint": 0, "zoom": True, "select_cell": True, "object_id": row[5]}

    focus = ep.focus_payload("p1", {"dataset_id": "Laser_3.15", "scene_key": "S2", "timepoint": 0, "object_id": 3})
    status = app._bfs_embedding_runtime.push_focus(focus)
    cfg, scene, tracks, kwargs = pushed[1]
    assert (cfg.project_root, scene, tracks, kwargs["object_id"]) == (a.as_posix(), "S2", [], 3)
    assert status == "Sent to napari: Laser_3.15::S2 · t 0 · object 3"


def test_a_comparison_chart_point_names_its_projects_scene_and_selects_only_its_objects(two):
    # The scene slot of a comparison's customdata is composite, so a box selection keeps
    # the objects of THAT project (a plain S1 key matched S1 of every project).
    from bfs2.analytics.store_filters import FilterSpec
    from bfs2.ui.dashboard import selection as sel

    store, _a, _b = two
    _click, row = _chart_point(store, "Laser_25", "S1")
    keys = sel.selection_to_object_keys({"points": [{"customdata": row}], "range": {"x": [0, 1]}})
    assert keys == [["Laser_25::S1", 0, row[5]]]
    spec = FilterSpec(object_keys=tuple(tuple(k) for k in keys))
    rows = store.get_object_rows(["dataset_id", "scene_key"], spec=spec, limit=10)
    assert rows[["dataset_id", "scene_key", "object_id"]].values.tolist() == [["Laser_25", "S1", row[5]]]


def test_the_mode_default_view_of_a_comparison_is_coloured_by_dataset(two, tmp_path):
    from bfs2.ui.dashboard.app import build_viewer_context
    from bfs2.ui.dashboard.launch import _StoreProxy
    from bfs2.ui.dashboard.view_config import mode_default_view_config

    store, a, b = two
    vctx = build_viewer_context(_StoreProxy(store), DashboardConfig(project_root=str(tmp_path / "home")))
    assert vctx.default_color == DATASET_COLOR_COLUMN
    assert mode_default_view_config(vctx, "plate")["filters"]["color_by"] == DATASET_COLOR_COLUMN


def test_drawer_env_preselects_every_project_of_the_store(two):
    from bfs2.ui.dashboard.batch_qc_panel import default_cache_root, drawer_env

    store, a, b = two
    env = drawer_env(SimpleNamespace(store=store, cfg=SimpleNamespace(project_root="ignored")))
    assert env.current_roots == (a, b)
    assert env.cache_root == default_cache_root()
    assert not any(env.cache_root.is_relative_to(r) for r in (a, b))
