"""The Data Viewer's view-mode wiring (tracking / timelapse / plate / single x 2D | 3D).

Covers what connects the pure mode registry (``bfs2.ui.dashboard.modes``) to the
viewer: the dataset traits read from the store and the persisted mode choice
(``mode_state``, ``presets.viewer_settings``), the header (mode Select, mode
subtitle, the Views menu), the lineage parked hidden outside tracking, the
mode-aware chart-type and Add-panel menus, the axis resolver at the rail and at
render time, per-mode default views and the preset sanitizer, and ``--mode``.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.dataset_traits import DatasetTraits, SceneSummary
from bfs2.analytics.presets import (
    load_presets,
    load_viewer_settings,
    save_preset,
    save_viewer_settings,
    viewer_settings_path,
)
from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.ui.dashboard import launch
from bfs2.ui.dashboard.chart_callbacks import rail_axes_update
from bfs2.ui.dashboard.context import (
    NONE_OPTION,
    PRIMARY_CHART_PANEL_ID,
    PRIMARY_LINEAGE_PANEL_ID,
    DashboardConfig,
)
from bfs2.ui.dashboard.mode_state import (
    MODE_SETTING_KEY,
    addable_panel_types,
    choose_viewer_mode,
    lineage_allowed,
    mode_axis_context,
    mode_from_store,
    mode_select_value,
    mode_store_data,
    palette_item_props,
    resolve_viewer_mode,
)
from bfs2.ui.dashboard.modes import AUTO_MODE, MODE_SPECS, resolve_mode
from bfs2.ui.dashboard.panels import (
    PANEL_TYPES,
    axis_context,
    default_unified_panels,
    lineage_is_parked,
    merge_panels_with_primaries,
    panel_axis_seed,
)
from bfs2.ui.dashboard.view_config import (
    DEFAULT_PRESET_NAME,
    saved_default_view,
    serialize_view_config,
    strip_forced_lineage,
    visible_preset_names,
)

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

VOL = "gpu_volume_um3_C0"
AREA = "gpu_area_um2_C0"
FEAT = "gpu_int_mean_C0"
FEAT_B = "gpu_int_mean_C1"


# ------------------------------------------------------------------ fixtures
def _write_tracked(root: Path) -> None:
    """One scene, two timepoints, tracks 100/200: a tracking project."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            VOL: [10.0, 11.0, 20.0, 21.0],
            FEAT: [1.0, 2.0, 3.0, 4.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "track_id": [100, 100, 200, 200],
            "parent_id": [-1, -1, 100, 100],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)


def _write_plate(root: Path, *, size_col: str = VOL, classified: bool = True) -> None:
    """Three scenes at one timepoint, no tracking: a plate (3-D with a volume, 2-D with an area)."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    scenes = ["S0", "S0", "S1", "S1", "S2", "S2"]
    pd.DataFrame(
        {
            "scene_id": scenes,
            "timepoint": [0] * 6,
            "object_id": [1, 2, 1, 2, 1, 2],
            size_col: [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            FEAT: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            FEAT_B: [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        }
    ).to_parquet(feat / "features.parquet")
    if classified:
        cls = root / "classifier_predictions" / "m1"
        cls.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "scene_id": scenes,
                "timepoint": [0] * 6,
                "object_id": [1, 2, 1, 2, 1, 2],
                "predicted_class": ["G1", "M", "G1", "G1", "S", "M"],
                "confidence": [0.9, 0.8, 0.7, 0.95, 0.6, 0.5],
            }
        ).to_csv(cls / "predictions.csv", index=False)


def _tracked_store(root: Path) -> TrackDataStore:
    _write_tracked(root)
    return TrackDataStore(discover_sources(root))


def _plate_store(root: Path, **kw) -> TrackDataStore:
    _write_plate(root, **kw)
    return TrackDataStore(discover_sources(root))


def _traits(**overrides) -> DatasetTraits:
    base = {
        "n_objects": 6,
        "n_scenes": 3,
        "max_timepoints": 1,
        "tracked_scenes": 0,
        "n_tracks": 0,
        "has_lineage": False,
        "has_predictions": True,
        "has_confidence": True,
        "is_3d": True,
        "size_col": VOL,
        "well_col": None,
        "group_cols": ("scene_key",),
        "class_cols": ("predicted_class",),
    }
    base.update(overrides)
    return DatasetTraits(**base)


PLATE = _traits()
TRACKING = _traits(n_scenes=1, max_timepoints=2, tracked_scenes=1, n_tracks=2, has_lineage=True)
TIMELAPSE = _traits(n_scenes=1, max_timepoints=2)


def _build(store, root: Path, **cfg):
    from bfs2.ui.dashboard.app import build_dash_app

    return build_dash_app(store, DashboardConfig(project_root=str(root), session_id="s", **cfg))


def _callback_entry(*, output: str | None = None, input_id: str | None = None):
    """The server callback whose output key contains ``output`` or whose inputs include ``input_id``."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    for key, entry in GLOBAL_CALLBACK_MAP.items():
        if "callback" not in entry:
            continue
        if output is not None and output in key:
            return key, entry
        if input_id is not None and any(f"{i['id']}.{i['property']}" == input_id for i in entry["inputs"]):
            return key, entry
    raise LookupError(output or input_id)


def _outputs(key: str) -> list[str]:
    return [part.split("@")[0] for part in key.strip(".").split("...")]


def _call(fn, trigger: str, *args, **kwargs):
    """Call a callback closure with ``ctx.triggered`` set to ``trigger``, outside a request.

    With keyword arguments, every parameter the test does not name is ``None``.
    """
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    if kwargs:
        kwargs = {name: kwargs.get(name) for name in inspect.signature(fn).parameters}
    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": trigger, "value": 1}]))
    try:
        return fn(*args, **kwargs)
    finally:
        context_value.reset(token)


def _find(node, comp_id):
    """Depth-first search a layout for ``comp_id``, through children, grid items and component props."""
    from dash.development.base_component import Component

    if isinstance(node, (list, tuple)):
        for child in node:
            found = _find(child, comp_id)
            if found is not None:
                return found
        return None
    if not isinstance(node, Component):
        return None
    if getattr(node, "id", None) == comp_id:
        return node
    for prop in node._prop_names:
        value = getattr(node, prop, None)
        if isinstance(value, (Component, list, tuple)):
            found = _find(value, comp_id)
            if found is not None:
                return found
    return None


def _count_ids(node, comp_id, count=0) -> int:
    from dash.development.base_component import Component

    if isinstance(node, (list, tuple)):
        return sum(_count_ids(child, comp_id) for child in node) + count
    if not isinstance(node, Component):
        return count
    if getattr(node, "id", None) == comp_id:
        count += 1
    for prop in node._prop_names:
        value = getattr(node, prop, None)
        if isinstance(value, (Component, list, tuple)):
            count = _count_ids(value, comp_id, count)
    return count


def _layout_ids(node, out: set) -> set:
    from dash.development.base_component import Component

    if isinstance(node, (list, tuple)):
        for child in node:
            _layout_ids(child, out)
        return out
    if not isinstance(node, Component):
        return out
    cid = getattr(node, "id", None)
    if cid is not None:
        out.add(json.dumps(cid, sort_keys=True, separators=(",", ":")) if isinstance(cid, dict) else cid)
    for prop in node._prop_names:
        value = getattr(node, prop, None)
        if isinstance(value, (Component, list, tuple)):
            _layout_ids(value, out)
    return out


# ------------------------------------------------------------ viewer settings
@pytest.mark.unit
def test_viewer_settings_round_trip_and_tolerate_a_corrupt_file(tmp_path):
    assert load_viewer_settings(tmp_path) == {}
    path = save_viewer_settings(tmp_path, {"mode": "plate"})
    assert path == viewer_settings_path(tmp_path)
    assert load_viewer_settings(tmp_path) == {"mode": "plate"}
    assert b"\r\n" not in path.read_bytes()
    path.write_text("{not json", encoding="utf-8")
    assert load_viewer_settings(tmp_path) == {}
    path.write_text("[1, 2]", encoding="utf-8")
    assert load_viewer_settings(tmp_path) == {}


@pytest.mark.unit
def test_save_viewer_settings_deletes_the_file_when_empty(tmp_path):
    save_viewer_settings(tmp_path, {"mode": "single"})
    assert save_viewer_settings(tmp_path, {}) is None
    assert not viewer_settings_path(tmp_path).exists()
    assert save_viewer_settings(tmp_path, {}) is None  # deleting a missing file is fine


# ------------------------------------------------------------------ traits
@pytest.mark.unit
def test_store_traits_of_a_tracked_and_a_plate_store(tmp_path):
    # The traits the viewer resolves its mode from (store.dataset_traits(), store_queries).
    t = _tracked_store(tmp_path / "t").dataset_traits()
    assert (t.n_objects, t.n_scenes, t.max_timepoints, t.tracked_scenes, t.n_tracks) == (4, 1, 2, 1, 2)
    assert t.has_lineage and not t.has_predictions and t.is_3d and t.size_col == VOL
    p = _plate_store(tmp_path / "p").dataset_traits()
    assert (p.n_objects, p.n_scenes, p.max_timepoints, p.tracked_scenes) == (6, 3, 1, 0)
    assert p.has_predictions and p.has_confidence and p.class_cols == ("predicted_class",)
    assert p.group_cols[0] == "scene_key"
    f = _plate_store(tmp_path / "2d", size_col=AREA).dataset_traits()
    assert not f.is_3d and f.size_col == AREA


# --------------------------------------------------------------- mode choice
@pytest.mark.unit
def test_resolve_viewer_mode_cli_beats_the_saved_choice_beats_auto(tmp_path):
    assert resolve_viewer_mode("", str(tmp_path), PLATE).mode == "plate"
    save_viewer_settings(tmp_path, {MODE_SETTING_KEY: "single"})
    saved = resolve_viewer_mode("", str(tmp_path), PLATE)
    assert (saved.mode, saved.source) == ("single", "settings")
    assert resolve_viewer_mode("plate", str(tmp_path), PLATE).source == "cli"
    refused = resolve_viewer_mode("tracking", str(tmp_path), PLATE)
    assert refused.mode == "single" and "no tracking results" in refused.notices[0]


@pytest.mark.unit
def test_choose_viewer_mode_persists_and_auto_deletes_the_choice(tmp_path):
    root = str(tmp_path)
    chosen = choose_viewer_mode("single", root, PLATE)
    assert chosen.mode == "single" and load_viewer_settings(root) == {MODE_SETTING_KEY: "single"}
    auto = choose_viewer_mode(AUTO_MODE, root, PLATE)
    assert (auto.mode, auto.source) == ("plate", "auto")
    assert not viewer_settings_path(root).exists()


@pytest.mark.unit
def test_choose_viewer_mode_never_persists_a_mode_the_data_cannot_fill(tmp_path):
    save_viewer_settings(tmp_path, {"other": 1})
    refused = choose_viewer_mode("tracking", str(tmp_path), PLATE)
    assert refused.mode == "plate" and refused.notices
    assert load_viewer_settings(tmp_path) == {"other": 1}
    assert choose_viewer_mode("bogus", str(tmp_path), PLATE).mode == "plate"
    # Another key survives the mode choice.
    choose_viewer_mode("single", str(tmp_path), PLATE)
    assert load_viewer_settings(tmp_path) == {"other": 1, MODE_SETTING_KEY: "single"}


@pytest.mark.unit
def test_mode_store_data_is_the_dv_mode_resolved_contract():
    data = mode_store_data(resolve_mode(None, None, PLATE), PLATE)
    assert set(data) == {"mode", "auto_mode", "source", "dims", "label", "subtitle", "notices", "visible"}
    assert data["mode"] == "plate" and data["dims"] == "3d" and data["label"] == "Plate / endpoint"
    assert data["subtitle"] == "Plate / endpoint · 3D · 3 scenes · 6 objects"
    assert data["visible"]["max_tracks"] is False and data["visible"]["scene"] is True
    assert json.loads(json.dumps(data)) == data
    tracking = mode_store_data(resolve_mode(None, None, TRACKING), TRACKING)
    assert tracking["visible"]["min_track_length"] is True


@pytest.mark.unit
def test_mode_select_value_and_mode_from_store():
    assert mode_select_value(resolve_mode(None, None, PLATE)) == AUTO_MODE
    assert mode_select_value(resolve_mode(None, "single", PLATE)) == "single"
    assert mode_from_store({"mode": "single"}, "plate") == "single"
    assert mode_from_store({"mode": "nope"}, "plate") == "plate"
    assert mode_from_store(None, "tracking") == "tracking"


@pytest.mark.unit
def test_addable_panel_types_and_lineage_allowed_follow_the_mode():
    assert "lineage" not in addable_panel_types("plate", PLATE, PANEL_TYPES)
    assert "line" not in addable_panel_types("plate", PLATE, PANEL_TYPES)
    assert {"box", "stacked_area", "table", "scatter3d"} <= addable_panel_types("plate", PLATE, PANEL_TYPES)
    assert "stacked_area" not in addable_panel_types(
        "plate", _traits(class_cols=(), has_predictions=False), PANEL_TYPES
    )
    assert "scatter3d" not in addable_panel_types("plate", _traits(is_3d=False), PANEL_TYPES)
    assert lineage_allowed("tracking", TRACKING) and not lineage_allowed("plate", PLATE)
    assert not lineage_allowed("timelapse", TIMELAPSE)


@pytest.mark.unit
def test_palette_item_props_hide_and_disable_with_a_reason():
    props = dict(
        zip(PANEL_TYPES, palette_item_props("plate", _traits(class_cols=()), PANEL_TYPES, PANEL_TYPES), strict=True)
    )
    assert props["lineage"] == {"style": {"display": "none"}, "disabled": True, "children": "lineage"}
    assert props["line"]["style"] == {"display": "none"}
    assert props["box"] == {"style": {}, "disabled": False, "children": "box"}
    assert props["stacked_area"]["disabled"] is True
    assert "needs a classifier run" in props["stacked_area"]["children"]


@pytest.mark.unit
def test_mode_axis_context_takes_the_primary_y_from_a_list():
    actx = mode_axis_context("plate", PLATE, [VOL, FEAT], ["scene_id"], y=[VOL, FEAT], last_numeric_x=FEAT)
    assert (actx.mode, actx.y, actx.last_numeric_x) == ("plate", VOL, FEAT)
    assert actx.group_cols == ("scene_key",) and actx.category_cols == ("scene_id",)
    assert mode_axis_context("plate", PLATE, [VOL], y=None).y is None


# --------------------------------------------------------- panels / lineage
@pytest.mark.unit
def test_default_panels_and_merge_leave_the_lineage_out_when_asked():
    assert [p["id"] for p in default_unified_panels(include_lineage=False)] == [PRIMARY_CHART_PANEL_ID]
    extras = [{"id": "panel-1", "type": "box"}, {"id": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage"}]
    merged = merge_panels_with_primaries(extras, include_lineage=False)
    assert [p["id"] for p in merged] == [PRIMARY_CHART_PANEL_ID, "panel-1"]
    assert lineage_is_parked(merged) and not lineage_is_parked(default_unified_panels())
    assert lineage_is_parked(None)


@pytest.mark.unit
def test_panel_axis_seed_follows_the_mode_rules():
    plate_actx = axis_context(
        ["scene_key", "timepoint", "predicted_class", VOL, FEAT],
        [VOL, FEAT],
        ["scene_key", "predicted_class"],
        has_predictions=True,
        tracked=False,
    )
    rail = {"x": FEAT, "y": [VOL], "color_by": NONE_OPTION}
    plate = mode_axis_context("plate", PLATE, [VOL, FEAT], ["scene_key", "predicted_class"], y=[VOL])
    # A plate bar groups by the best group column (the old rule picked the class).
    assert panel_axis_seed("bar", rail, plate_actx, plate) == {"x": "scene_key"}
    assert panel_axis_seed("bar", rail, plate_actx) == {"x": "predicted_class"}
    assert panel_axis_seed("stacked_area", rail, plate_actx, plate) == {
        "x": "scene_key",
        "color_by": "predicted_class",
    }
    assert panel_axis_seed("scatter", rail, plate_actx, plate) == {}
    # A timelapse stacked area runs over time.
    timelapse = mode_axis_context("timelapse", TIMELAPSE, [VOL, FEAT], y=[VOL])
    assert panel_axis_seed("stacked_area", rail, plate_actx, timelapse)["x"] == "timepoint"
    # "No column" from the mode rules falls back to a categorical X, never "follow the rail".
    unclassified = axis_context(
        ["scene_key", "timepoint", VOL, FEAT], [VOL, FEAT], ["scene_key"], has_predictions=False, tracked=False
    )
    single = mode_axis_context("single", _traits(n_scenes=1, class_cols=(), has_predictions=False), [VOL, FEAT])
    assert panel_axis_seed("bar", rail, unclassified, single) == {"x": "scene_key"}


# ------------------------------------------------------------- axis resolver
@pytest.mark.unit
def test_rail_axes_update_writes_only_what_the_chart_type_needs():
    plate = mode_axis_context("plate", PLATE, [VOL, FEAT], y=[VOL])
    assert rail_axes_update("bar", FEAT, NONE_OPTION, NONE_OPTION, plate) == {"x": "scene_key", "memory": FEAT}
    remembered = mode_axis_context("plate", PLATE, [VOL, FEAT], y=[VOL], last_numeric_x=FEAT)
    assert rail_axes_update("scatter", "scene_key", NONE_OPTION, NONE_OPTION, remembered) == {"x": FEAT}
    assert rail_axes_update("scatter", FEAT, NONE_OPTION, NONE_OPTION, remembered) == {}
    stacked = rail_axes_update("stacked_area", FEAT, NONE_OPTION, NONE_OPTION, remembered)
    assert stacked == {"x": "scene_key", "color_by": "predicted_class"}
    # A bar coloured by its own X drops the colour; a track facet outside tracking clears.
    assert rail_axes_update("bar", "scene_key", "scene_key", "track_id", remembered) == {
        "color_by": NONE_OPTION,
        "facet_by": NONE_OPTION,
    }
    tracking = mode_axis_context("tracking", TRACKING, [VOL, FEAT], y=[VOL], last_numeric_x=FEAT)
    assert rail_axes_update("line", FEAT, NONE_OPTION, "track_id", tracking) == {"x": "timepoint"}


# --------------------------------------------------------------- view configs
@pytest.mark.unit
def test_visible_preset_names_hide_every_default_view():
    names = ["b", DEFAULT_PRESET_NAME, "__default__:plate", "a", "__default__:tracking"]
    assert visible_preset_names(names) == ["a", "b"]


@pytest.mark.unit
def test_saved_default_view_prefers_the_mode_default_over_the_legacy_one():
    legacy = {"layout": [], "filters": {"chart_type": "scatter"}}
    plate = {"layout": [], "filters": {"chart_type": "box"}}
    assert saved_default_view({DEFAULT_PRESET_NAME: legacy}, "plate") == (legacy, DEFAULT_PRESET_NAME)
    presets = {DEFAULT_PRESET_NAME: legacy, "__default__:plate": plate}
    assert saved_default_view(presets, "plate") == (plate, "__default__:plate")
    assert saved_default_view(presets, "single") == (legacy, DEFAULT_PRESET_NAME)
    assert saved_default_view({DEFAULT_PRESET_NAME: {}}, "plate") == (None, None)


@pytest.mark.unit
def test_strip_forced_lineage_only_drops_it_from_a_pre_mode_config():
    layout = [{"i": PRIMARY_CHART_PANEL_ID, "type": "chart"}, {"i": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage"}]
    legacy = {"layout": layout}
    assert [i["i"] for i in strip_forced_lineage(legacy, False)["layout"]] == [PRIMARY_CHART_PANEL_ID]
    assert strip_forced_lineage(legacy, True)["layout"] == layout
    tagged = {"layout": layout, "mode": "tracking"}
    assert strip_forced_lineage(tagged, False)["layout"] == layout
    assert legacy["layout"] == layout  # the input is not modified
    assert strip_forced_lineage(None, False) == {}


@pytest.mark.unit
def test_serialize_view_config_records_the_mode():
    tagged = serialize_view_config([], [], {"scene": "S0"}, mode="plate", dims="2d")
    assert (tagged["mode"], tagged["dims"], tagged["schema"]) == ("plate", "2d", 2)
    assert "mode" not in serialize_view_config([], [], {"scene": "S0"})


# ---------------------------------------------------------------- launch
@pytest.mark.unit
def test_launch_parses_mode_and_rejects_unknown_values():
    base = ["--project-root", "p", "--session-id", "s"]
    assert launch.parse_args(base).mode == AUTO_MODE
    assert launch.build_config(launch.parse_args(base)).mode == ""
    assert launch.build_config(launch.parse_args([*base, "--mode", "plate"])).mode == "plate"
    with pytest.raises(SystemExit):
        launch.parse_args([*base, "--mode", "wells"])


# ------------------------------------------------------------- built app
@pytest.mark.unit
@needs_dash
def test_tracked_app_keeps_the_lineage_in_the_grid_and_the_tracking_header(tmp_path):
    app = _build(_tracked_store(tmp_path), tmp_path)
    assert [p["id"] for p in _find(app.layout, "dv-panels").data] == [PRIMARY_CHART_PANEL_ID, PRIMARY_LINEAGE_PANEL_ID]
    assert _count_ids(app.layout, "dv-lineage") == 1
    assert _find(app.layout, "dv-lineage-parking").children == []
    subtitle = _find(app.layout, "dv-mode-subtitle").children
    assert subtitle == "Tracking timelapse · 3D · 1 scene · 2 tracks · 2 frames"
    assert _find(app.layout, "dv-mode").value == AUTO_MODE
    assert _find(app.layout, "dv-mode-resolved").data["mode"] == "tracking"


@pytest.mark.unit
@needs_dash
def test_plate_app_parks_the_lineage_and_shows_the_plate_header(tmp_path):
    app = _build(_plate_store(tmp_path), tmp_path)
    assert [p["id"] for p in _find(app.layout, "dv-panels").data] == [PRIMARY_CHART_PANEL_ID]
    grid = _find(app.layout, "dv-grid")
    assert [item.id for item in grid.items] == [PRIMARY_CHART_PANEL_ID]
    # Parked, mounted exactly once: every lineage control stays a live Input.
    assert _count_ids(app.layout, "dv-lineage") == 1
    assert _count_ids(app.layout, "dv-lineage-view") == 1
    assert _find(_find(app.layout, "dv-lineage-parking"), "dv-lineage-view") is not None
    assert _find(app.layout, "dv-mode-subtitle").children == "Plate / endpoint · 3D · 3 scenes · 6 objects"
    header_text = json.dumps(app.layout.to_plotly_json(), default=str)
    assert "Interactive track analysis" not in header_text
    options = {o["value"]: o for o in _find(app.layout, "dv-mode").data}
    assert options[AUTO_MODE]["label"] == "Auto (Plate · 3D)"
    assert options["tracking"]["disabled"] is True and "no tracking results" in options["tracking"]["label"]
    # The Add-panel menu: lineage / line types hidden, the rest offered.
    items = {item.id["ptype"]: item for item in _palette_items(app.layout)}
    assert items["lineage"].style == {"display": "none"} and items["line"].style == {"display": "none"}
    assert items["box"].style == {} and items["box"].disabled is False


def _palette_items(layout) -> list:
    from dash.development.base_component import Component

    found: list = []

    def walk(node):
        if isinstance(node, (list, tuple)):
            for child in node:
                walk(child)
            return
        if not isinstance(node, Component):
            return
        cid = getattr(node, "id", None)
        if isinstance(cid, dict) and cid.get("type") == "dv-palette-add":
            found.append(node)
        for prop in node._prop_names:
            value = getattr(node, prop, None)
            if isinstance(value, (Component, list, tuple)):
                walk(value)

    walk(layout)
    return found


@pytest.mark.unit
@needs_dash
def test_plate_app_binds_no_absent_input_or_state(tmp_path):
    """Dash 4.5 never fires a callback with an absent Input: parking keeps every lineage id mounted."""
    from dash import _callback

    n0 = len(_callback.GLOBAL_CALLBACK_LIST)
    app = _build(_plate_store(tmp_path), tmp_path)
    specs = _callback.GLOBAL_CALLBACK_LIST[n0:]
    ids = _layout_ids(app.layout, set())
    absent = set()
    for spec in specs:
        for dep in (*spec["inputs"], *spec["state"]):
            cid = dep["id"]
            if cid.startswith("{") and any(isinstance(v, list) for v in json.loads(cid).values()):
                continue
            key = json.dumps(json.loads(cid), sort_keys=True, separators=(",", ":")) if cid.startswith("{") else cid
            if key not in ids:
                absent.add(key)
    assert not absent, f"callbacks bind ids absent from the plate layout: {sorted(absent)}"


@pytest.mark.unit
@needs_dash
def test_views_menu_holds_every_preset_control(tmp_path):
    save_preset(str(tmp_path), "mine", {"layout": [], "filters": {}})
    save_preset(str(tmp_path), "__default__:plate", {"layout": [], "filters": {}})
    app = _build(_plate_store(tmp_path), tmp_path)
    menu = _find(app.layout, "dv-views-menu")
    assert menu.keepMounted is True
    for cid in (
        "dv-preset-select",
        "dv-preset-name",
        "dv-preset-save",
        "dv-preset-load",
        "dv-preset-delete",
        "dv-set-default",
        "dv-preset-export",
        "dv-preset-import",
        "dv-preset-paths",
    ):
        assert _find(menu, cid) is not None, cid
    assert [o["value"] for o in _find(menu, "dv-preset-select").data] == ["mine"]


@pytest.mark.unit
@needs_dash
def test_launch_mode_override_opens_the_plate_as_single(tmp_path):
    app = _build(_plate_store(tmp_path), tmp_path, mode="single")
    assert _find(app.layout, "dv-mode").value == "single"
    assert _find(app.layout, "dv-mode-resolved").data["source"] == "cli"


# ----------------------------------------------------------------- callbacks
@pytest.mark.unit
@needs_dash
def test_mode_select_persists_and_publishes_only_a_real_mode_change(tmp_path):
    from dash import no_update

    _build(_plate_store(tmp_path), tmp_path)
    _key, entry = _callback_entry(input_id="dv-mode.value")
    fn = entry["callback"].__wrapped__
    plate = {"mode": "plate"}
    data, subtitle, options = _call(fn, "dv-mode.value", "single", 0, plate)
    assert data["mode"] == "single" and subtitle.startswith("Single sample") and options is no_update
    assert load_viewer_settings(tmp_path) == {MODE_SETTING_KEY: "single"}
    same, subtitle, options = _call(fn, "dv-mode.value", AUTO_MODE, 0, plate)
    assert same is no_update and subtitle.startswith("Plate / endpoint") and options is no_update
    assert not viewer_settings_path(tmp_path).exists()


@pytest.mark.unit
@needs_dash
def test_chart_type_menu_follows_the_mode(tmp_path):
    _build(_plate_store(tmp_path, size_col=AREA), tmp_path)
    _key, entry = _callback_entry(output="dv-chart-type.data")
    fn = entry["callback"].__wrapped__
    options = _call(fn, "dv-mode-resolved.data", None, 0)
    values = [o["value"] for o in options]
    # 2-D: no scatter3d; no plate map with concentrations: dose_response listed disabled.
    assert values == ["scatter", "histogram", "box", "violin", "bar", "stacked_area", "dose_response"]
    assert options[-1]["disabled"] is True and "plate map" in options[-1]["label"]
    single = [o["value"] for o in _call(fn, "dv-mode-resolved.data", {"mode": "single"}, 0)]
    assert "stacked_area" not in single and "line" not in single


@pytest.mark.unit
@needs_dash
def test_resolve_rail_axes_callback_sets_a_group_x_and_restores_the_feature(tmp_path):
    from dash import no_update

    _build(_plate_store(tmp_path), tmp_path)
    _key, entry = _callback_entry(input_id="dv-chart-type.value")
    fn = entry["callback"].__wrapped__
    bar = _call(fn, "dv-chart-type.value", "bar", FEAT, [VOL], NONE_OPTION, NONE_OPTION, None, None)
    assert bar == ("scene_key", no_update, no_update, FEAT)
    back = _call(fn, "dv-chart-type.value", "scatter", "scene_key", [VOL], NONE_OPTION, NONE_OPTION, FEAT, None)
    assert back == (FEAT, no_update, no_update, no_update)


@pytest.mark.unit
@needs_dash
def test_main_chart_renders_a_valid_x_for_a_plate_bar(tmp_path):
    # Regression: a bar on a plate kept the continuous rail X and drew hair-thin bars;
    # the render now resolves the X to the plate's group column.
    from bfs2.ui.dashboard.filter_state import FilterState

    _build(_plate_store(tmp_path), tmp_path)
    key, entry = _callback_entry(output="dv-chart.figure")
    fn = entry["callback"].__wrapped__
    out = _call(
        fn,
        "dv-chart-type.value",
        filter_data=FilterState.from_controls(scene="S0", conf=[0.0, 1.0], qc_mode="exclude").to_store(),
        chart_type="bar",
        x=FEAT,
        y=[VOL],
        color_by=NONE_OPTION,
        facet_by=NONE_OPTION,
        x_units="frames",
    )
    context = out[_outputs(key).index("dv-chart-context.data")]
    assert context["x"] == "scene_key"


@pytest.mark.unit
@needs_dash
def test_palette_menu_callback_restyles_for_the_new_mode(tmp_path):
    _build(_tracked_store(tmp_path), tmp_path)
    _key, entry = _callback_entry(output='dv-palette-add"}.style')
    fn = entry["callback"].__wrapped__
    ids = [{"type": "dv-palette-add", "ptype": p} for p in ("lineage", "line", "box")]
    styles, disabled, labels = _call(fn, "dv-mode-resolved.data", {"mode": "tracking"}, 0, ids)
    assert styles == [{}, {}, {}] and disabled == [False, False, False]
    styles, _disabled, _labels = _call(fn, "dv-mode-resolved.data", {"mode": "single"}, 0, ids)
    assert styles[:2] == [{"display": "none"}] * 2 and styles[2] == {}


@pytest.mark.unit
@needs_dash
def test_add_panel_refuses_a_type_the_mode_does_not_offer(tmp_path):
    from dash import no_update

    from bfs2.ui.dashboard.filter_state import FilterState

    _build(_plate_store(tmp_path), tmp_path)
    _key, entry = _callback_entry(output="dv-panel-seq.data")
    fn = entry["callback"].__wrapped__
    panels = default_unified_panels(include_lineage=False)
    filter_data = FilterState.from_controls(scene="S0", conf=[0.0, 1.0], qc_mode="exclude").to_store()

    def call(ptype, mode_data):
        trig = json.dumps({"ptype": ptype, "type": "dv-palette-add"}, separators=(",", ":")) + ".n_clicks"
        return _call(fn, trig, [1], panels, 0, [], FEAT, [VOL], NONE_OPTION, filter_data, mode_data)

    assert call("lineage", {"mode": "plate"}) == (no_update, no_update)
    new_panels, seq = call("bar", {"mode": "plate"})
    assert seq == 1 and new_panels[-1]["type"] == "bar" and new_panels[-1]["x"] == "scene_key"


@pytest.mark.unit
@needs_dash
def test_render_grid_moves_the_lineage_between_grid_and_parking(tmp_path):
    from dash import Patch, no_update

    from bfs2.ui.dashboard.context import PRIMARY_PANEL_IDS
    from bfs2.ui.dashboard.panel_render import grid_item_types

    _build(_tracked_store(tmp_path), tmp_path)
    _key, entry = _callback_entry(output="dv-lineage-parking.children")
    fn = entry["callback"].__wrapped__
    with_lineage = default_unified_panels()
    without = default_unified_panels(include_lineage=False)

    def render(panels, mounted, *, record=True):
        # The grid's record of its mounted items; without one it rebuilds every item.
        types = grid_item_types([p for p in with_lineage if p["id"] in mounted], PRIMARY_PANEL_IDS)
        return _call(
            fn,
            "dv-panels.data",
            panels=panels,
            current_layout=[],
            mounted_ids=mounted,
            mounted_types=types if record else None,
            clf_vals=[],
            clf_ids=[],
        )

    # Parking: the grid patch deletes the lineage item and the SAME response mounts its body in the parking.
    items, _layout, ids, _types, parked = render(without, [p["id"] for p in with_lineage])
    assert isinstance(items, Patch)
    assert [op["operation"] for op in items.to_plotly_json()["operations"]] == ["Delete"]
    assert ids == [PRIMARY_CHART_PANEL_ID]
    assert _find(parked, "dv-lineage-view") is not None
    # Back to the grid: the lineage item is appended and the parking emptied.
    items, _layout, ids, _types, parked = render(with_lineage, ids)
    ops = items.to_plotly_json()["operations"]
    assert [op["operation"] for op in ops] == ["Append"] and parked == []
    assert _find(ops[0]["params"]["value"], "dv-lineage-view") is not None
    assert ids == [p["id"] for p in with_lineage]
    # Already parked and still parked: the parked body is not remounted.
    _items, _layout, _ids, _types, parked = render(without, [PRIMARY_CHART_PANEL_ID])
    assert parked is no_update
    # A whole rebuild (no mounted record) parks the lineage the same way.
    items, _layout, ids, _types, parked = render(without, [p["id"] for p in with_lineage], record=False)
    assert [i.id for i in items] == [PRIMARY_CHART_PANEL_ID] and _find(parked, "dv-lineage-view") is not None


def _load_outputs(fn, key: str, *args) -> dict:
    return dict(zip(_outputs(key), _call(fn, "x", *args), strict=True))


@pytest.mark.unit
@needs_dash
def test_launch_default_is_the_plate_mode_default(tmp_path):
    _build(_plate_store(tmp_path), tmp_path)
    key, entry = _callback_entry(input_id="dv-bootstrap.n_intervals")
    out = _load_outputs(entry["callback"].__wrapped__, key, 1, None, None)
    assert out["dv-chart-type.value"] == "box"
    assert out["dv-x.value"] == "scene_key"
    assert out["dv-y.value"] == [VOL]
    types = [p["type"] for p in out["dv-panels.data"]]
    assert types == ["chart", "plate_map", "stacked_area", "table"]
    stacked = out["dv-panels.data"][2]
    assert (stacked["x"], stacked["color_by"]) == ("scene_key", "predicted_class")
    assert out["dv-preset-notice.hide"] is True


@pytest.mark.unit
@needs_dash
def test_launch_default_tracking_keeps_lineage_and_line(tmp_path):
    _build(_tracked_store(tmp_path), tmp_path)
    key, entry = _callback_entry(input_id="dv-bootstrap.n_intervals")
    out = _load_outputs(entry["callback"].__wrapped__, key, 1, None, None)
    assert [p["type"] for p in out["dv-panels.data"]] == ["chart", "lineage", "line"]
    assert (out["dv-chart-type.value"], out["dv-x.value"], out["dv-facet.value"]) == ("line", "timepoint", "track_id")
    assert out["dv-color.value"] == NONE_OPTION  # no classifier run: never the all-NULL class column


@pytest.mark.unit
@needs_dash
def test_launch_prefers_the_saved_mode_default_and_adapts_a_legacy_one(tmp_path):
    store = _plate_store(tmp_path)
    legacy = {
        "layout": [
            {"i": PRIMARY_CHART_PANEL_ID, "type": "chart", "x": 0, "y": 0, "w": 6, "h": 12},
            {"i": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage", "x": 6, "y": 0, "w": 6, "h": 12},
            {"i": "panel-1", "type": "table", "x": 0, "y": 12, "w": 12, "h": 6},
        ],
        "filters": {"chart_type": "scatter"},
    }
    save_preset(str(tmp_path), DEFAULT_PRESET_NAME, legacy)
    _build(store, tmp_path)
    key, entry = _callback_entry(input_id="dv-bootstrap.n_intervals")
    fn = entry["callback"].__wrapped__
    out = _load_outputs(fn, key, 1, None, None)
    # The forced primary lineage of a pre-mode default goes silently.
    assert [p["id"] for p in out["dv-panels.data"]] == [PRIMARY_CHART_PANEL_ID, "panel-1"]
    assert out["dv-preset-notice.hide"] is True
    save_preset(str(tmp_path), "__default__:plate", {"layout": [], "filters": {"chart_type": "violin"}})
    assert _load_outputs(fn, key, 1, None, None)["dv-chart-type.value"] == "violin"


@pytest.mark.unit
@needs_dash
def test_loading_a_tracking_preset_in_plate_mode_adapts_it_with_a_notice(tmp_path):
    store = _plate_store(tmp_path)
    tracking_preset = {
        "mode": "tracking",
        "schema": 2,
        "filters_version": 2,
        "layout": [
            {"i": PRIMARY_CHART_PANEL_ID, "type": "chart", "x": 0, "y": 0, "w": 6, "h": 6},
            {"i": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage", "x": 6, "y": 0, "w": 6, "h": 6},
            {"i": "panel-1", "type": "line", "x": 0, "y": 6, "w": 12, "h": 6},
        ],
        "filters": {"chart_type": "trellis", "tracks": [1, 2], "y": [VOL, "gone_column"]},
    }
    save_preset(str(tmp_path), "qc", tracking_preset)
    _build(store, tmp_path)
    key, entry = _callback_entry(input_id="dv-preset-load.n_clicks")
    out = _load_outputs(entry["callback"].__wrapped__, key, 1, "qc", None, None, {"mode": "plate"})
    assert [(p["id"], p["type"]) for p in out["dv-panels.data"]] == [
        (PRIMARY_CHART_PANEL_ID, "chart"),
        ("panel-1", "scatter"),
    ]
    assert out["dv-chart-type.value"] == "box"
    assert out["dv-y.value"] == [VOL]
    from dash import no_update

    assert out["dv-tracks.value"] is no_update  # a hidden track filter never narrows the plate
    notice = out["dv-preset-notice.children"]
    assert notice.startswith("Adapted preset 'qc' (saved in Tracking timelapse mode):")
    assert "removed Lineage" in notice and "line → scatter" in notice and "gone_column" in notice
    assert out["dv-preset-notice.hide"] is False


@pytest.mark.unit
@needs_dash
def test_set_as_default_and_save_record_the_current_mode(tmp_path):
    from bfs2.ui.dashboard.view_config import PRESET_CONTROL_IDS

    _build(_plate_store(tmp_path), tmp_path)
    controls = [None] * len(PRESET_CONTROL_IDS)
    _key, entry = _callback_entry(input_id="dv-set-default.n_clicks")
    _call(entry["callback"].__wrapped__, "x", 1, None, [], [], [], [], [], *controls, {"mode": "single"})
    saved = load_presets(tmp_path)
    assert set(saved) == {"__default__:single"}
    assert saved["__default__:single"]["mode"] == "single" and saved["__default__:single"]["dims"] == "3d"
    _key, entry = _callback_entry(input_id="dv-preset-save.n_clicks")
    data, value = _call(
        entry["callback"].__wrapped__,
        "dv-preset-save.n_clicks",
        1,
        0,
        "mine",
        None,
        None,
        [],
        [],
        [],
        [],
        [],
        *controls,
        {"mode": "plate"},
    )
    assert value == "mine" and [o["value"] for o in data] == ["mine"]
    assert load_presets(tmp_path)["mine"]["mode"] == "plate"


@pytest.mark.unit
@needs_dash
def test_mode_switch_applies_the_new_mode_default(tmp_path):
    from dash._callback import GLOBAL_CALLBACK_MAP

    _build(_plate_store(tmp_path), tmp_path)
    key, entry = next(
        (k, e)
        for k, e in GLOBAL_CALLBACK_MAP.items()
        if "dv-panels.data" in k and any(f"{i['id']}.{i['property']}" == "dv-mode-resolved.data" for i in e["inputs"])
    )
    out = _load_outputs(entry["callback"].__wrapped__, key, {"mode": "single"}, None, None)
    assert out["dv-chart-type.value"] == "scatter"
    assert [p["type"] for p in out["dv-panels.data"]] == ["chart", "histogram", "scatter3d", "table"]


@pytest.mark.unit
@needs_dash
def test_mode_switch_clears_the_previous_modes_filter_rows(tmp_path):
    # Regression: a mode switch applies the new mode's whole default view, but when that
    # default had no filter rows it left the rows (and their published predicates) as
    # they were, so the previous mode's feature and category filters stayed applied.
    # At launch the rows are the launch defaults and are left alone.
    from dash import no_update
    from dash._callback import GLOBAL_CALLBACK_MAP

    _build(_plate_store(tmp_path), tmp_path)
    key, entry = next(
        (k, e)
        for k, e in GLOBAL_CALLBACK_MAP.items()
        if "dv-panels.data" in k and any(f"{i['id']}.{i['property']}" == "dv-mode-resolved.data" for i in e["inputs"])
    )
    out = _load_outputs(entry["callback"].__wrapped__, key, {"mode": "single"}, None, None)
    rows = {k: v for k, v in out.items() if "dvfr-" in k}
    assert len(rows) == 3 and all(v == [] for v in rows.values()), rows
    key, entry = _callback_entry(input_id="dv-bootstrap.n_intervals")
    launch = _load_outputs(entry["callback"].__wrapped__, key, 1, None, None)
    assert all(v is no_update for k, v in launch.items() if "dvfr-" in k)


@pytest.mark.unit
@needs_dash
def test_leaving_plate_mode_moves_the_scene_picker_off_all_scenes(tmp_path):
    """REV-13: single and tracking modes do not offer "All scenes", and their defaults name no scene.

    The picker kept "All scenes" from the plate while its options dropped it. The mode switch
    now reads the picker's value and moves it to a scene the new mode offers; a scene still
    offered stays, and a switch back to plate opens on "All scenes" again.
    """
    from dash import no_update
    from dash._callback import GLOBAL_CALLBACK_MAP

    from bfs2.ui.dashboard.modes import ALL_SCENES

    _build(_plate_store(tmp_path), tmp_path)
    key, entry = next(
        (k, e)
        for k, e in GLOBAL_CALLBACK_MAP.items()
        if "dv-panels.data" in k and any(f"{i['id']}.{i['property']}" == "dv-mode-resolved.data" for i in e["inputs"])
    )
    fn = entry["callback"].__wrapped__
    assert _load_outputs(fn, key, {"mode": "single"}, None, None, ALL_SCENES)["dv-scene.value"] == "S0"
    assert _load_outputs(fn, key, {"mode": "single"}, None, None, "S2")["dv-scene.value"] is no_update
    assert _load_outputs(fn, key, {"mode": "plate"}, None, None, "S2")["dv-scene.value"] == ALL_SCENES
    # A preset loaded in single mode with "All scenes" keeps the picker's scene.
    save_preset(str(tmp_path), "all", {"filters": {"scene": ALL_SCENES}})
    load_key, load = _callback_entry(input_id="dv-preset-load.n_clicks")
    out = _load_outputs(load["callback"].__wrapped__, load_key, 1, "all", None, None, {"mode": "single"}, "S1")
    assert out["dv-scene.value"] == "S1"
