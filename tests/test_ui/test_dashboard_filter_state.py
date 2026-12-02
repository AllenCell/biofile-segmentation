"""The one collected filter state every Data Viewer view reads (``dv-filter-state``, P1-05).

Version 2 of the model: feature filter rows as FilterSpec v2 numeric predicates,
several category filters, scene lists, the object selection (``dv-object-keys``) and
per-flag QC rules; a version 1 payload migrates on read.
"""

from __future__ import annotations

import json

import pytest

from bfs2.analytics.store_filters import CategoricalPredicate, NumericPredicate
from bfs2.ui.dashboard.filter_spec_builder import make_filter_spec_fn
from bfs2.ui.dashboard.filter_state import (
    CATEGORICAL_SPEC_ID,
    FILTER_CONTROLS,
    FILTER_STATE_ID,
    FILTER_STATE_VERSION,
    NUMERIC_SPEC_ID,
    OBJECT_KEYS_ID,
    CategoryRow,
    FilterState,
    NumericRow,
    collect_filter_state,
    migrate_v1_payload,
    numeric_rows,
)
from bfs2.ui.dashboard.lineage_panel import lineage_filter_key, lineage_filter_redraw
from bfs2.ui.dashboard.modes import ALL_SCENES
from tests.test_ui.test_dashboard_app import _HAS_DASH, _call_with_trigger, _make_store, _registered_callback
from tests.test_ui.test_dashboard_filter_semantics import kpi_value

_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

_NUMERIC = [{"column": "volume", "lo": 12.0, "hi": None, "mode": "value", "include_missing": True, "invert": False}]
_CATS = [{"column": "predicted_class", "values": ["G1"], "exclude": False}]
_SELECTION = {"keys": [["S0", 1, 2], ["S0", 0, 1]], "source": "chart", "label": "lasso"}
# The controls in FILTER_CONTROLS order.
_RAW = {
    "scene": "S0",
    "tracks": ["100"],
    "classes": ["G1"],
    "tp_range": [0, 1],
    "conf": [0.5, 1.0],
    "numeric": _NUMERIC,
    "categorical": _CATS,
    "outlier_factor": 2.5,
    "outlier_direction": "above",
    "min_track_length": 2,
    "qc_edge": "off",
    "qc_mode": "show_only",
    "object_keys": _SELECTION,
}


def _state(**raw) -> FilterState:
    return FilterState.from_controls(**raw)


def _values(raw: dict) -> list:
    return [raw.get(key) for key, _cid, _prop in FILTER_CONTROLS]


# ------------------------------------------------------------------ the model
@pytest.mark.unit
def test_from_controls_types_every_filter_as_hashable_rows():
    state = _state(**_RAW)
    assert state.scenes == ("S0",) and state.scene == "S0"
    assert state.tracks == ("100",) and state.classes == ("G1",)
    assert state.tp_range == (0, 1) and state.conf == (0.5, 1.0)
    assert state.numeric == (NumericRow("volume", 12.0, None, "value", True, False),)
    assert state.categorical == (CategoryRow("predicted_class", ("G1",), False),)
    assert state.object_keys == (("S0", 0, 1), ("S0", 1, 2))  # sorted
    assert (state.selection_source, state.selection_label) == ("chart", "lasso")
    assert state.version == FILTER_STATE_VERSION == 2
    assert hash(state) == hash(_state(**_RAW))  # frozen and hashable


@pytest.mark.unit
def test_from_controls_treats_missing_values_as_no_filter():
    assert FilterState.from_controls() == FilterState()
    # "All scenes", "(none)" and no scene are every scene.
    for scene in (ALL_SCENES, "(none)", "", None):
        assert FilterState.from_controls(scene=scene).scenes == ()
    # Several scenes (a list) are kept in order, de-duplicated; one is "the" scene only alone.
    multi = FilterState.from_controls(scene=["S2", "S1", "S2", ALL_SCENES])
    assert multi.scenes == ("S2", "S1") and multi.scene is None
    # Rows without a column, category rows without values and empty selections drop out.
    rows = FilterState.from_controls(
        numeric=[{"lo": 1}, {"col": "a", "lo": "2", "hi": "nan"}],
        categorical=[{"column": "c", "values": []}, {"values": ["x"]}, "junk"],
        object_keys={"keys": []},
    )
    assert rows.numeric == (NumericRow("a", 2.0, None),)
    assert rows.categorical == () and rows.object_keys == ()
    assert FilterState.from_controls(tracks="7").tracks == ("7",)


@pytest.mark.unit
def test_store_payload_round_trips_and_carries_the_version():
    state = _state(**_RAW)
    payload = state.to_store()
    assert json.loads(json.dumps(payload)) == payload  # plain JSON
    assert payload["version"] == FILTER_STATE_VERSION
    assert FilterState.from_store(payload) == state
    assert FilterState.from_store(json.loads(json.dumps(payload))) == state
    assert FilterState.from_store(FilterState().to_store()) == FilterState()
    multi = FilterState.from_controls(scene=["S1", "S2"])
    assert FilterState.from_store(multi.to_store()) == multi


@pytest.mark.unit
def test_store_payload_keys_follow_the_collector_order():
    keys = [key for key, _cid, _prop in FILTER_CONTROLS]
    assert list(FilterState().to_store()) == [*keys, "version"]


@pytest.mark.unit
def test_from_store_waits_for_the_collector():
    assert FilterState.from_store(None) is None
    assert FilterState.from_store("not a payload") is None
    assert FilterState.from_store({"scene": "S1", "version": 7}).version == 7


@pytest.mark.unit
@pytest.mark.parametrize("version", ["two", "2.5", "", [2], {"v": 2}, float("nan"), float("inf")])
def test_from_store_reads_an_unparseable_version_as_an_old_one(version):
    """REV-12: a hand-edited saved view or filter set with a bad version migrates instead of raising.

    ``int(version)`` raised ValueError/TypeError/OverflowError, which took the callback reading it down.
    """
    v1 = {"scene": "S1", "num_ids": [{"col": "volume"}], "num_vals": [[12.0, 21.0]], "version": version}
    state = FilterState.from_store(v1)
    assert state.scene == "S1" and state.version == FILTER_STATE_VERSION
    assert state.numeric == (NumericRow("volume", 12.0, 21.0),)
    v2 = {"scene": "S1", "numeric": _NUMERIC, "version": version}
    assert FilterState.from_store(v2).numeric == numeric_rows(_NUMERIC)
    # A version that parses still counts: "2" is version 2 and keeps its rows as they are.
    assert FilterState.from_store({**v2, "version": "2"}).numeric == numeric_rows(_NUMERIC)


@pytest.mark.unit
def test_a_v1_payload_migrates_its_slider_rows_and_category_filter():
    v1 = {
        "scene": "S1",
        "num_vals": [[12.0, 21.0], None],
        "num_ids": [{"type": "dv-numfilter", "col": "volume"}, {"col": "area"}],
        "cat_col": "predicted_class",
        "cat_vals": ["G1"],
        "qc_mode": "exclude",
        "version": 1,
    }
    state = FilterState.from_store(v1)
    assert state.scene == "S1" and state.version == FILTER_STATE_VERSION
    assert state.numeric == (NumericRow("volume", 12.0, 21.0),)  # a row without a window is dropped
    assert state.categorical == (CategoryRow("predicted_class", ("G1",)),)
    # Version-less payloads are v1 too; "(none)" is no category filter.
    assert FilterState.from_store({"scene": "S1"}) == FilterState(scenes=("S1",))
    assert migrate_v1_payload({"cat_col": "(none)", "cat_vals": ["x"]})["categorical"] == []
    # A v2 payload keeps its rows as they are.
    assert migrate_v1_payload({"numeric": _NUMERIC})["numeric"] == _NUMERIC


@pytest.mark.unit
def test_track_ids_are_the_selection_as_ints():
    assert FilterState.from_controls(tracks=["3", "10"]).track_ids == [3, 10]
    assert FilterState().track_ids == []


@pytest.mark.unit
def test_qc_flags_follow_the_rules_and_the_mode():
    assert FilterState().qc_flags() == []
    rules = {"outlier_direction": "both", "min_track_length": 3, "qc_edge": "on"}
    assert _state(**rules).qc_flags() == [("size_outlier", "exclude"), ("short_track", "exclude"), ("edge", "exclude")]
    only = _state(**rules, qc_mode="show_only").qc_flags()
    assert {mode for _, mode in only} == {"only"}
    # A minimum of 1 and a direction of "off" flag nothing; a bad length is ignored.
    assert _state(outlier_direction="off", min_track_length=1, qc_edge="off").qc_flags() == []
    assert _state(min_track_length="x").qc_flags() == []


@pytest.mark.unit
def test_object_keys_payload_round_trips_the_selection():
    state = _state(object_keys=_SELECTION)
    assert state.object_keys_payload() == {"keys": [["S0", 0, 1], ["S0", 1, 2]], "source": "chart", "label": "lasso"}
    assert FilterState().object_keys_payload() is None
    assert _state(object_keys={"keys": [["S0", "x", 1]]}).object_keys == ()


@pytest.mark.unit
@pytest.mark.parametrize(
    "key, field, expected",
    [
        ("scene", "scenes", ()),
        ("scenes", "scenes", ()),
        ("track_ids", "tracks", ()),
        ("classes", "classes", ()),
        ("timepoint", "tp_range", None),
        ("confidence", "conf", None),
        ("numeric:volume", "numeric", ()),
        ("categorical:predicted_class", "categorical", ()),
        ("object_keys", "object_keys", ()),
        ("qc:size_outlier", "outlier_direction", "off"),
        ("qc:short_track", "min_track_length", 1),
        ("qc:edge", "qc_edge", "off"),
        ("datasets", "datasets", ()),
    ],
)
def test_without_clears_exactly_one_clause(key, field, expected):
    state = _state(**{**_RAW, "qc_edge": "on", "datasets": ["L3", "L25"]})
    cleared = state.without(key)
    assert getattr(cleared, field) == expected
    changed = [f for f in state.__dataclass_fields__ if getattr(state, f) != getattr(cleared, f)]
    assert set(changed) <= {field, "selection_source", "selection_label"}


@pytest.mark.unit
def test_without_handles_repeated_category_rows_qc_only_and_unknown_keys():
    cats = [{"column": "c", "values": ["a"]}, {"column": "c", "values": ["b"], "exclude": True}]
    state = _state(categorical=cats, outlier_direction="above", min_track_length=3, qc_edge="on")
    assert state.without("categorical:c#2").categorical == (CategoryRow("c", ("a",)),)
    assert state.without("categorical:c").categorical == (CategoryRow("c", ("b",), True),)
    assert state.without("categorical:c#5") == state
    assert state.without("qc:only").qc_flags() == []
    assert state.without("nonsense") == state


@pytest.mark.unit
@pytest.mark.parametrize("raw", [_RAW, {}, {"scene": ["S0", "S1"], "conf": [0.0, 1.0], "qc_edge": "on"}])
def test_to_filter_spec_maps_every_field_onto_filterspec_v2(tmp_path, raw):
    store = _make_store(tmp_path)
    spec_fn = make_filter_spec_fn(store, has_confidence=True, size_col="volume")
    state = _state(**raw)
    spec = state.to_filter_spec(spec_fn)
    assert spec.scene == state.scene
    assert spec.scenes == (state.scenes if len(state.scenes) > 1 else ())
    assert spec.track_ids == tuple(state.track_ids)
    assert spec.classes == tuple(state.classes)
    assert spec.numeric == tuple(r.predicate() for r in state.numeric)
    assert spec.categorical == tuple(r.predicate() for r in state.categorical)
    assert spec.object_keys == state.object_keys
    # QC rules become per-flag v2 predicates; the legacy combined rule stays off.
    assert spec.outlier_factor is None and spec.min_track_length is None and spec.qc_invert is False
    available = set(store.available_qc_flags())
    assert {p.flag for p in spec.qc} == {f for f, _ in state.qc_flags() if f in available}
    # ... and the same after a trip through the store payload.
    assert FilterState.from_store(state.to_store()).to_filter_spec(spec_fn) == spec


@pytest.mark.unit
def test_the_projects_selection_reaches_the_spec_and_the_payload(tmp_path):
    # C2: the multi-project Projects selector (dv-datasets) is a FilterState field like the v2 ones.
    spec_fn = make_filter_spec_fn(_make_store(tmp_path), has_confidence=True, size_col="volume")
    state = _state(datasets=["L3", "L25"])
    assert state.datasets == ("L3", "L25") and state.to_store()["datasets"] == ["L3", "L25"]
    assert sorted(state.to_filter_spec(spec_fn).datasets) == ["L25", "L3"]
    assert FilterState.from_store(state.to_store()) == state
    assert _state().to_filter_spec(spec_fn).datasets == ()


@pytest.mark.unit
def test_to_filter_spec_keeps_a_typed_bound_near_the_column_end(tmp_path):
    # Regression: the slider-era bounds opened any bound within half a slider step
    # (span/200) of the column's end, so a typed 10.03 on volume [10, 21] filtered nothing.
    store = _make_store(tmp_path)
    spec_fn = make_filter_spec_fn(store, has_confidence=True, size_col="volume")
    state = _state(numeric=[{"column": "volume", "lo": 10.03, "mode": "value"}])
    assert state.to_filter_spec(spec_fn).numeric == (NumericPredicate("volume", 10.03, None),)


@pytest.mark.unit
def test_rows_map_to_their_store_predicates():
    assert NumericRow("v", 1.0, None, "percentile", True, True).predicate() == NumericPredicate(
        "v", 1.0, None, "percentile", True, True
    )
    assert CategoryRow("c", ("a",), True).predicate() == CategoricalPredicate("c", ("a",), exclude=True)


@pytest.mark.unit
def test_collect_filter_state_writes_the_normalized_payload_once():
    values = _values(_RAW)
    first = collect_filter_state(values, None)
    assert first == _state(**_RAW).to_store()
    assert first["version"] == FILTER_STATE_VERSION
    # Unchanged controls (a re-mounted control, a rebuilt filter row) write nothing.
    assert collect_filter_state(values, first) is None
    assert collect_filter_state(values, json.loads(json.dumps(first))) is None
    # None and an empty selection are the same filter, so they do not fan out either.
    none_tracks = list(values)
    none_tracks[1] = None
    empty = collect_filter_state(none_tracks, None)
    none_tracks[1] = []
    assert collect_filter_state(none_tracks, empty) is None
    # A real change writes the new state.
    changed = list(values)
    changed[0] = "S1"
    assert collect_filter_state(changed, first)["scene"] == "S1"


@pytest.mark.unit
def test_collect_filter_state_refuses_a_control_list_of_the_wrong_length():
    with pytest.raises(ValueError):
        collect_filter_state(["S0"], None)


@pytest.mark.unit
def test_filter_rows_wiring_reads_the_filter_state(tmp_path):
    from types import SimpleNamespace

    from bfs2.ui.dashboard.filter_state import filter_rows_wiring

    calls = []
    vctx = SimpleNamespace(store="store", filter_spec=lambda state: calls.append(state) or "spec")
    ctx = filter_rows_wiring(vctx)
    assert ctx.store == "store" and ctx.filter_rows_in_context is True
    [(name, inp)] = ctx.filter_inputs
    assert name == "filter_state" and inp.component_id == FILTER_STATE_ID
    assert ctx.filter_spec_fn({"filter_state": _state(**_RAW).to_store()}) == "spec"
    assert ctx.filter_spec_fn({"filter_state": None}) == "spec"
    assert calls == [_state(**_RAW), FilterState()]


# ------------------------------------------------------------------- lineage
@pytest.mark.unit
def test_lineage_filter_key_reads_only_the_scene_and_track_selection():
    base = lineage_filter_key("S0", ["1", "2"])
    assert lineage_filter_key("S0", [1, 2]) == base
    assert lineage_filter_key("S1", ["1", "2"]) != base
    assert lineage_filter_key("S0", ["1"]) != base
    assert lineage_filter_key("S0", None) == lineage_filter_key("S0", [])


@pytest.mark.unit
def test_lineage_filter_redraw_skips_filters_the_lineage_does_not_read():
    key = lineage_filter_key("S0", [])
    moved_key = lineage_filter_key("S1", [])
    fs = "dv-filter-state.data"
    # Only the filter state fired and the scene/tracks are what is drawn: skip.
    assert lineage_filter_redraw({fs: FILTER_STATE_ID}, key, key) == (True, False)
    # A new scene or track selection: redraw and re-fit, as a dv-scene trigger did.
    assert lineage_filter_redraw({fs: FILTER_STATE_ID}, moved_key, key) == (False, True)
    # Never drawn (first draw, or a re-mounted graph): draw, without forcing a fit.
    assert lineage_filter_redraw({fs: FILTER_STATE_ID}, key, None) == (False, False)
    # Another input fired too (a view-mode switch): draw.
    assert lineage_filter_redraw({fs: FILTER_STATE_ID, "dv-lineage-view.value": "x"}, key, key) == (False, False)
    # The initial call or a re-mount: nothing triggered, draw.
    assert lineage_filter_redraw({}, key, key) == (False, False)


# ------------------------------------------------------- callbacks (needs Dash)
def _build(tmp_path):
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.context import DashboardConfig

    return build_dash_app(_make_store(tmp_path), DashboardConfig(project_root=str(tmp_path), session_id="s"))


def _deps(entry: dict, kind: str) -> list[str]:
    return [f"{d['id']}.{d['property']}" for d in entry[kind]]


def _dep_key(cid) -> str:
    return json.dumps(cid, sort_keys=True, separators=(",", ":")) if isinstance(cid, dict) else cid


def _rail_filter_deps() -> set[str]:
    return {f"{_dep_key(cid)}.{prop}" for _key, cid, prop in FILTER_CONTROLS}


@pytest.mark.unit
@_dash
def test_one_collector_reads_every_filter_control(tmp_path):
    from dash import no_update
    from dash._callback import GLOBAL_CALLBACK_MAP

    _build(tmp_path)
    entry = GLOBAL_CALLBACK_MAP[f"{FILTER_STATE_ID}.data"]
    assert set(_deps(entry, "inputs")) == _rail_filter_deps()
    # The rows' published predicates and the object selection are among them.
    rows = {f"{_dep_key(NUMERIC_SPEC_ID)}.data", f"{_dep_key(CATEGORICAL_SPEC_ID)}.data", f"{OBJECT_KEYS_ID}.data"}
    assert rows <= _rail_filter_deps()
    assert _deps(entry, "state") == [f"{FILTER_STATE_ID}.data"]
    # A server callback: under React 19 a clientside store feeding the views at page
    # load set off a nested-render cascade ("Maximum update depth exceeded").
    collect = entry["callback"].__wrapped__
    payload = collect(*_values(_RAW), None)
    assert payload == _state(**_RAW).to_store()
    assert collect(*_values(_RAW), payload) is no_update


@pytest.mark.unit
@_dash
def test_the_layout_mounts_the_object_selection_store(tmp_path):
    from tests.test_ui.test_dashboard_app import _find_deep

    app = _build(tmp_path)
    # Empty until written, and created WITHOUT data (callbacks read None): data=None
    # would be written back on mount and run every callback taking the store.
    assert "data" not in _find_deep(app.layout, OBJECT_KEYS_ID).to_plotly_json()["props"]
    assert "data" not in _find_deep(app.layout, FILTER_STATE_ID).to_plotly_json()["props"]


@pytest.mark.unit
@_dash
def test_every_view_takes_the_filter_state_instead_of_the_rail_controls(tmp_path):
    # A missed Input means a silently stale view, and a leftover rail Input fires the
    # view a second time for one filter change. Parse the callback map: every view
    # reads dv-filter-state and none of the filter controls.
    from dash._callback import GLOBAL_CALLBACK_MAP

    _build(tmp_path)
    views = {
        "main chart": "dv-chart.figure",
        "KPIs": "dv-kpis.children",
        # The extra and table panels take it through their own input stores, which
        # one clientside fan-out fills (panel_render.PANEL_INPUT_TYPE).
        "panel input fan-out": '"type":"dv-panel-in"}.data',
        "lineage": "dv-lineage.figure",
    }
    rail = _rail_filter_deps()
    for name, part in views.items():
        key = next(k for k in GLOBAL_CALLBACK_MAP if part in k and "@" not in k)
        inputs = set(_deps(GLOBAL_CALLBACK_MAP[key], "inputs"))
        states = set(_deps(GLOBAL_CALLBACK_MAP[key], "state"))
        assert f"{FILTER_STATE_ID}.data" in inputs, name
        assert not (inputs | states) & rail, (name, sorted((inputs | states) & rail))
    panel_in = '{"panel":["MATCH"],"type":"dv-panel-in"}.data'
    for name, part in (
        ("extra panels", '"type":"dv-panel-graph"}.figure'),
        ("tables", '"type":"dv-panel-table"}.rowData'),
    ):
        key = next(k for k in GLOBAL_CALLBACK_MAP if part in k and "@" not in k)
        inputs = set(_deps(GLOBAL_CALLBACK_MAP[key], "inputs"))
        assert panel_in in inputs and not inputs & rail, name


@pytest.mark.unit
@_dash
def test_kpis_follow_the_filter_state(tmp_path):
    from dash import no_update

    _build(tmp_path)
    kpis = _registered_callback("dv-kpis.children")

    def objects(state: FilterState) -> int:
        value = kpi_value(kpis(state.to_store(), ["volume"], None), "objects")
        assert value is not None, "no Objects KPI card"
        return int(str(value).replace(",", ""))

    assert kpis(None, ["volume"], None) is no_update
    assert objects(FilterState(scenes=("S0",))) == 4
    assert objects(FilterState.from_controls(scene="S0", tp_range=[0, 0])) == 2
    assert objects(FilterState.from_controls(scene="S0", numeric=[{"column": "volume", "lo": 15.0}])) == 2
    assert objects(FilterState.from_controls(scene="S0", object_keys={"keys": [["S0", 0, 1]]})) == 1


@pytest.mark.unit
@_dash
def test_track_options_follow_the_resolved_scene(tmp_path):
    # C5: the track list reads the scene the filter state resolved (None = every
    # scene), not the raw dv-scene value.
    from dash import no_update

    _build(tmp_path)
    options = _registered_callback("dv-tracks.data")
    s0 = options(FilterState(scenes=("S0",)).to_store(), None)
    assert [o["value"] for o in s0] == ["100", "200"]
    assert [o["value"] for o in options(FilterState().to_store(), None)] == ["100", "200"]
    assert options(FilterState(scenes=("S0",)).to_store(), s0) is no_update  # unchanged: not re-sent
    assert options(FilterState(scenes=("S9",)).to_store(), s0) == []
    assert [o["value"] for o in options(None, None)] == ["100", "200"]


@pytest.mark.unit
@_dash
def test_lineage_redraws_only_when_its_scene_or_tracks_change(tmp_path):
    from dash import no_update

    _build(tmp_path)
    lineage = _registered_callback("dv-lineage.figure")
    common = {
        "focus_track": None,
        "_reset": 0,
        "_store_rev": None,
        "x_units": "frames",
        "mode": "parent_daughters",
        "interval_min": None,
        "last_click": None,
    }
    first = FilterState(scenes=("S0",)).to_store()
    fig, drawn = _call_with_trigger(lineage, "dv-filter-state.data", filter_data=first, rendered=None, **common)
    assert fig is not no_update and drawn == lineage_filter_key("S0", [])
    # A class filter change: the lineage reads neither, so nothing is redrawn.
    classes = FilterState(scenes=("S0",), classes=("G1",)).to_store()
    assert _call_with_trigger(lineage, "dv-filter-state.data", filter_data=classes, rendered=drawn, **common) == (
        no_update,
        no_update,
    )
    # A track selection: redrawn, and its key moves on.
    tracks = FilterState(scenes=("S0",), tracks=("100",)).to_store()
    fig, drawn2 = _call_with_trigger(lineage, "dv-filter-state.data", filter_data=tracks, rendered=drawn, **common)
    assert fig is not no_update and drawn2 == lineage_filter_key("S0", ["100"])
    # Waiting for the collector.
    assert lineage(filter_data=None, rendered=None, **common) == (no_update, no_update)
