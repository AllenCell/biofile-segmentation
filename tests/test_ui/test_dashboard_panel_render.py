"""Per-panel rendering of the Data Viewer's extra panels (panel_render + its callbacks)."""

from __future__ import annotations

import json
import shutil
import subprocess
import threading

import pytest

from bfs2.analytics.track_data import FilterSpec
from bfs2.ui.dashboard.filter_state import FilterState
from bfs2.ui.dashboard.panel_render import (
    DROPPED_NOTICE_NAME,
    PANEL_CFG_FANOUT_JS,
    GridPatchPlan,
    PanelFigureCache,
    add_dropped_notice,
    drop_missing_columns,
    grid_item_signature,
    grid_item_types,
    pack_state_js,
    panel_render_key,
    plan_grid_patch,
    primary_panels,
    primary_panels_js,
    store_generation,
    sync_panel_classifiers,
)
from tests.test_ui.test_dashboard_app import (
    _HAS_DASH,
    _call_with_trigger,
    _find_deep,
    _make_store,
    _make_store_two_classifiers,
    _make_store_with_lineage,
    _registered_callback,
)

PRIMARIES = ("panel-chart", "panel-lineage")
DEFAULT = "(default)"


def _args(**over):
    base = {
        "scene": "S0",
        "x": "timepoint",
        "y": ["volume"],
        "color_by": None,
        "facet_by": None,
        "fspec": FilterSpec(scene="S0"),
        "track_ids": [],
        "cap": 50,
        "marker_size": 6,
        "trellis_cols": None,
        "interval_min": None,
        "x_time_unit": "frames",
        "fill_height": False,
        "x_bin": None,
        "y_bin": None,
        "show_unselected": False,
        "unselected_opacity": 0.3,
        "dblclick_highlight": None,
        "lineage_view": "parent_daughters",
        "lineage_click": None,
    }
    base.update(over)
    return base


# --------------------------------------------------------------- render keys
@pytest.mark.unit
def test_panel_render_key_equal_inputs_equal_keys():
    assert panel_render_key("line", _args()) == panel_render_key("line", _args())


@pytest.mark.unit
def test_panel_render_key_changes_with_filter_spec_and_extra_tokens():
    base = panel_render_key("line", _args(), extra=(0, 1))
    assert panel_render_key("line", _args(fspec=FilterSpec(scene="S0", track_ids=(3,))), extra=(0, 1)) != base
    assert panel_render_key("line", _args(), extra=(1, 1)) != base  # store revision
    assert panel_render_key("line", _args(), extra=(0, 2)) != base  # store generation
    assert panel_render_key("histogram", _args(), extra=(0, 1)) != base  # plot type


@pytest.mark.unit
def test_panel_render_key_lineage_ignores_chart_only_inputs():
    base = panel_render_key("lineage", _args())
    for over in ({"x": "volume"}, {"y": ["area"]}, {"fspec": FilterSpec(scene="S9")}, {"show_unselected": True}):
        assert panel_render_key("lineage", _args(**over)) == base, over
    for over in ({"lineage_view": "full_tree"}, {"lineage_click": {"seeds": [4]}}, {"track_ids": [1]}):
        assert panel_render_key("lineage", _args(**over)) != base, over


@pytest.mark.unit
def test_panel_render_key_overlay_inputs_only_matter_for_scatter3d():
    line = panel_render_key("line", _args())
    assert panel_render_key("line", _args(show_unselected=True, unselected_opacity=0.9)) == line
    assert panel_render_key("line", _args(lineage_view="full_tree")) == line
    off = panel_render_key("scatter3d", _args())
    assert panel_render_key("scatter3d", _args(unselected_opacity=0.9)) == off  # overlay off: opacity unused
    on = panel_render_key("scatter3d", _args(show_unselected=True))
    assert on != off
    assert panel_render_key("scatter3d", _args(show_unselected=True, unselected_opacity=0.9)) != on


# ----------------------------------------------------------- figure cache
@pytest.mark.unit
def test_panel_figure_cache_evicts_least_recently_used():
    cache = PanelFigureCache(maxsize=2)
    cache.put("a", 1)
    cache.put("b", 2)
    assert cache.get("a") == 1  # a becomes most recent
    cache.put("c", 3)
    assert cache.get("b") is None
    assert (cache.get("a"), cache.get("c"), len(cache)) == (1, 3, 2)


@pytest.mark.unit
def test_panel_figure_cache_generation_clears_on_a_new_store():
    class Store:
        pass

    cache = PanelFigureCache()
    first, second = Store(), Store()
    gen = cache.generation(first)
    cache.put("k", "fig")
    assert cache.generation(first) == gen
    assert cache.get("k") == "fig"
    assert cache.generation(second) == gen + 1
    assert cache.get("k") is None
    # An owner without weakref support is held strongly and still tracked.
    owner = 12345
    g = cache.generation(owner)
    assert cache.generation(owner) == g


@pytest.mark.unit
def test_panel_figure_cache_is_safe_across_threads():
    cache = PanelFigureCache(maxsize=8)
    errors: list[Exception] = []

    def worker(n):
        try:
            for i in range(300):
                cache.put(f"{n}-{i}", i)
                cache.get(f"{n}-{i - 1}")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(cache) == 8


@pytest.mark.unit
def test_store_generation_follows_the_proxy_inner_store():
    class Store:
        pass

    class Proxy:
        def __init__(self, inner):
            self._store = inner

    cache = PanelFigureCache()
    proxy = Proxy(Store())
    gen = store_generation(cache, proxy)
    assert store_generation(cache, proxy) == gen  # the same inner store
    proxy._store = Store()  # the launcher's reload / classifier swap
    assert store_generation(cache, proxy) == gen + 1
    plain = Store()  # a store without a proxy is its own identity
    assert store_generation(cache, plain) == gen + 2
    assert store_generation(cache, plain) == gen + 2


# ------------------------------------------------------------ grid patches
def _panels(*entries):
    return [{"id": "panel-chart", "type": "chart"}, {"id": "panel-lineage", "type": "lineage"}, *entries]


def _mounted(panels):
    return [p["id"] for p in panels], grid_item_types(panels, PRIMARIES)


@pytest.mark.unit
def test_grid_item_signature_ignores_primary_type():
    assert grid_item_signature({"id": "panel-chart", "type": "histogram"}, PRIMARIES) == "primary"
    assert grid_item_signature({"id": "panel-3", "type": "box"}, PRIMARIES) == "box"
    assert grid_item_signature({"id": "panel-3"}, PRIMARIES) == "line"


@pytest.mark.unit
def test_plan_grid_patch_adding_a_panel_appends_only_it():
    before = _panels({"id": "panel-1", "type": "line"})
    after = [*before, {"id": "panel-2", "type": "box"}]
    plan = plan_grid_patch(*_mounted(before), after, primary_ids=PRIMARIES, classifier_default=DEFAULT)
    assert plan == GridPatchPlan(appends=(3,))


@pytest.mark.unit
def test_plan_grid_patch_launch_race_appends_the_dropped_default_panel():
    # The grid still holds only the primaries; the model has the default extra too.
    mounted = _panels()
    plan = plan_grid_patch(
        *_mounted(mounted), _panels({"id": "panel-default-1", "type": "table"}), primary_ids=PRIMARIES
    )
    assert plan == GridPatchPlan(appends=(2,))


@pytest.mark.unit
def test_plan_grid_patch_removing_a_panel_deletes_only_it():
    before = _panels(
        {"id": "panel-1", "type": "line"}, {"id": "panel-2", "type": "box"}, {"id": "panel-3", "type": "bar"}
    )
    after = [p for p in before if p["id"] != "panel-2"]
    plan = plan_grid_patch(*_mounted(before), after, primary_ids=PRIMARIES)
    assert plan == GridPatchPlan(deletes=(3,))


@pytest.mark.unit
def test_plan_grid_patch_deletes_descending_then_appends():
    before = _panels({"id": "panel-1", "type": "line"}, {"id": "panel-2", "type": "box"})
    after = _panels({"id": "panel-9", "type": "violin"})
    plan = plan_grid_patch(*_mounted(before), after, primary_ids=PRIMARIES)
    assert plan == GridPatchPlan(deletes=(3, 2), appends=(2,))


@pytest.mark.unit
def test_plan_grid_patch_type_change_replaces_that_item_only():
    before = _panels({"id": "panel-1", "type": "line"}, {"id": "panel-2", "type": "box"})
    after = _panels({"id": "panel-1", "type": "line"}, {"id": "panel-2", "type": "table"})
    assert plan_grid_patch(*_mounted(before), after, primary_ids=PRIMARIES) == GridPatchPlan(replaces=(3,))


@pytest.mark.unit
def test_plan_grid_patch_axis_edits_and_primary_type_are_not_item_changes():
    before = _panels({"id": "panel-1", "type": "line", "x": "timepoint"})
    after = [{"id": "panel-chart", "type": "histogram"}, before[1], {"id": "panel-1", "type": "line", "x": "volume"}]
    plan = plan_grid_patch(*_mounted(before), after, primary_ids=PRIMARIES)
    assert plan is not None and plan.empty


@pytest.mark.unit
def test_plan_grid_patch_rebuilds_an_item_whose_classifier_widget_disagrees():
    before = _panels({"id": "panel-1", "type": "line", "classifier": DEFAULT})
    loaded = _panels({"id": "panel-1", "type": "line", "classifier": "rf_old"})
    live = {"panel-chart": DEFAULT, "panel-1": DEFAULT}
    plan = plan_grid_patch(*_mounted(before), loaded, live, primary_ids=PRIMARIES, classifier_default=DEFAULT)
    assert plan == GridPatchPlan(replaces=(2,))
    # The widget already shows the model's classifier (or both are the default): no change.
    live_ok = {"panel-chart": DEFAULT, "panel-1": "rf_old"}
    assert plan_grid_patch(*_mounted(before), loaded, live_ok, primary_ids=PRIMARIES, classifier_default=DEFAULT).empty


@pytest.mark.unit
@pytest.mark.parametrize(
    ("mounted_ids", "mounted_types", "panels"),
    [
        (None, {}, _panels()),  # no record of the mounted items
        (["panel-chart", "panel-lineage"], None, _panels()),
        (["panel-lineage", "panel-chart"], grid_item_types(_panels(), PRIMARIES), _panels()),  # reorder
        (["panel-chart", "panel-lineage"], grid_item_types(_panels(), PRIMARIES), [*_panels(), {"type": "box"}]),
        (["panel-chart", "panel-chart"], grid_item_types(_panels(), PRIMARIES), _panels()),  # duplicate mounted id
        (["panel-chart", "panel-lineage"], {"panel-chart": "primary"}, _panels()),  # untyped mounted item
    ],
)
def test_plan_grid_patch_falls_back_to_a_full_rebuild(mounted_ids, mounted_types, panels):
    assert plan_grid_patch(mounted_ids, mounted_types, panels, primary_ids=PRIMARIES) is None


# ------------------------------------------------------- classifier sync
@pytest.mark.unit
def test_sync_panel_classifiers_writes_only_changed_panels():
    panels = _panels({"id": "panel-1", "type": "line", "classifier": DEFAULT})
    ids = [{"type": "dv-panel-classifier", "panel": "panel-chart"}, {"type": "dv-panel-classifier", "panel": "panel-1"}]
    merged = sync_panel_classifiers(panels, ids, [DEFAULT, "rf_old"], classifier_default=DEFAULT)
    assert merged[2] == {"id": "panel-1", "type": "line", "classifier": "rf_old"}
    assert merged[0] == {"id": "panel-chart", "type": "chart"}  # absent key == default: untouched
    assert panels[2]["classifier"] == DEFAULT  # input not mutated
    assert sync_panel_classifiers(panels, ids, [DEFAULT, DEFAULT], classifier_default=DEFAULT) is None
    assert sync_panel_classifiers(panels, [], [], classifier_default=DEFAULT) is None


# ------------------------------------------------------- dropped columns
COLUMNS = ("timepoint", "volume", "area", "predicted_class", "Metadata_Well")
RAIL = {"x": "area", "y": ["volume"], "color_by": "predicted_class"}


@pytest.mark.unit
def test_drop_missing_columns_leaves_columns_the_store_has():
    args = _args(x="area", y=["volume", "area"], color_by="Metadata_Well", facet_by="(none)")
    assert drop_missing_columns(args, COLUMNS, RAIL) == (args, ())
    assert drop_missing_columns(_args(x=None, y=[], color_by=""), COLUMNS) == (_args(x=None, y=[], color_by=""), ())


@pytest.mark.unit
def test_drop_missing_columns_falls_back_to_the_rail_then_to_defaults():
    gone = _args(x="Metadata_Gone", y=["conf__run", "area"], color_by="class__run", facet_by="Metadata_Gone")
    out, dropped = drop_missing_columns(gone, COLUMNS, RAIL)
    assert dropped == ("Metadata_Gone", "class__run", "conf__run")
    assert (out["x"], out["y"], out["color_by"], out["facet_by"]) == ("area", ["area"], "predicted_class", None)
    assert out["scene"] == "S0" and gone["x"] == "Metadata_Gone"  # other args kept, input not mutated
    # A Y that loses every feature takes the rail's; the rail's own missing values fall back too.
    stale_rail = {"x": "Metadata_Gone", "y": ["conf__run"], "color_by": "class__run"}
    out, _ = drop_missing_columns(_args(x="conf__run", y="conf__run", color_by="class__run"), COLUMNS, stale_rail)
    assert (out["x"], out["y"], out["color_by"]) == ("timepoint", [], None)
    out, _ = drop_missing_columns(_args(y=["conf__run"]), COLUMNS, RAIL)
    assert out["y"] == ["volume"]
    # Without a timepoint column X goes to none, and the chart type's rules pick one.
    out, _ = drop_missing_columns(_args(x="gone"), ["volume"])
    assert out["x"] is None


@pytest.mark.unit
def test_add_dropped_notice_names_the_columns_in_the_figure():
    go = pytest.importorskip("plotly.graph_objects")

    fig = add_dropped_notice(go.Figure(), ("Metadata_Gone", "conf__run"))
    notes = [a for a in fig.layout.annotations if a.name == DROPPED_NOTICE_NAME]
    assert [a.text for a in notes] == ["Not in the data any more: Metadata_Gone, conf__run"]
    assert add_dropped_notice(go.Figure(), ()).layout.annotations == ()


# ------------------------------------------------------------- clientside JS
@pytest.mark.unit
def test_pack_state_js_lists_the_keys_in_input_order():
    js = pack_state_js(["scene", "x", "num_ids"])
    assert '["scene", "x", "num_ids"]' in js
    assert "arguments[i]" in js and "null" in js


@pytest.mark.unit
def test_clientside_js_returns_no_update_for_unchanged_values():
    assert "no_update" in PANEL_CFG_FANOUT_JS and "JSON.stringify" in PANEL_CFG_FANOUT_JS
    js = primary_panels_js("panel-chart")
    assert '"panel-chart"' in js and "canon(out) === canon(current)" in js and "no_update" in js


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("node") is None, reason="node is needed to run the clientside JS")
def test_clientside_js_behaviour_under_node(tmp_path):
    script = tmp_path / "check.js"
    script.write_text(
        "var window = {dash_clientside: {no_update: {nu: 1}}};\n"
        f"var fan = {PANEL_CFG_FANOUT_JS};\n"
        f"var prim = {primary_panels_js('panel-chart')};\n"
        f"var pack = {pack_state_js(['a', 'b'])};\n"
        "var nu = window.dash_clientside.no_update;\n"
        "var e1 = {id: 'p1', type: 'line', x: null, x_bin: {mode: 'none'}};\n"
        "var reordered = {x_bin: {mode: 'none'}, x: null, type: 'line', id: 'p1'};\n"
        "var out = {\n"
        "  fan_reordered_is_noop: fan([reordered], [{panel: 'p1'}], [e1])[0] === nu,\n"
        "  fan_writes_an_edit: fan([{id: 'p1', type: 'line', x: 'v'}], [{panel: 'p1'}], [e1])[0].x === 'v',\n"
        "  fan_skips_a_type_change: fan([{id: 'p1', type: 'box'}], [{panel: 'p1'}], [e1])[0] === nu,\n"
        "  prim_ignores_other_panels: prim([{id: 'panel-chart', type: 'chart'}, {id: 'p9', type: 'box'}],"
        " [{type: 'chart', id: 'panel-chart'}]) === nu,\n"
        "  prim_changed: prim([{id: 'panel-chart', type: 'box'}], [{id: 'panel-chart', type: 'chart'}]),\n"
        "  prim_classifier: prim([{id: 'panel-chart', type: 'chart', classifier: 'r'}],"
        " [{id: 'panel-chart', type: 'chart'}]),\n"
        "  pack_new: pack(1, undefined, null),\n"
        "  pack_same_is_noop: pack(1, null, {a: 1, b: null}) === nu,\n"
        "};\n"
        "console.log(JSON.stringify(out));\n",
        encoding="utf-8",
    )
    result = json.loads(subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout)
    assert result == {
        "fan_reordered_is_noop": True,
        "fan_writes_an_edit": True,
        "fan_skips_a_type_change": True,
        "prim_ignores_other_panels": True,
        "prim_changed": [{"id": "panel-chart", "type": "box"}],
        "prim_classifier": [{"id": "panel-chart", "type": "chart", "classifier": "r"}],
        "pack_new": {"a": 1, "b": None},
        "pack_same_is_noop": True,
    }


@pytest.mark.unit
def test_primary_panels_keeps_only_the_primary_chart_entry():
    panels = [{"id": "panel-chart", "type": "box", "classifier": "rf"}, {"id": "panel-1", "type": "line"}]
    out = primary_panels(panels, "panel-chart")
    assert out == [{"id": "panel-chart", "type": "box", "classifier": "rf"}]
    assert out[0] is not panels[0]  # a copy
    assert primary_panels(None, "panel-chart") == []


# ------------------------------------------------- callbacks (needs Dash)
_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")


def _filter(**over) -> dict:
    """A dv-filter-state payload for scene S0 (the collector's output)."""
    controls = {"scene": "S0", "outlier_direction": "above"}
    controls.update(over)
    return FilterState.from_controls(**controls).to_store()


def _shared(**over) -> dict:
    """A dv-panel-shared payload: the display state every extra panel reads."""
    base = {
        "x": "timepoint",
        "y": ["volume"],
        "color_by": None,
        "facet_by": None,
        "max_tracks": 50,
        "marker_size": 6,
        "trellis_cols": None,
        "x_units": "frames",
        "interval_min": None,
        "store_rev": 0,
        "maximized": None,
        "show_unselected": False,
        "unselected_opacity": 0.3,
        "dblclick_highlight": None,
        "lineage_view": "parent_daughters",
    }
    base.update(over)
    return base


def _render(filter_data, shared, panel, rendered=None, lineage_click=None, primary_classifier=None, mode_data=None):
    """Render one extra panel from the filter and display states its input store carries."""
    render = _registered_callback('"type":"dv-panel-graph"', ".figure")
    return render(
        panel_in={"kind": "graph", "filter": filter_data, "shared": shared},
        panel=panel,
        _graph_id=None,
        rendered=rendered,
        lineage_click=lineage_click,
        primary_classifier=primary_classifier,
        mode_data=mode_data,
    )


def _table_in(filter_data, y=("volume",), store_rev=0) -> dict:
    """A table panel's input store: the filters, the Y and the store revision."""
    return {"kind": "table", "filter": filter_data, "y": list(y), "store_rev": store_rev}


def _fig_json(fig):
    import plotly.io as pio

    return pio.to_json(fig, validate=False)


def _build(store, root):
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.context import DashboardConfig

    return build_dash_app(store, DashboardConfig(project_root=str(root), session_id="s"))


@pytest.mark.unit
@_dash
def test_extra_panel_renders_the_same_figure_as_the_old_resolution(tmp_path):
    # Equivalence: the MATCH callback must draw what the old ALL callback drew for
    # the same panel, i.e. _panel_figure on the panel's own axes falling back to
    # the rail, with the same FilterSpec.
    from bfs2.ui.dashboard.filter_spec_builder import build_filter_spec

    app = _build(_make_store(tmp_path), tmp_path)
    fspec = build_filter_spec("S0", None, ["G1", "S"], [0, 1], [], None, qc_invert=False)
    cases = [
        ({"id": "panel-1", "type": "line"}, {}),  # tracks the rail
        ({"id": "panel-2", "type": "scatter", "x": "volume", "y": ["area"]}, {}),  # its own axes
        ({"id": "panel-3", "type": "histogram", "y": []}, {}),  # empty Y falls back to the rail
        ({"id": "panel-4", "type": None}, {}),  # None type coalesces to line
        ({"id": "panel-5", "type": "box", "color_by": "predicted_class"}, {}),
        ({"id": "panel-6", "type": "trellis"}, {"maximized": "panel-6"}),  # fill_height
    ]
    for panel, over in cases:
        fig, key, _report = _render(_filter(classes=["G1", "S"], tp_range=[0, 1]), _shared(**over), panel)
        ptype = panel.get("type") or "line"
        expected = app._bfs_panel_figure(
            ptype,
            "S0",
            panel.get("x") or "timepoint",
            panel.get("y") or ["volume"],
            panel.get("color_by"),
            None,
            fspec,
            [],
            50,
            6,
            None,
            interval_min=None,
            x_time_unit="frames",
            fill_height=over.get("maximized") == panel["id"],
            x_bin=None,
            y_bin=None,
            show_unselected=False,
            unselected_opacity=0.3,
            dblclick_highlight=None,
            lineage_view="parent_daughters",
            lineage_click=None,
        )
        assert _fig_json(fig) == _fig_json(expected), panel
        assert isinstance(key, str) and key


@pytest.mark.unit
@_dash
def test_extra_panel_skips_an_unchanged_panel_and_reuses_the_cache(tmp_path):
    from dash import no_update

    app = _build(_make_store(tmp_path), tmp_path)
    panel = {"id": "panel-1", "type": "line"}
    fig, key, _report = _render(_filter(), _shared(), panel)
    # The figure it already shows: nothing is rebuilt or resent.
    assert _render(_filter(), _shared(), panel, rendered=key) == (no_update,) * 3
    # A remounted panel (no rendered key) is served from the cache: the same object.
    again, key2, _report = _render(_filter(), _shared(), panel)
    assert key2 == key and again is fig
    # A changed shared filter gives a new key and a new figure.
    fig3, key3, _report = _render(_filter(tp_range=[0, 0]), _shared(), panel, rendered=key)
    assert key3 != key and fig3 is not fig
    # A display change the panel overrides leaves it alone (its own X wins).
    own_x = {"id": "panel-1", "type": "line", "x": "timepoint"}
    _fig, own_key, _report = _render(_filter(), _shared(), own_x)
    assert _render(_filter(), _shared(x="area"), own_x, rendered=own_key) == (no_update,) * 3
    # An uncached rebuild matches the cached figure.
    app._bfs_figure_cache._entries.clear()
    rebuilt, key4, _report = _render(_filter(), _shared(), panel)
    assert key4 == key and _fig_json(rebuilt) == _fig_json(fig)


@pytest.mark.unit
@_dash
def test_extra_panel_uses_its_model_classifier_override(tmp_path):
    from bfs2.analytics.track_data import list_prediction_sources
    from bfs2.ui.dashboard.filter_spec_builder import build_filter_spec
    from bfs2.ui.dashboard.panels import resolve_panel_color_by

    app = _build(_make_store_two_classifiers(tmp_path), tmp_path)
    names = [name for name, _path in list_prediction_sources(tmp_path)]
    old = next(n for n in names if "rf_old" in n)
    new = next(n for n in names if "rf_new" in n)
    plain, _, _report = _render(_filter(), _shared(), {"id": "panel-1", "type": "scatter"}, primary_classifier=new)
    over, _, _report = _render(
        _filter(), _shared(), {"id": "panel-1", "type": "scatter", "classifier": old}, primary_classifier=new
    )
    column = resolve_panel_color_by(old, None, new)
    assert column and column.startswith("class__")
    assert _fig_json(plain) != _fig_json(over)
    expected = app._bfs_panel_figure(
        "scatter",
        "S0",
        "timepoint",
        ["volume"],
        column,
        None,
        build_filter_spec("S0", None, None, None, [], None),
        [],
        50,
        6,
        None,
        x_time_unit="frames",
        lineage_view="parent_daughters",
    )
    assert _fig_json(over) == _fig_json(expected)


@pytest.mark.unit
@_dash
def test_store_swap_changes_every_render_key(tmp_path):
    class Proxy:
        def __init__(self, inner):
            self._store = inner

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "_store"), name)

    proxy = Proxy(_make_store(tmp_path / "a"))
    _build(proxy, tmp_path / "a")
    panel = {"id": "panel-1", "type": "line"}
    _, key, _report = _render(_filter(), _shared(), panel)
    proxy._store = _make_store(tmp_path / "b")
    _, key2, _report = _render(_filter(), _shared(), panel, rendered=key)
    assert key2 != key


def _single_timepoint_store(root, extra=()):
    """A fixed (one-timepoint) project; ``extra`` numeric columns come first in its features."""
    import pandas as pd

    from bfs2.analytics.track_data import TrackDataStore, discover_sources

    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    columns = {"scene_id": ["S0"] * 3, "timepoint": [0, 0, 0], "object_id": [1, 2, 3]}
    columns.update({name: [5.0, 6.0, 7.0] for name in extra})
    columns.update({"volume": [10.0, 20.0, 30.0], "area": [1.0, 2.0, 3.0]})
    pd.DataFrame(columns).to_parquet(feat / "features.parquet")
    return TrackDataStore(discover_sources(root))


@pytest.mark.unit
@_dash
def test_a_scatter_panel_never_falls_back_to_a_column_the_rebuilt_store_dropped(tmp_path):
    # The axis rules read the launch-time numeric list: a scatter whose own X the rebuild
    # removed took that list's first numeric, the removed column itself, on a fixed project.
    class Proxy:
        def __init__(self, inner):
            self._store = inner

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "_store"), name)

    proxy = Proxy(_single_timepoint_store(tmp_path / "a", extra=("gone",)))
    _build(proxy, tmp_path / "a")
    proxy._store = _single_timepoint_store(tmp_path / "b")
    panel = {"id": "panel-1", "type": "scatter", "x": "gone", "y": ["area"]}
    fig, _key, dropped = _render(_filter(), _shared(y=["area"]), panel)
    assert dropped["dropped"] == ["gone"]
    assert sorted(fig.data[0].x) == [10.0, 20.0, 30.0]  # the first live numeric that is not Y: volume


@pytest.mark.unit
@_dash
def test_table_panel_renders_rows_and_skips_when_unchanged(tmp_path):
    from dash import no_update

    _build(_make_store(tmp_path), tmp_path)
    render = _registered_callback('"type":"dv-panel-table"', ".rowData")
    cols, rows, key, count = render(panel_in=_table_in(_filter()), _table_id=None, rendered=None)
    assert len(rows) == 4 and {c["field"] for c in cols} >= {"track_id", "volume"}
    assert count == "4 objects"
    assert render(panel_in=_table_in(_filter()), _table_id=None, rendered=key) == (no_update,) * 4
    _, narrowed, key2, count2 = render(panel_in=_table_in(_filter(tp_range=[0, 0])), _table_id=None, rendered=key)
    assert key2 != key and len(narrowed) == 2 and count2 == "2 objects"
    # A classifier rebuild (new store revision) refetches.
    _, _rows, key3, _count = render(panel_in=_table_in(_filter(), store_rev=1), _table_id=None, rendered=key)
    assert key3 != key


@pytest.mark.unit
@_dash
def test_render_grid_patches_an_added_panel_instead_of_rebuilding(tmp_path):
    from dash import Patch, no_update

    _build(_make_store_with_lineage(tmp_path), tmp_path)
    grid = _registered_callback("dv-grid.items", "dv-grid-item-types.data")
    before = _panels({"id": "panel-1", "type": "line", "classifier": DEFAULT})
    mounted_ids, mounted_types = _mounted(before)
    clf_ids = [
        {"type": "dv-panel-classifier", "panel": "panel-chart"},
        {"type": "dv-panel-classifier", "panel": "panel-1"},
    ]
    common = {
        "maximized": None,
        "current_layout": [],
        "mounted_ids": mounted_ids,
        "mounted_types": mounted_types,
        "clf_vals": [DEFAULT, DEFAULT],
        "clf_ids": clf_ids,
        "lineage_view": "full_tree",
    }
    after = [*before, {"id": "panel-2", "type": "box", "classifier": DEFAULT}]
    items, layout, ids, types, parked = _call_with_trigger(grid, "dv-panels.data", panels=after, **common)
    assert isinstance(items, Patch)
    ops = items.to_plotly_json()["operations"]
    assert [op["operation"] for op in ops] == ["Append"]
    assert _find_deep(ops[0]["params"]["value"], {"type": "dv-panel-graph", "panel": "panel-2"}) is not None
    assert _find_deep(ops[0]["params"]["value"], {"type": "dv-panel-cfg", "panel": "panel-2"}).data == after[3]
    assert ids == ["panel-chart", "panel-lineage", "panel-1", "panel-2"]
    assert types["panel-2"] == "box"
    assert [item["i"] for item in layout] == ids
    assert parked is no_update  # the lineage stays in the grid
    # Nothing changed in the item set (an axis edit): the items are left alone.
    edited = [*before[:2], {**before[2], "x": "volume"}]
    items, _layout, ids, types, parked = _call_with_trigger(grid, "dv-panels.data", panels=edited, **common)
    assert items is no_update and ids is no_update and types is no_update and parked is no_update
    # A removed panel is deleted by index.
    items, _layout, ids, _types, _parked = _call_with_trigger(grid, "dv-panels.data", panels=before[:2], **common)
    assert [(op["operation"], op["location"]) for op in items.to_plotly_json()["operations"]] == [("Delete", [2])]
    assert ids == ["panel-chart", "panel-lineage"]


@pytest.mark.unit
@_dash
def test_render_grid_rebuilds_when_the_mounted_record_is_missing(tmp_path):
    _build(_make_store_with_lineage(tmp_path), tmp_path)
    grid = _registered_callback("dv-grid.items", "dv-grid-item-types.data")
    panels = _panels({"id": "panel-1", "type": "line"})
    items, _layout, ids, types, _parked = _call_with_trigger(
        grid,
        "dv-panels.data",
        panels=panels,
        maximized=None,
        current_layout=[],
        mounted_ids=None,
        mounted_types=None,
        clf_vals=[],
        clf_ids=[],
        lineage_view="full_tree",
    )
    assert isinstance(items, list) and len(items) == 3
    assert ids == ["panel-chart", "panel-lineage", "panel-1"]
    assert types == {"panel-chart": "primary", "panel-lineage": "primary", "panel-1": "line"}
    # The rebuilt lineage keeps the current view mode.
    assert _find_deep(items[1], "dv-lineage-view").value == "full_tree"


@pytest.mark.unit
@_dash
def test_graph_panels_carry_their_config_and_rendered_stores(tmp_path):
    app = _build(_make_store_with_lineage(tmp_path), tmp_path)
    entry = {"id": "panel-1", "type": "lineage", "classifier": DEFAULT}
    wrapper = app._bfs_panel_wrapper(entry)
    assert _find_deep(wrapper, {"type": "dv-panel-cfg", "panel": "panel-1"}).data == entry
    assert _find_deep(wrapper, {"type": "dv-panel-rendered", "panel": "panel-1"}).data is None
    table = app._bfs_panel_wrapper({"id": "panel-2", "type": "table"})
    assert _find_deep(table, {"type": "dv-table-rendered", "panel": "panel-2"}) is not None
    assert _find_deep(table, {"type": "dv-panel-cfg", "panel": "panel-2"}) is None
    # The primary lineage carries the key of the scene/tracks it last drew.
    assert _find_deep(app._bfs_panel_wrapper({"id": "panel-lineage"}), "dv-lineage-rendered").data is None
    # The hidden state seeds the grid's mounted record and the primary chart's own entry.
    assert _find_deep(app.layout, "dv-grid-item-types").data == {"panel-chart": "primary", "panel-lineage": "primary"}
    assert _find_deep(app.layout, "dv-primary-panels").data == [{"id": "panel-chart", "type": "chart"}]
    # Created without data (callbacks read None), so mounting them changes nothing.
    assert "data" not in _find_deep(app.layout, "dv-panel-shared").to_plotly_json()["props"]
    assert "data" not in _find_deep(app.layout, "dv-filter-state").to_plotly_json()["props"]
    # An empty grid in the table panels' theme is mounted up front, so the first
    # table panel does not restyle the whole (by then large) document.
    warmup = _find_deep(app.layout, "dv-aggrid-warmup")
    table_grid = _find_deep(table, {"type": "dv-panel-table", "panel": "panel-2"})
    assert warmup.className.split()[0] == table_grid.className.split()[0]
    assert warmup.rowData == []


@pytest.mark.unit
@_dash
def test_classifier_sync_callback_writes_the_model(tmp_path):
    from dash import no_update
    from dash._callback import GLOBAL_CALLBACK_MAP

    _build(_make_store_two_classifiers(tmp_path), tmp_path)
    # Several callbacks write dv-panels (allow_duplicate); pick the one driven by
    # the per-panel classifier widgets.
    sync = next(
        entry["callback"].__wrapped__
        for key, entry in GLOBAL_CALLBACK_MAP.items()
        if key.startswith("dv-panels.data@")
        and any("dv-panel-classifier" in str(dep.get("id")) for dep in entry.get("inputs", []))
    )
    panels = _panels({"id": "panel-1", "type": "line"})
    ids = [{"type": "dv-panel-classifier", "panel": "panel-1"}]
    assert sync(values=["rf_old"], ids=ids, panels=panels)[2]["classifier"] == "rf_old"
    assert sync(values=[DEFAULT], ids=ids, panels=panels) is no_update


def _callback_entry(*output_parts: str) -> dict:
    from dash._callback import GLOBAL_CALLBACK_MAP

    return next(v for k, v in GLOBAL_CALLBACK_MAP.items() if all(p in k for p in output_parts))


@pytest.mark.unit
@_dash
def test_panel_renders_keep_a_never_written_input_so_mount_is_not_dropped(tmp_path):
    # Regression: Dash drops a newly mounted component's initial call when every
    # Input is an output of another callback that answered no_update in the same
    # update (the clientside fan-out / shared pack do on a grid patch), which left
    # added panels blank. Each render callback carries its own component's `id`.
    _build(_make_store(tmp_path), tmp_path)
    for parts, comp in (
        (('"type":"dv-panel-graph"', ".figure"), "dv-panel-graph"),
        (('"type":"dv-panel-table"', ".rowData"), "dv-panel-table"),
    ):
        inputs = _callback_entry(*parts)["inputs"]
        assert any(comp in str(dep["id"]) and dep["property"] == "id" for dep in inputs), parts
        assert {"id": '{"panel":["MATCH"],"type":"dv-panel-in"}', "property": "data"} in inputs


@pytest.mark.unit
@_dash
def test_panel_renders_wait_for_the_shared_states(tmp_path):
    from dash import no_update

    _build(_make_store(tmp_path), tmp_path)
    panel = {"id": "panel-1", "type": "line"}
    assert _render(None, _shared(), panel) == (no_update,) * 3
    assert _render(_filter(), None, panel) == (no_update,) * 3
    table = _registered_callback('"type":"dv-panel-table"', ".rowData")
    assert table(panel_in={"kind": "table"}, _table_id=None, rendered=None) == (no_update,) * 4


@pytest.mark.unit
@_dash
def test_clear_lineage_focus_leaves_an_already_clear_focus_alone(tmp_path):
    from dash import no_update
    from dash._callback import GLOBAL_CALLBACK_MAP

    _build(_make_store(tmp_path), tmp_path)
    clear = next(
        v["callback"].__wrapped__
        for k, v in GLOBAL_CALLBACK_MAP.items()
        if k.startswith("dv-lineage-focus.data@") and any(d["id"] == "dv-lineage-clear" for d in v["inputs"])
    )
    assert clear("S0", 1, None) is no_update  # nothing to clear: no lineage redraw
    assert clear("S0", 1, 42) is None


@pytest.mark.unit
@_dash
def test_main_chart_reads_only_its_own_panel_entry(tmp_path):
    # The main chart takes dv-primary-panels, so an extra panel's add/edit/remove
    # does not redraw it; the rail filters arrive as the one dv-filter-state.
    _build(_make_store(tmp_path), tmp_path)
    inputs = {f"{d['id']}.{d['property']}" for d in _callback_entry("dv-chart.figure")["inputs"]}
    assert "dv-primary-panels.data" in inputs and "dv-panels.data" not in inputs
    assert "dv-filter-state.data" in inputs
    # Regression: the classifier widget lives inside the grid, and Dash re-fires every
    # Input inside dv-grid.items on a grid patch, so it redrew the main chart on each
    # panel add. The chart now reads that choice from its own model entry.
    assert not any("dv-panel-classifier" in key for key in inputs)


@pytest.mark.unit
@_dash
def test_main_chart_colours_by_its_model_classifier(tmp_path):
    from bfs2.analytics.track_data import list_prediction_sources
    from bfs2.ui.dashboard.panels import resolve_panel_color_by

    _build(_make_store_two_classifiers(tmp_path), tmp_path)
    names = [name for name, _path in list_prediction_sources(tmp_path)]
    old = next(n for n in names if "rf_old" in n)
    new = next(n for n in names if "rf_new" in n)
    chart = _registered_callback("dv-chart.figure")
    common = {
        "filter_data": _filter(),
        "chart_type": "scatter",
        "x": "timepoint",
        "y": ["volume"],
        "color_by": "(none)",
        "facet_by": "(none)",
        "max_tracks": 50,
        "marker_size": 6,
        "trellis_cols": None,
        "fits": [],
        "anim_tp": None,
        "three_d_mode": "trajectory",
        "show_unselected": False,
        "unselected_opacity": 0.3,
        "x_units": "frames",
        "interval_min": None,
        "_store_rev": 0,
        "maximized": None,
        "dblclick_highlight": None,
        "primary_classifier": new,
    }
    by_model = _call_with_trigger(
        chart, "dv-primary-panels.data", panels=[{"id": "panel-chart", "type": "chart", "classifier": old}], **common
    )
    column = resolve_panel_color_by(old, None, new)
    by_color = _call_with_trigger(
        chart, "dv-primary-panels.data", panels=[{"id": "panel-chart", "type": "chart", "color_by": column}], **common
    )
    plain = _call_with_trigger(chart, "dv-primary-panels.data", panels=[{"id": "panel-chart"}], **common)
    assert _fig_json(by_model[0]) == _fig_json(by_color[0])
    assert _fig_json(by_model[0]) != _fig_json(plain[0])
