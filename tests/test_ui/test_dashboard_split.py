"""The Data Viewer's module split (P0-07): the seam, the stubs and the callback map.

``app.py`` only assembles the layout and calls each module's ``register``; the
callbacks moved out of ``build_dash_app`` unchanged. The callback-map test pins
that: the registered (outputs, inputs, states, prevent_initial_call, clientside
code hash) set must equal the one recorded from the pre-split tree. When a later
change rewires callbacks on purpose, regenerate the fixture with
``BFS_UPDATE_CALLBACK_MAP=1 pytest tests/test_ui/test_dashboard_split.py``.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.track_data import FilterSpec, TrackDataStore, discover_sources
from bfs2.ui.dashboard.context import DashboardConfig, ViewerContext, make_color_map, make_color_map_fn
from bfs2.ui.dashboard.filter_spec_builder import build_filter_spec, make_filter_spec_fn
from bfs2.ui.dashboard.lineage_panel import LINEAGE_VIEW_FULL_TREE
from bfs2.ui.dashboard.panels import AxisContext, make_axis_context_fn
from bfs2.ui.dashboard.view_config import _LOAD_ORDER, view_config_outputs

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

CALLBACK_MAP_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "dashboard_callback_map.json"
VOLUME = "gpu_volume_um3_C0"
FEAT = "gpu_int_mean_C0"

# Every module the split created (and the packages that replaced its stubs; none is left).
MODULES = (
    "assistant_bridge",
    "batch_qc_panel",
    "chart_callbacks",
    "context_menu",
    "embedding_panel",
    "export_callbacks",
    "export_data_callbacks",
    "feature_browser",
    "filter_chips",
    "filter_rows",
    "filter_state",
    "fit_panel",
    "header",
    "kpi_row",
    "lineage_panel",
    "panels",
    "plate_map_editor",
    "plate_map_panel",
    "projects_rail",
    "rail",
    "selection",
    "table_panel",
    "view_config",
    "view_snapshot_callbacks",
)


def _store(root: Path, *, tracked: bool = True, classified: bool = True) -> TrackDataStore:
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            VOLUME: [10.0, 11.0, 20.0, 21.0],
            FEAT: [1.0, 2.0, 3.0, 4.0],
        }
    ).to_parquet(feat / "features.parquet")
    if tracked:
        trk = root / "tracked" / "Position_S0"
        trk.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "scene_id": ["Position_S0"] * 4,
                "timepoint": [0, 1, 0, 1],
                "object_id": [1, 1, 2, 2],
                "track_id": [100, 100, 200, 200],
                "parent_id": [-1, -1, -1, -1],
            }
        ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    if classified:
        cls = root / "classifier_predictions" / "m1"
        cls.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 4,
                "timepoint": [0, 1, 0, 1],
                "object_id": [1, 1, 2, 2],
                "predicted_class": ["G1", "S", "G1", "M"],
                "confidence": [0.9, 0.8, 0.7, 0.95],
            }
        ).to_csv(cls / "predictions.csv", index=False)
    return TrackDataStore(discover_sources(root))


def _context(tmp_path: Path, **kw) -> ViewerContext:
    from bfs2.ui.dashboard.app import build_viewer_context

    return build_viewer_context(_store(tmp_path, **kw), DashboardConfig(project_root=str(tmp_path), session_id="s"))


def _id_key(dep: dict) -> str:
    """``<id>.<prop>``; Dash already stringifies a pattern-matching id in the spec."""
    return f"{dep['id']}.{dep['property']}"


def _norm_id(cid) -> str:
    """One spelling for a string id or a pattern-matching dict id (or its JSON string)."""
    if isinstance(cid, str) and cid.startswith("{"):
        cid = json.loads(cid)
    return json.dumps(cid, sort_keys=True, separators=(",", ":")) if isinstance(cid, dict) else cid


def _build_and_capture(tmp_path: Path):
    """Build the app and return it with the callback specs that build registered.

    Global callbacks plus the ones modules register on the app itself (Batch QC, embedding, plate map).
    """
    from dash import _callback

    from bfs2.ui.dashboard.app import build_dash_app

    n0 = len(_callback.GLOBAL_CALLBACK_LIST)
    app = build_dash_app(_store(tmp_path), DashboardConfig(project_root=str(tmp_path), session_id="s"))
    return app, [*_callback.GLOBAL_CALLBACK_LIST[n0:], *app._callback_list]


def _callback_map(specs) -> list[dict]:
    return sorted(
        (
            {
                "output": spec["output"],
                "inputs": [_id_key(d) for d in spec["inputs"]],
                "state": [_id_key(d) for d in spec["state"]],
                "prevent_initial_call": spec["prevent_initial_call"],
                "clientside": (spec.get("clientside_function") or {}).get("function_name"),
            }
            for spec in specs
        ),
        key=lambda d: d["output"],
    )


def _layout_ids(node, out: set) -> set:
    """Every component id in the layout tree, walking each prop that holds components."""
    from dash.development.base_component import Component

    if isinstance(node, (list, tuple)):
        for child in node:
            _layout_ids(child, out)
        return out
    if not isinstance(node, Component):
        return out
    cid = getattr(node, "id", None)
    if cid is not None:
        out.add(_norm_id(cid))
    for prop in node._prop_names:
        value = getattr(node, prop, None)
        if isinstance(value, (Component, list, tuple)):
            _layout_ids(value, out)
    return out


@pytest.mark.unit
@needs_dash
def test_callback_map_matches_the_pre_split_fixture(tmp_path):
    _app, specs = _build_and_capture(tmp_path)
    current = _callback_map(specs)
    if os.environ.get("BFS_UPDATE_CALLBACK_MAP") == "1":
        CALLBACK_MAP_FIXTURE.write_text(
            json.dumps(current, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    expected = json.loads(CALLBACK_MAP_FIXTURE.read_text(encoding="utf-8"))
    assert len(current) == len(expected) == 165
    missing = [e["output"] for e in expected if e not in current]
    extra = [c["output"] for c in current if c not in expected]
    assert not missing and not extra, f"callbacks missing {missing}; unexpected {extra}"


@pytest.mark.unit
@needs_dash
def test_build_loads_every_component_library_before_a_callback_can(tmp_path):
    """Dash 4.5 answers HTTP 500 for a component library first imported inside a callback.

    The grid callback builds the first table panel, so ``dash_ag_grid`` must already
    be loaded by ``build_dash_app``. Run in a fresh interpreter: in this one other
    tests have imported every library already.
    """
    import subprocess
    import sys

    _store(tmp_path)
    code = (
        "import sys\n"
        "from bfs2.analytics.track_data import TrackDataStore, discover_sources\n"
        "from bfs2.ui.dashboard.app import build_dash_app\n"
        "from bfs2.ui.dashboard.context import DashboardConfig\n"
        f"root = {str(tmp_path)!r}\n"
        "build_dash_app(TrackDataStore(discover_sources(root)), DashboardConfig(project_root=root))\n"
        f"print(sorted(m for m in {list(_DASH_DEPS)!r} if m not in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "[]"


@pytest.mark.unit
@needs_dash
def test_every_fixed_callback_input_and_state_is_in_the_layout(tmp_path):
    """Dash 4.5 never fires a callback whose Input is absent, so no module may bind a missing id.

    Wildcard (ALL/MATCH) ids are created with their panels and are exempt; a fully
    specified pattern id (the primary chart's classifier Select) must be present.
    """
    app, specs = _build_and_capture(tmp_path)
    ids = _layout_ids(app.layout, set())
    absent = set()
    for spec in specs:
        for dep in (*spec["inputs"], *spec["state"]):
            key = _norm_id(dep["id"])
            if key.startswith("{") and any(isinstance(v, list) for v in json.loads(key).values()):
                continue
            if key not in ids:
                absent.add(key)
    assert not absent


@pytest.mark.unit
@pytest.mark.parametrize("name", MODULES)
def test_module_exposes_the_seam(name):
    module = importlib.import_module(f"bfs2.ui.dashboard.{name}")
    assert callable(module.register)
    has_components = name in {
        "assistant_bridge",
        "batch_qc_panel",
        "context_menu",
        "embedding_panel",
        "export_data_callbacks",
        "feature_browser",
        "filter_chips",
        "filter_rows",
        "filter_state",
        "fit_panel",
        "header",
        "kpi_row",
        "panels",
        "plate_map_editor",
        "plate_map_panel",
        "projects_rail",
        "rail",
        "selection",
        "view_config",
        "view_snapshot_callbacks",
    }
    assert callable(getattr(module, "components", None)) is has_components


@pytest.mark.unit
def test_app_keeps_only_assembly():
    from bfs2.ui.dashboard import app

    assert sorted(app.__all__) == [
        "BFS_THEME",
        "COMPONENT_LIBRARIES",
        "build_dash_app",
        "build_viewer_context",
        "select_react_for_dmc",
    ]


@pytest.mark.unit
def test_build_viewer_context_derives_the_shared_facts(tmp_path):
    vctx = _context(tmp_path)
    assert vctx.scenes == ["S0"] and vctx.default_scene == "S0"
    assert vctx.tracked is True
    assert vctx.has_predictions is True and vctx.default_color == "predicted_class"
    assert vctx.active_primary and vctx.active_extras == []
    assert vctx.has_confidence is True
    assert (vctx.tp_min, vctx.tp_max) == (0, 1)
    assert vctx.size_col == vctx.volume_col == VOLUME
    assert vctx.presets_root == str(tmp_path)
    assert [p["id"] for p in vctx.default_panels] == ["panel-chart", "panel-lineage"]
    assert isinstance(vctx.filter_spec_fn("S0", None, [], [0, 1], [], [], [0.0, 1.0], None, []), FilterSpec)


@pytest.mark.unit
def test_build_viewer_context_untracked_unclassified(tmp_path):
    vctx = _context(tmp_path, tracked=False, classified=False)
    assert vctx.tracked is False
    assert vctx.has_predictions is False and vctx.default_color is None
    assert vctx.has_confidence is False


@pytest.mark.unit
def test_viewer_context_is_frozen(tmp_path):
    vctx = _context(tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        vctx.store = None  # type: ignore[misc]


@pytest.mark.unit
def test_make_color_map_fn_maps_a_column_through_the_store(tmp_path):
    store = _store(tmp_path)
    color_map = make_color_map_fn(store)
    assert color_map("predicted_class") == make_color_map(store.category_values("predicted_class"))
    assert color_map(None) == {}


@pytest.mark.unit
def test_make_filter_spec_fn_threads_the_controls_into_build_filter_spec(tmp_path):
    store = _store(tmp_path)
    spec_fn = make_filter_spec_fn(store, has_confidence=True, size_col=VOLUME)
    ids, vals = [{"type": "dv-numfilter", "col": FEAT}], [[2.0, 3.0]]
    spec = spec_fn(
        "S0", ["100"], ["G1"], [0, 1], ids, vals, [0.5, 1.0], "predicted_class", ["G1"], 2.5, "above", 1, "show_only"
    )
    expected = build_filter_spec(
        "S0",
        [100],
        ["G1"],
        [0, 1],
        [(FEAT, 2.0, 3.0)],
        [0.5, 1.0],
        cat_filter=("predicted_class", ["G1"]),
        outlier_factor=2.5,
        outlier_direction="above",
        min_track_length=1,
        qc_invert=True,
        numeric_bounds={FEAT: store.column_range(FEAT)},
    )
    assert spec == expected


@pytest.mark.unit
def test_make_filter_spec_fn_drops_confidence_and_size_rule_the_project_lacks(tmp_path):
    store = _store(tmp_path)
    spec = make_filter_spec_fn(store, has_confidence=False, size_col=None)(
        "S0", None, [], [0, 1], [], [], [0.5, 1.0], None, [], 2.5, "above"
    )
    unfiltered = make_filter_spec_fn(store, has_confidence=False, size_col=None)(
        "S0", None, [], [0, 1], [], [], None, None, []
    )
    assert spec == unfiltered


@pytest.mark.unit
def test_make_axis_context_fn_judges_tracking_per_scene(tmp_path):
    store = _store(tmp_path)
    axis_ctx = make_axis_context_fn(
        store, store.all_columns(), store.numeric_feature_columns(), store.categorical_columns()
    )
    actx = axis_ctx("S0")
    assert isinstance(actx, AxisContext) and actx.tracked is True and actx.class_col == "predicted_class"
    assert axis_ctx("no-such-scene").tracked is False


def _swapping_context(tmp_path: Path, before: dict, after: dict):
    """A viewer context over a store proxy that serves ``_store(**before)`` at launch, and the swap
    to ``_store(**after)`` an in-session rebuild makes (a classifier run picked, a plate map saved)."""
    from bfs2.ui.dashboard.app import build_viewer_context
    from bfs2.ui.dashboard.launch import _StoreProxy

    proxy = _StoreProxy(_store(tmp_path / "before", **before))
    vctx = build_viewer_context(proxy, DashboardConfig(project_root=str(tmp_path / "before"), session_id="s"))
    return vctx, lambda: proxy.swap(_store(tmp_path / "after", **after))


@pytest.mark.unit
def test_the_axis_rules_follow_a_classifier_run_picked_after_launch(tmp_path):
    """Regression: the axis context kept the launch's has_predictions, so a classifier run picked in the
    session never became a bar's X or a distribution chart's colour."""
    vctx, swap = _swapping_context(tmp_path, {"classified": False}, {})
    before = vctx.axis_context_fn("S0")
    assert before.class_col is None and "predicted_class" not in before.group_cols
    swap()
    after = vctx.axis_context_fn("S0")
    assert after.class_col == "predicted_class" and "predicted_class" in after.group_cols


@pytest.mark.unit
@needs_dash
def test_the_add_panel_menu_is_built_from_the_stores_traits(tmp_path):
    """Regression: the Add-panel menu took the launch-time traits, so a menu built after a store swap
    kept stacked_area disabled although a classifier run now fills predicted_class."""
    from bfs2.ui.dashboard import panels

    vctx, swap = _swapping_context(tmp_path, {"classified": False}, {})
    swap()
    toolbar, _grid = panels.components(vctx)
    item = next(
        c
        for c in _walk_components(toolbar)
        if getattr(c, "id", None) == {"type": "dv-palette-add", "ptype": "stacked_area"}
    )
    assert item.disabled is False and item.style == {}


def _walk_components(node):
    yield node
    children = getattr(node, "children", None)
    for child in children if isinstance(children, (list, tuple)) else [children]:
        if child is not None and hasattr(child, "to_plotly_json"):
            yield from _walk_components(child)


@pytest.mark.unit
@needs_dash
def test_the_chart_type_menu_follows_the_stores_traits(tmp_path):
    """The rail's chart-type menu re-reads the traits on dv-store-rev (stacked_area enabled by a run)."""
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.launch import _StoreProxy
    from tests.test_ui.test_dashboard_app import _registered_callback

    proxy = _StoreProxy(_store(tmp_path / "before", classified=False))
    build_dash_app(proxy, DashboardConfig(project_root=str(tmp_path / "before"), session_id="s"))
    menu = _registered_callback("dv-chart-type.data")

    def stacked(data):
        return next(o for o in data if o["value"] == "stacked_area")

    assert stacked(menu(None, 0)).get("disabled")
    proxy.swap(_store(tmp_path / "after"))
    assert not stacked(menu(None, 1)).get("disabled")


@pytest.mark.unit
def test_push_to_napari_is_bound_to_the_config(tmp_path):
    from bfs2.ui.dashboard.selection import _push_to_napari

    vctx = _context(tmp_path)
    assert vctx.push_to_napari.func is _push_to_napari
    assert vctx.push_to_napari.args == (vctx.cfg,)


@pytest.mark.unit
@needs_dash
def test_view_config_outputs_returns_the_load_outputs_in_order(tmp_path):
    from dash import no_update

    vctx = _context(tmp_path)
    config = {
        "filters_version": 2,
        "filters": {
            "chart_type": "box",
            "three_d_timepoint": 99,
            "primary_classifier": "gone",
            "lineage_view": LINEAGE_VIEW_FULL_TREE,
        },
        "layout": [{"i": "panel-chart", "type": "chart", "x": 0, "y": 0, "w": 12, "h": 12}],
    }
    out = view_config_outputs(vctx, config, force_even=True, label="Test view")
    # The scalars, the pending category values, the rows' restore list and the two
    # predicate lists they publish, then panels, layout, notice text and hide.
    assert len(out) == len(_LOAD_ORDER) + 8
    values = dict(zip(_LOAD_ORDER, out, strict=False))
    assert values["chart_type"] == "box"
    assert values["three_d_timepoint"] == vctx.tp_max  # clamped onto the project's range
    assert values["primary_classifier"] is no_update  # a run the project no longer has
    assert values["lineage_view"] == LINEAGE_VIEW_FULL_TREE
    panels_out, layout_out, notice, hide = out[-4:]
    assert [p["id"] for p in panels_out] == ["panel-chart", "panel-lineage"]
    assert {g["i"] for g in layout_out} == {"panel-chart", "panel-lineage"}
    assert (notice, hide) == ("", True)


@pytest.mark.unit
@needs_dash
def test_initial_rows_open_untouched_feature_rows(tmp_path):
    from bfs2.ui.dashboard.filter_rows import fr_id, initial_rows

    rows = initial_rows(_store(tmp_path), "dvfr", [FEAT])
    assert [r.id for r in rows] == [fr_id("row", "dvfr", col=FEAT)]
    assert _norm_id(fr_id("min", "dvfr", col=FEAT)) in _layout_ids(rows, set())
    assert initial_rows(_store(tmp_path), "dvfr", []) == []


@pytest.mark.unit
@needs_dash
def test_make_panel_wrapper_builds_primary_and_extra_panels(tmp_path):
    from bfs2.ui.dashboard.panels import make_panel_wrapper

    wrapper = make_panel_wrapper(_context(tmp_path))
    ids = set()
    for panel in ({"id": "panel-chart"}, {"id": "panel-lineage"}, {"id": "panel-1", "type": "scatter"}):
        item = wrapper(panel)
        assert item.id == panel["id"]
        _layout_ids(item, ids)
    assert {"dv-chart", "dv-lineage", _norm_id({"type": "dv-panel-graph", "panel": "panel-1"})} <= ids


@pytest.mark.unit
@needs_dash
def test_components_return_the_layout_pieces(tmp_path):
    from bfs2.ui.dashboard import (
        context_menu,
        filter_chips,
        fit_panel,
        header,
        kpi_row,
        panels,
        rail,
        view_config,
    )

    vctx = _context(tmp_path)
    assert [c.id for c in rail.components(vctx)] == ["dv-navbar"]
    assert [c.id for c in kpi_row.components(vctx)] == ["dv-kpi-strip"]
    assert {"dv-kpis", "dv-kpi-settings", "dv-kpi-cards"} <= _layout_ids(kpi_row.components(vctx), set())
    assert [c.id for c in view_config.components(vctx)] == ["dv-preset-notice"]
    assert [c.id for c in context_menu.components(vctx)] == ["dv-context-menu"]
    assert [c.id for c in filter_chips.components(vctx)] == ["dv-filter-chipbar"]
    toolbar, grid_card = panels.components(vctx)
    assert grid_card.id == "dv-grid-card" and "dv-add-menu-target" in _layout_ids(toolbar, set())
    assert "dv-fit-status" in _layout_ids(fit_panel.components(vctx), set())
    assert "dv-preset-select" in _layout_ids(header.components(vctx), set())
