"""Saved views carry the filter rows (filters_version 2), and the rail's v2 filter wiring.

A view saves its feature filter rows as FilterSpec v2 numeric predicates and its
category rows under ``filters.categorical``; a view saved with the v1 slider map
(``numeric_filters: {col: [lo, hi]}``) or the v1 single category filter loads into
rows that keep the same objects.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.store_filters import QC_EDGE, QC_SHORT_TRACK, QC_SIZE_OUTLIER, NumericPredicate, QCPredicate
from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.ui.dashboard.filter_spec_builder import make_filter_spec_fn, supported_qc_flags
from bfs2.ui.dashboard.filter_state import NumericRow
from bfs2.ui.dashboard.modes import MODE_SPECS
from bfs2.ui.dashboard.rail import BROWSE_TARGETS, browse_targets_ctx, qc_badge
from bfs2.ui.dashboard.view_config import (
    filter_rows_from_view_config,
    published_filter_rows,
    serialize_view_config,
    v1_numeric_windows,
    view_rows_outputs,
)
from tests.test_ui.test_dashboard_app import _HAS_DASH

pytestmark = pytest.mark.unit
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

VOL = "gpu_volume_um3_C0_nuclei"
MEAN = "gpu_int_mean_C0_nuclei"
RANGES = {VOL: (10.0, 49.0), MEAN: (0.0, 100.0)}


def _range(column: str) -> tuple[float, float]:
    return RANGES[column]


def _row(column, lo=None, hi=None, **kw) -> dict:
    return {"column": column, "lo": lo, "hi": hi, "mode": "value", "include_missing": False, "invert": False, **kw}


# ---------------------------------------------------------------- serialize
def test_serialize_saves_rows_and_the_v1_map_readers_still_use():
    rows = [_row(VOL, 20.0), _row(MEAN, 10.0, 40.0, invert=True), _row(MEAN, 5.0, mode="percentile")]
    cats = [{"column": "predicted_class", "values": ["G1"], "exclude": True}, {"column": "c", "values": []}]
    cfg = serialize_view_config([], None, {}, rows, category_filters=cats, column_range=_range)
    assert cfg["filters"]["numeric"] == rows
    assert cfg["filters"]["categorical"] == [{"column": "predicted_class", "values": ["G1"], "exclude": True}]
    # Only the plain value row has a v1 window; its open side is the column's end.
    assert cfg["filters"]["numeric_filters"] == {VOL: [20.0, 49.0]}
    assert v1_numeric_windows([NumericRow(VOL)], _range) == []


def test_filter_rows_round_trip_through_a_saved_view():
    rows = [_row(VOL, 20.0), _row(MEAN, 25.0, 75.0, mode="percentile", include_missing=True)]
    cats = [{"column": "predicted_class", "values": ["G1", "S"], "exclude": False}]
    cfg = serialize_view_config([], None, {}, rows, category_filters=cats)
    restored, dropped = filter_rows_from_view_config(cfg, _range, [VOL, MEAN, "predicted_class"])
    assert restored == [*rows, *cats] and dropped == []


def test_a_v1_numeric_map_migrates_into_value_rows():
    # v1 applied no clause for a slider left at its ends (within half a slider step).
    v1 = {"filters": {"numeric_filters": {VOL: [20.0, 30.0], MEAN: [0.2, 99.9]}}, "filters_version": 2}
    rows, _ = filter_rows_from_view_config(v1, _range)
    assert rows == [
        {"column": VOL, "lo": 20.0, "hi": 30.0, "mode": "value", "include_missing": False, "invert": False},
        {"column": MEAN, "lo": None, "hi": None, "mode": "value", "include_missing": False, "invert": False},
    ]
    # Without the column ranges the window is kept as it is; the flat (F12) shape works too.
    flat, _ = filter_rows_from_view_config({"numeric_filters": {MEAN: [0.2, 99.9]}})
    assert flat[0]["lo"] == 0.2 and flat[0]["hi"] == 99.9
    # A view that has rows ignores a v1 map beside them.
    both = {"filters": {"numeric": [_row(VOL, 11.0)], "numeric_filters": {VOL: [20.0, 30.0]}}}
    assert filter_rows_from_view_config(both, _range)[0] == [_row(VOL, 11.0)]


def test_the_v1_category_filter_becomes_a_category_row_and_missing_columns_are_reported():
    cfg = {"filters": {"cat_filter_col": "predicted_class", "cat_filter_vals": ["G1"], "numeric": [_row("gone", 1.0)]}}
    rows, dropped = filter_rows_from_view_config(cfg, None, [VOL, "predicted_class"])
    assert rows == [{"column": "predicted_class", "values": ["G1"], "exclude": False}]
    assert dropped == ["gone"]
    none, _ = filter_rows_from_view_config({"filters": {"cat_filter_col": "(none)", "cat_filter_vals": ["G1"]}})
    assert none == []


def test_published_filter_rows_match_what_the_rebuilt_rows_publish():
    rows = [
        _row(VOL, 5.0, 60.0),  # both ends beyond the column: an untouched row publishes nothing
        _row(VOL, 30.0, 20.0),  # reversed bounds are swapped
        _row(MEAN, 25.0, None, mode="percentile"),
        {"column": "predicted_class", "values": ["G1"], "exclude": True},
        {"column": "x", "values": []},
    ]
    numeric, cats = published_filter_rows(rows, _range)
    assert numeric == [_row(VOL, 20.0, 30.0), _row(MEAN, 25.0, mode="percentile")]
    assert cats == [{"column": "predicted_class", "values": ["G1"], "exclude": True}]


@needs_dash
def test_loading_a_view_restores_rows_with_their_predicates_and_parks_the_v1_category(tmp_path):
    from dash import no_update

    from bfs2.ui.dashboard.view_config import _LOAD_ORDER, view_config_outputs
    from tests.test_ui.test_dashboard_split import FEAT, _context

    vctx = _context(tmp_path)
    config = {
        "filters": {"cat_filter_col": "predicted_class", "cat_filter_vals": ["G1"], "numeric": [_row(FEAT, 2.0)]},
        "filters_version": 2,
    }
    out = view_config_outputs(vctx, config, label="v")
    values = dict(zip(_LOAD_ORDER, out, strict=False))
    assert values["cat_filter_col"] == "(none)"  # the hidden v1 control stays empty
    pending, restore, spec, cspec = out[len(_LOAD_ORDER) : len(_LOAD_ORDER) + 4]
    category = {"column": "predicted_class", "values": ["G1"], "exclude": False}
    assert pending is no_update and restore == [_row(FEAT, 2.0), category]
    assert spec == [_row(FEAT, 2.0)] and cspec == [category]
    # A partial change without rows leaves the rows alone; a whole view clears them.
    partial = view_config_outputs(vctx, {"filters": {"chart_type": "box"}}, clear_numeric=False)
    assert partial[len(_LOAD_ORDER) + 1] is no_update
    whole = view_config_outputs(vctx, {"filters": {"chart_type": "box"}})
    assert whole[len(_LOAD_ORDER) + 1 : len(_LOAD_ORDER) + 4] == ([], [], [])


@needs_dash
def test_loading_a_view_keeps_a_filter_on_a_column_the_store_gained_after_launch(tmp_path, monkeypatch):
    # Regression: a plate map saved after launch rebuilds the store with Metadata_*
    # columns the launch-time vctx.all_cols lacks. The mode sanitizer kept a saved filter
    # on one (it reads the live columns), then the filter rows were checked against the
    # launch-time list, so the loaded view lost the filter and said the column was missing.
    from bfs2.ui.dashboard.view_config import _LOAD_ORDER, view_config_outputs
    from tests.test_ui.test_dashboard_split import _context

    vctx = _context(tmp_path)
    launch_columns = list(vctx.store.all_columns())
    assert "Metadata_Compound" not in vctx.all_cols
    monkeypatch.setattr(vctx.store, "all_columns", lambda: [*launch_columns, "Metadata_Compound"])
    category = {"column": "Metadata_Compound", "values": ["DMSO"], "exclude": False}
    out = view_config_outputs(vctx, {"filters": {"categorical": [category]}, "filters_version": 2}, label="v")
    restore, _spec, cspec = out[len(_LOAD_ORDER) + 1 : len(_LOAD_ORDER) + 4]
    assert restore == [category] and cspec == [category]
    assert "Metadata_Compound" not in out[-2]


@needs_dash
def test_view_rows_outputs_target_the_rows_restore_and_predicate_stores():
    outs = view_rows_outputs()
    assert [o.component_id["type"] for o in outs] == ["dvfr-restore", "dvfr-spec", "dvfr-cspec"]
    assert all(o.allow_duplicate for o in outs)


# ----------------------------------------------------------- mode sanitizer
def test_sanitize_drops_filter_rows_on_columns_the_project_lacks():
    from bfs2.ui.dashboard.modes import sanitize_view_config
    from tests.test_ui.test_dashboard_modes import FULL_TRACKING

    cfg = {
        "filters": {
            "numeric": [_row(VOL, 1.0), _row("gone", 2.0)],
            "categorical": [{"column": "nowhere", "values": ["a"]}],
        }
    }
    out, notes = sanitize_view_config(cfg, MODE_SPECS["tracking"], FULL_TRACKING, columns=[VOL])
    assert out["filters"]["numeric"] == [_row(VOL, 1.0)] and "categorical" not in out["filters"]
    assert notes == ["dropped columns not in this project: gone, nowhere"]


# --------------------------------------------------------- spec builder
def _store(root: Path, *, bbox: bool) -> TrackDataStore:
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {"scene_id": ["S0"] * 4, "timepoint": [0] * 4, "object_id": [1, 2, 3, 4], VOL: [10.0, 11.0, 20.0, 21.0]}
    )
    if bbox:
        for axis in "xy":
            frame[f"gpu_bbox_{axis}min_um_C0_nuclei"] = [0.0, 5.0, 5.0, 5.0]
            frame[f"gpu_bbox_{axis}max_um_C0_nuclei"] = [4.0, 9.0, 9.0, 12.0]
    frame.to_parquet(feat / "features.parquet")
    return TrackDataStore(discover_sources(root))


def test_supported_qc_flags_drop_what_the_store_cannot_judge():
    flags = [(QC_SIZE_OUTLIER, "exclude"), {"flag": QC_EDGE, "mode": "only"}, QCPredicate(QC_SHORT_TRACK)]
    assert supported_qc_flags(flags, frozenset({QC_SIZE_OUTLIER})) == [(QC_SIZE_OUTLIER, "exclude")]
    assert supported_qc_flags(flags, None) == flags
    assert supported_qc_flags(None, frozenset()) is None


def test_the_edge_rule_applies_only_where_the_store_has_boxes(tmp_path):
    with_boxes = _store(tmp_path / "a", bbox=True)
    spec = make_filter_spec_fn(with_boxes, False, VOL)(
        "S0", [], [], None, [], [], None, None, [], qc_flags=[(QC_EDGE, "exclude")]
    )
    assert [p.flag for p in spec.qc] == [QC_EDGE]
    no_boxes = _store(tmp_path / "b", bbox=False)
    spec = make_filter_spec_fn(no_boxes, False, VOL)(
        "S0", [], [], None, [], [], None, None, [], qc_flags=[(QC_EDGE, "exclude")]
    )
    assert spec.qc == ()


def test_a_typed_bound_near_the_column_end_is_applied(tmp_path):
    # Regression: the v1 slider tolerance (half of span/100) opened any rich row's bound
    # near the column's end, so typing 10.03 on a [10, 21] column filtered nothing.
    store = _store(tmp_path, bbox=False)
    fn = make_filter_spec_fn(store, False, VOL)
    spec = fn("S0", [], [], None, [], [], None, None, [], numeric_rows=[{"column": VOL, "lo": 10.03}])
    assert spec.numeric == (NumericPredicate(VOL, 10.03, None),)
    # A v1 slider row at its ends still adds no clause.
    v1 = fn("S0", [], [], None, [{"col": VOL}], [[10.0, 21.0]], None, None, [])
    assert v1.numeric_ranges == () and v1.numeric == ()


# -------------------------------------------------------------------- rail
def test_qc_badge_counts_the_edge_rule():
    assert qc_badge("off", 1, "exclude", "off") == ("off", "gray")
    assert qc_badge("off", 1, "exclude", "on") == ("hiding flagged", "orange")
    assert qc_badge("off", 1, "show_only", "on") == ("only flagged", "orange")
    assert qc_badge("off", 1, "exclude") == ("off", "gray")


@needs_dash
def test_browse_targets_write_x_and_color_and_add_to_y():
    ctx = browse_targets_ctx("store")
    assert ctx.store == "store"
    targets = ctx.browse_targets
    assert [pid for pid, _t, _m in BROWSE_TARGETS] == list(targets)
    assert targets["dv-x-browse"].component_id == "dv-x"
    assert targets["dv-y-browse"][1] == "append" and targets["dv-y-browse"][0].component_id == "dv-y"


@needs_dash
def test_rail_hides_the_edge_rule_without_boxes_and_mounts_the_filter_rows(tmp_path):
    from bfs2.ui.dashboard.app import build_dash_app
    from bfs2.ui.dashboard.context import DashboardConfig
    from tests.test_ui.test_dashboard_app import _find_deep

    for name, bbox in (("a", True), ("b", False)):
        root = tmp_path / name
        app = build_dash_app(_store(root, bbox=bbox), DashboardConfig(project_root=str(root), session_id="s"))
        edge = _find_deep(app.layout, "dv-qc-edge")
        assert edge.value == "off"
        wrapper_hidden = _edge_wrapper_hidden(app.layout)
        assert wrapper_hidden is (not bbox)
        assert _find_deep(app.layout, {"type": "dvfr-block", "pid": "dvfr"}) is not None
        assert _find_deep(app.layout, "dv-add-numfilter") is None


def _edge_wrapper_hidden(layout) -> bool:
    """Whether the Div around the edge rule is display:none (walks children and items)."""

    def walk(node, parents):
        if getattr(node, "id", None) == "dv-qc-edge":
            return parents
        kids = getattr(node, "children", None)
        kids = kids if isinstance(kids, (list, tuple)) else [kids] if kids is not None else []
        for child in [*kids, *(getattr(node, "items", None) or [])]:
            found = walk(child, [*parents, node])
            if found is not None:
                return found
        return None

    chain = walk(layout, []) or []
    return any((getattr(p, "style", None) or {}).get("display") == "none" for p in chain)
