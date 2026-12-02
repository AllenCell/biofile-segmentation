"""Right-click panel menu, default Color and X auto-adjust in the Data Viewer (P0-02).

The pure helpers are tested directly; the Dash callbacks are pulled from Dash's
global registry after ``build_dash_app`` and called outside a request.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from bfs2.analytics.track_data import TrackDataStore, discover_sources
from bfs2.ui.dashboard import app as dv
from bfs2.ui.dashboard.context import NONE_OPTION, PRIMARY_CHART_PANEL_ID, PRIMARY_LINEAGE_PANEL_ID, DashboardConfig
from bfs2.ui.dashboard.context_menu import (
    CTX_FIELDS,
    CTX_FIELDS_BY_TYPE,
    apply_ctx_edit,
    color_options_for_type,
    ctx_field_styles,
    ctx_menu_view,
    follow_rail_panels,
)
from bfs2.ui.dashboard.lineage_panel import LINEAGE_VIEW_FULL_TREE, LINEAGE_VIEW_PARENT_DAUGHTERS
from bfs2.ui.dashboard.panels import (
    CATEGORICAL_X_TYPES,
    NO_BIN,
    PRIMARY_CHART_PANEL_TYPE,
    AxisContext,
    _normalize_bin,
    axis_context,
    categorical_x_options,
    default_x_for_type,
    distribution_colors,
    effective_panel_config,
    panel_axis_seed,
    x_valid_for_type,
)

_DASH_DEPS = ("dash", "dash_mantine_components", "dash_ag_grid", "dash_iconify", "dash_dynamic_grid_layout")
_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS)
needs_dash = pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")

FEAT_A = "gpu_int_mean_C0"
FEAT_B = "gpu_int_mean_C1"
VOLUME = "gpu_volume_um3_C0"
PLATE_CATEGORICALS = ["scene_id", "scene_key", "predicted_class"]
MENU_FIELDS = ("type", "x", "y", "color", "xbin", "ybin", "unselected", "lineage_view", "follow")
FIELD_IDS = [{"type": "dv-ctx-field", "field": f} for f in MENU_FIELDS]


def _plate_ctx(*, classified: bool = True) -> AxisContext:
    """A classified (or not), untracked plate: predicted_class always exists as a column."""
    return axis_context(
        ["scene_id", "timepoint", "object_id", FEAT_A, FEAT_B, VOLUME, "scene_key", "predicted_class"],
        [FEAT_A, FEAT_B, VOLUME],
        PLATE_CATEGORICALS,
        has_predictions=classified,
        tracked=False,
    )


def _tracked_ctx(*, classified: bool = False) -> AxisContext:
    return axis_context(
        ["scene_id", "timepoint", "object_id", VOLUME, FEAT_A, "scene_key", "track_id", "predicted_class"],
        [VOLUME, FEAT_A],
        PLATE_CATEGORICALS,
        has_predictions=classified,
        tracked=True,
    )


def _rail(**kw) -> dict:
    base = {"type": "scatter", "x": FEAT_A, "y": [VOLUME], "color_by": "predicted_class"}
    base.update(kw)
    return base


def _panels() -> list[dict]:
    """The primaries as the default view stores them ({id, type} only) plus two extras."""
    return [
        {"id": PRIMARY_CHART_PANEL_ID, "type": PRIMARY_CHART_PANEL_TYPE},
        {"id": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage"},
        {"id": "panel-1", "type": "scatter", "x": None, "y": None, "color_by": None},
        {"id": "panel-2", "type": "bar", "x": "scene_key", "y": None, "color_by": None},
    ]


# ----------------------------------------------------------------- bin guard


@pytest.mark.unit
def test_normalize_bin_mode_without_value_is_unbinned():
    # Regression: picking Percentile before typing a count stored {"mode": "percentile",
    # "value": None}; compute_bin_edges then raised int(None) and the shared panel
    # callback returned HTTP 500, freezing every extra panel.
    assert _normalize_bin({"mode": "percentile", "value": None}) == NO_BIN
    assert _normalize_bin({"mode": "absolute"}) == NO_BIN


@pytest.mark.unit
@pytest.mark.parametrize("value", [0, -2, "", "abc", float("nan"), float("inf"), True])
def test_normalize_bin_rejects_unusable_values(value):
    assert _normalize_bin({"mode": "percentile", "value": value}) == NO_BIN


@pytest.mark.unit
def test_normalize_bin_keeps_a_positive_value():
    assert _normalize_bin({"mode": "absolute", "value": 2.5}) == {"mode": "absolute", "value": 2.5}


# ----------------------------------------------------------------- axis rules


@pytest.mark.unit
def test_axis_context_puts_scene_key_first_and_drops_an_unfilled_class_column():
    actx = _plate_ctx(classified=False)
    assert actx.group_cols == ("scene_key", "scene_id")
    assert actx.text_cols == ("scene_key", "scene_id", "predicted_class")
    assert actx.class_col is None
    assert _plate_ctx(classified=True).group_cols == ("scene_key", "scene_id", "predicted_class")


@pytest.mark.unit
def test_axis_context_offers_scene_key_the_store_dropped_for_cardinality():
    # A 90-scene plate: the store's categorical list (<= 50 values) has no scene_key.
    actx = axis_context(
        ["scene_key", "timepoint", VOLUME], [VOLUME], ["predicted_class"], has_predictions=True, tracked=False
    )
    assert actx.group_cols[0] == "scene_key"
    assert actx.has_timepoint is True


@pytest.mark.unit
def test_categorical_x_options_stacked_area_adds_timepoint_and_never_the_stacked_class():
    actx = _plate_ctx(classified=True)
    assert categorical_x_options("bar", actx) == ["scene_key", "scene_id", "predicted_class"]
    assert categorical_x_options("stacked_area", actx) == ["timepoint", "scene_key", "scene_id"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("chart_type", "x", "tracked", "valid"),
    [
        ("bar", FEAT_A, False, False),
        ("bar", "scene_key", False, True),
        ("box", "predicted_class", False, True),
        ("stacked_area", "timepoint", True, True),
        ("stacked_area", "predicted_class", False, False),
        ("line", FEAT_A, True, False),
        ("line", "timepoint", True, True),
        ("line", FEAT_A, False, True),  # untracked lines are drawn as points
        ("trellis", "timepoint", True, True),
        ("scatter", "scene_key", False, False),
        ("scatter", None, False, False),
        ("scatter", FEAT_A, False, True),
        ("histogram", "scene_key", False, True),
        ("scatter3d", None, True, True),
    ],
)
def test_x_valid_for_type(chart_type, x, tracked, valid):
    actx = _tracked_ctx(classified=True) if tracked else _plate_ctx(classified=True)
    assert x_valid_for_type(chart_type, x, actx) is valid


@pytest.mark.unit
def test_default_x_for_type_follows_the_defaults_table():
    plate = _plate_ctx(classified=True)
    plate_unclassified = _plate_ctx(classified=False)
    timelapse = _tracked_ctx(classified=False)
    # bar/box/violin: the class column when classified, else scene_key.
    for chart_type in ("bar", "box", "violin"):
        assert default_x_for_type(chart_type, plate) == "predicted_class"
        assert default_x_for_type(chart_type, plate_unclassified) == "scene_key"
        assert default_x_for_type(chart_type, timelapse) == "scene_key"
    # stacked_area: timepoint on tracked data, else a group column (never the class).
    assert default_x_for_type("stacked_area", timelapse) == "timepoint"
    assert default_x_for_type("stacked_area", plate) == "scene_key"
    # Per-track lines on tracked data: timepoint.
    for chart_type in ("line", "line+markers", "trellis"):
        assert default_x_for_type(chart_type, timelapse) == "timepoint"
    # Scatter: the remembered X, else timepoint on tracked data, else a feature != Y.
    assert default_x_for_type("scatter", plate, y=[FEAT_A], remembered=FEAT_B) == FEAT_B
    assert default_x_for_type("scatter", plate, y=[FEAT_A], remembered="scene_key") == FEAT_B
    assert default_x_for_type("scatter", timelapse, y=[VOLUME]) == "timepoint"
    assert default_x_for_type("scatter", plate, y=FEAT_A) == FEAT_B
    assert default_x_for_type("histogram", plate) is None


@pytest.mark.unit
def test_default_x_for_type_never_returns_a_continuous_feature_for_categorical_types():
    for actx in (_plate_ctx(), _plate_ctx(classified=False), _tracked_ctx(), _tracked_ctx(classified=True)):
        for chart_type in CATEGORICAL_X_TYPES:
            assert default_x_for_type(chart_type, actx) not in actx.numeric_cols


@pytest.mark.unit
def test_distribution_colors_are_the_columns_that_hold_values():
    # The distribution frame carries the colour column it is drawn with, so every group
    # column colours it; track_id / predicted_class only where they hold values.
    groups = ["scene_key", "scene_id"]
    assert distribution_colors(_tracked_ctx(classified=True)) == ["predicted_class", "track_id", *groups]
    assert distribution_colors(_tracked_ctx(classified=False)) == ["track_id", *groups]
    assert distribution_colors(_plate_ctx(classified=True)) == ["predicted_class", *groups]
    assert distribution_colors(_plate_ctx(classified=False)) == groups


@pytest.mark.unit
def test_distribution_colors_offer_a_dataset_and_metadata_column():
    # Regression: the menu offered a histogram/box/violin only track_id and
    # predicted_class, refused a Dataset or Metadata_* colour the chart draws, and a
    # type change onto one pinned "(none)".
    actx = axis_context(
        ["scene_id", "timepoint", "object_id", VOLUME, "scene_key", "dataset_id", "Metadata_Compound"],
        [VOLUME],
        ["scene_id", "scene_key", "dataset_id", "Metadata_Compound"],
        has_predictions=False,
        tracked=False,
    )
    assert {"dataset_id", "Metadata_Compound"} <= set(distribution_colors(actx))
    panels = [
        *_panels(),
        {"id": "panel-3", "type": "scatter", "color_by": "dataset_id"},
        {"id": "panel-4", "type": "box"},
    ]
    merged, note = apply_ctx_edit(panels, "panel-3", {"type": "histogram"}, _rail(), actx)
    assert merged[4]["type"] == "histogram" and merged[4].get("color_by") == "dataset_id" and note is None
    merged, note = apply_ctx_edit(panels, "panel-4", {"color_by": "Metadata_Compound"}, _rail(), actx)
    assert merged[5]["color_by"] == "Metadata_Compound" and note is None
    assert panel_axis_seed("histogram", _rail(color_by="dataset_id"), actx) == {}


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["histogram", "box", "violin"])
@pytest.mark.parametrize("color", ["scene_id", "scene_key"])
def test_distribution_chart_draws_a_group_column_colour(tmp_path, chart_type, color):
    pytest.importorskip("plotly")
    from bfs2.ui.dashboard.chart_spec import build_chart_spec, chart_figure

    store = _store(tmp_path, tracked=False, classified=False)
    x = "scene_key" if chart_type != "histogram" else None
    fig, _df, _agg = chart_figure(store, build_chart_spec(chart_type, x, [VOLUME], color, None, {}), None, None)
    assert len(fig.data) >= 1


@pytest.mark.unit
def test_color_options_for_type_lists_only_columns_the_chart_can_use():
    def values(chart_type, actx):
        return [o["value"] for o in color_options_for_type(chart_type, actx, PLATE_CATEGORICALS)]

    tracked = _tracked_ctx(classified=True)
    assert values("box", tracked) == [NONE_OPTION, "predicted_class", "track_id", "scene_key", "scene_id"]
    assert values("histogram", tracked) == [NONE_OPTION, "predicted_class", "track_id", "scene_key", "scene_id"]
    assert values("stacked_area", tracked) == [NONE_OPTION, *PLATE_CATEGORICALS]
    assert values("scatter", tracked) == [NONE_OPTION, "track_id", *PLATE_CATEGORICALS]
    # Untracked and unclassified: neither all-NULL column is offered.
    plate = _plate_ctx(classified=False)
    assert values("box", plate) == [NONE_OPTION, "scene_key", "scene_id"]
    assert values("scatter", plate) == [NONE_OPTION, "scene_id", "scene_key"]


# ----------------------------------------------------------------- effective config


@pytest.mark.unit
def test_effective_panel_config_follows_the_rail_for_unset_fields():
    eff = effective_panel_config({"id": "panel-1", "type": "scatter"}, _rail())
    assert eff["x"] == FEAT_A
    assert eff["y"] == [VOLUME]
    # The colour shown is the colour RENDERED (the rail's class), not "(none)".
    assert eff["color_by"] == "predicted_class"
    assert eff["x_bin"] == NO_BIN


@pytest.mark.unit
def test_primary_chart_cleared_y_is_rendered_empty_and_picking_the_rail_y_applies():
    # Regression: the main chart draws an explicit empty Y ([], a menu clear) as empty,
    # but the menu showed the rail Y and dropped picking that same Y as a no-op, so the
    # chart could not be brought back from the menu.
    panels = [{**_panels()[0], "y": []}, *_panels()[1:]]
    assert effective_panel_config(panels[0], _rail())["y"] == []
    merged, note = apply_ctx_edit(panels, PRIMARY_CHART_PANEL_ID, {"y": [VOLUME]}, _rail(), _plate_ctx())
    assert merged[0]["y"] == [VOLUME] and note is None
    # An extra panel still renders the rail Y for an empty override (_extra_panel_args).
    assert effective_panel_config({"id": "panel-1", "type": "scatter", "y": []}, _rail())["y"] == [VOLUME]


@pytest.mark.unit
def test_effective_panel_config_types():
    rail = _rail(type="box")
    assert effective_panel_config({"id": PRIMARY_CHART_PANEL_ID, "type": "chart"}, rail)["type"] == "box"
    assert effective_panel_config({"id": "panel-1", "type": None}, rail)["type"] == "line"
    assert effective_panel_config({"id": "panel-9", "type": "lineage"}, rail)["type"] == "lineage"


@pytest.mark.unit
def test_effective_panel_config_keeps_an_explicit_none_colour():
    eff = effective_panel_config({"id": "panel-1", "type": "scatter", "color_by": NONE_OPTION}, _rail())
    assert eff["color_by"] == NONE_OPTION
    assert effective_panel_config({"id": "p", "type": "scatter"}, _rail(color_by=None))["color_by"] == NONE_OPTION


# ----------------------------------------------------------------- apply_ctx_edit


@pytest.mark.unit
def test_ctx_edit_only_touches_target_panel():
    # Regression (ship-blocker 6): the old callback normalized EVERY panel with the
    # rail values, stamping the rail X/Y/Color into the primaries, so one edit froze
    # the main chart against the rail.
    panels = _panels()
    merged, note = apply_ctx_edit(panels, "panel-1", {"color_by": "scene_key"}, _rail(), _plate_ctx())
    assert note is None
    assert merged[0] == panels[0]
    assert merged[1] == panels[1]
    assert merged[3] == panels[3]
    assert merged[2]["color_by"] == "scene_key"
    assert merged[2]["x"] is None
    assert merged[2]["y"] is None


@pytest.mark.unit
def test_ctx_color_edit_leaves_primary_x_unset():
    merged, _ = apply_ctx_edit(_panels(), PRIMARY_CHART_PANEL_ID, {"color_by": "scene_key"}, _rail(), _plate_ctx())
    primary = merged[0]
    assert primary["color_by"] == "scene_key"
    assert primary.get("x") is None
    assert primary.get("y") is None
    assert primary["type"] == PRIMARY_CHART_PANEL_TYPE


@pytest.mark.unit
def test_ctx_none_colour_applies_over_a_rail_class():
    # Regression (P1): "(none)" equalled the old baseline and was dropped, so a panel
    # coloured by the rail class could never be uncoloured from its menu.
    merged, _ = apply_ctx_edit(_panels(), "panel-1", {"color_by": NONE_OPTION}, _rail(), _plate_ctx())
    assert merged[2]["color_by"] == NONE_OPTION
    merged, _ = apply_ctx_edit(_panels(), "panel-1", {"color_by": None}, _rail(), _plate_ctx())
    assert merged[2]["color_by"] == NONE_OPTION


@pytest.mark.unit
def test_seed_echo_is_noop():
    # The menu is seeded with the effective values when it opens; that echo must pin nothing.
    rail = _rail()
    for edit in (
        {"type": "scatter"},
        {"x": FEAT_A},
        {"y": [VOLUME]},
        {"color_by": "predicted_class"},
        {"x_bin": {"mode": "none", "value": None}},
    ):
        assert apply_ctx_edit(_panels(), "panel-1", edit, rail, _plate_ctx()) == (None, None), edit
    # The primary shows the RAIL chart type; echoing it back is not a type change.
    assert apply_ctx_edit(_panels(), PRIMARY_CHART_PANEL_ID, {"type": "scatter"}, rail, _plate_ctx()) == (
        None,
        None,
    )


@pytest.mark.unit
def test_ctx_bin_mode_before_value_changes_nothing_then_value_bins():
    panels = _panels()
    assert apply_ctx_edit(
        panels, "panel-1", {"x_bin": {"mode": "percentile", "value": None}}, _rail(), _plate_ctx()
    ) == (
        None,
        None,
    )
    merged, _ = apply_ctx_edit(panels, "panel-1", {"x_bin": {"mode": "percentile", "value": 4}}, _rail(), _plate_ctx())
    assert merged[2]["x_bin"] == {"mode": "percentile", "value": 4}


@pytest.mark.unit
def test_ctx_type_change_repicks_a_categorical_x():
    merged, _ = apply_ctx_edit(_panels(), "panel-1", {"type": "bar"}, _rail(), _plate_ctx(classified=True))
    assert merged[2]["type"] == "bar"
    assert merged[2]["x"] == "predicted_class"
    merged, _ = apply_ctx_edit(_panels(), "panel-1", {"type": "stacked_area"}, _rail(), _plate_ctx(classified=False))
    assert merged[2]["x"] == "scene_key"


@pytest.mark.unit
def test_ctx_type_back_to_scatter_releases_the_pinned_x_to_the_rail():
    # panel-2 is a bar pinned to scene_key; as a scatter it follows the rail feature again.
    merged, _ = apply_ctx_edit(_panels(), "panel-2", {"type": "scatter"}, _rail(), _plate_ctx())
    assert merged[3]["type"] == "scatter"
    assert merged[3]["x"] is None
    # When the rail X does not suit either, a default feature is pinned instead.
    merged, _ = apply_ctx_edit(_panels(), "panel-2", {"type": "scatter"}, _rail(x="scene_key"), _plate_ctx())
    assert merged[3]["x"] == FEAT_A  # the first feature that is not the Y


@pytest.mark.unit
def test_ctx_box_refuses_an_all_null_colour():
    # A box coloured by a group column draws it (the distribution frame carries it).
    panels = [*_panels(), {"id": "panel-3", "type": "box", "color_by": "predicted_class"}]
    merged, note = apply_ctx_edit(panels, "panel-3", {"color_by": "scene_key"}, _rail(), _plate_ctx())
    assert merged[4]["color_by"] == "scene_key"
    assert note is None
    # track_id is carried but all NULL on an untracked plate: refused there.
    merged, note = apply_ctx_edit(panels, "panel-3", {"color_by": "track_id"}, _rail(), _plate_ctx())
    assert merged is None
    assert "track_id" in note
    merged, note = apply_ctx_edit(panels, "panel-3", {"color_by": "track_id"}, _rail(), _tracked_ctx())
    assert merged[4]["color_by"] == "track_id"
    assert note is None


@pytest.mark.unit
def test_ctx_type_to_violin_pins_none_when_the_colour_is_unsupported():
    panels = _panels()
    panels[2] = {**panels[2], "color_by": "track_id"}
    merged, note = apply_ctx_edit(panels, "panel-1", {"type": "violin"}, _rail(), _plate_ctx())
    assert merged[2]["type"] == "violin"
    assert merged[2]["color_by"] == NONE_OPTION
    assert "violin" in note
    # A panel following an unsupported rail colour is pinned too.
    merged, note = apply_ctx_edit(_panels(), "panel-1", {"type": "box"}, _rail(color_by="track_id"), _plate_ctx())
    assert merged[2]["color_by"] == NONE_OPTION
    assert note


@pytest.mark.unit
def test_ctx_lineage_panel_takes_no_axis_edits():
    assert apply_ctx_edit(_panels(), PRIMARY_LINEAGE_PANEL_ID, {"type": "bar"}, _rail(), _plate_ctx()) == (
        None,
        None,
    )
    assert apply_ctx_edit(_panels(), "missing", {"x": FEAT_B}, _rail(), _plate_ctx()) == (None, None)


# ----------------------------------------------------------------- follow rail / seeds


@pytest.mark.unit
def test_follow_rail_clears_overrides():
    panels = _panels()
    panels[0] = {
        "id": PRIMARY_CHART_PANEL_ID,
        "type": "box",
        "x": "scene_key",
        "y": [FEAT_B],
        "color_by": NONE_OPTION,
        "x_bin": {"mode": "percentile", "value": 3},
    }
    merged = follow_rail_panels(panels, PRIMARY_CHART_PANEL_ID, _rail(), _plate_ctx())
    primary = merged[0]
    assert primary["type"] == PRIMARY_CHART_PANEL_TYPE
    assert primary["x"] is None and primary["y"] is None and primary["color_by"] is None
    # Bins have no rail control and are kept.
    assert primary["x_bin"] == {"mode": "percentile", "value": 3}
    assert merged[1:] == panels[1:]


@pytest.mark.unit
def test_follow_rail_repins_what_the_rail_cannot_drive():
    panels = _panels()
    panels[3] = {**panels[3], "x": "scene_id", "color_by": NONE_OPTION}
    merged = follow_rail_panels(panels, "panel-2", _rail(), _plate_ctx(classified=True))
    assert merged[3]["x"] == "predicted_class"
    assert merged[3]["color_by"] is None


@pytest.mark.unit
def test_follow_rail_noop_and_lineage_return_none():
    assert follow_rail_panels(_panels(), "panel-1", _rail(), _plate_ctx()) is None
    assert follow_rail_panels(_panels(), PRIMARY_LINEAGE_PANEL_ID, _rail(), _plate_ctx()) is None
    assert follow_rail_panels(_panels(), "missing", _rail(), _plate_ctx()) is None


@pytest.mark.unit
def test_panel_axis_seed_pins_only_what_the_rail_cannot_drive():
    plate = _plate_ctx(classified=True)
    assert panel_axis_seed("bar", _rail(), plate) == {"x": "predicted_class"}
    assert panel_axis_seed("stacked_area", _rail(), plate) == {"x": "scene_key"}
    assert panel_axis_seed("scatter", _rail(), plate) == {}
    assert panel_axis_seed("histogram", _rail(color_by="track_id"), plate) == {"color_by": NONE_OPTION}
    assert panel_axis_seed("histogram", _rail(color_by="scene_key"), plate) == {}
    assert panel_axis_seed("line", _rail(x=FEAT_A), _tracked_ctx()) == {"x": "timepoint"}
    assert panel_axis_seed("lineage", _rail(), plate) == {}
    assert panel_axis_seed("table", _rail(), plate) == {}


# ----------------------------------------------------------------- menu view


@pytest.mark.unit
def test_ctx_menu_view_shows_only_the_fields_a_type_uses():
    actx = _plate_ctx(classified=True)
    all_cols = ["scene_id", "timepoint", FEAT_A, VOLUME, "scene_key", "predicted_class"]
    bar = ctx_menu_view({"id": "p", "type": "bar", "x": "scene_key"}, _rail(), actx, all_cols, PLATE_CATEGORICALS)
    assert "xbin" not in bar["fields"]
    assert [o["value"] for o in bar["x_data"]] == ["scene_key", "scene_id", "predicted_class"]
    scatter = ctx_menu_view({"id": "p", "type": "scatter"}, _rail(), actx, all_cols, PLATE_CATEGORICALS)
    assert [o["value"] for o in scatter["x_data"]] == all_cols
    assert {"xbin", "ybin", "follow"} <= set(scatter["fields"])
    lineage = ctx_menu_view({"id": "p", "type": "lineage"}, _rail(), actx, all_cols, PLATE_CATEGORICALS)
    assert lineage["fields"] == ("lineage_view",)
    assert "x" not in CTX_FIELDS_BY_TYPE["histogram"]
    assert CTX_FIELDS_BY_TYPE["scatter3d"] == ("type", "color", "unselected", "follow")


@pytest.mark.unit
def test_ctx_menu_view_keeps_the_rendered_values_in_the_option_lists():
    # A DMC Select clears a value missing from its data and fires a change, so the
    # rendered X/colour must stay listed or opening the menu pins a phantom edit.
    all_cols = ["scene_id", "timepoint", FEAT_A, VOLUME, "scene_key", "predicted_class"]
    view = ctx_menu_view(
        {"id": "p", "type": "box"}, _rail(color_by="scene_id"), _plate_ctx(), all_cols, PLATE_CATEGORICALS
    )
    assert view["x"] == FEAT_A
    assert FEAT_A in [o["value"] for o in view["x_data"]]
    assert "scene_id" in [o["value"] for o in view["color_data"]]


@pytest.mark.unit
def test_ctx_cleared_x_on_an_unset_panel_is_a_noop():
    assert apply_ctx_edit(_panels(), "panel-1", {"x": None}, _rail(), _plate_ctx()) == (None, None)
    merged, _ = apply_ctx_edit(_panels(), "panel-2", {"x": None}, _rail(), _plate_ctx())
    assert merged[3]["x"] is None


@pytest.mark.unit
def test_ctx_menu_view_never_offers_an_all_null_class_colour():
    all_cols = ["scene_id", "timepoint", FEAT_A, VOLUME, "scene_key", "predicted_class"]
    for ptype in ("scatter", "box"):
        view = ctx_menu_view(
            {"id": "p", "type": ptype}, _rail(color_by=None), _tracked_ctx(), all_cols, PLATE_CATEGORICALS
        )
        assert "predicted_class" not in [o["value"] for o in view["color_data"]], ptype


@pytest.mark.unit
def test_ctx_field_styles_hide_unused_fields():
    styles = ctx_field_styles(("type", "x"), FIELD_IDS)
    shown = [fid["field"] for fid, st in zip(FIELD_IDS, styles, strict=True) if st == {}]
    assert shown == ["type", "x"]
    assert all(
        st == {"display": "none"} for fid, st in zip(FIELD_IDS, styles, strict=True) if fid["field"] not in shown
    )
    assert ctx_field_styles(("type",), None) == []


# ----------------------------------------------------------------- Dash wiring


def _store(root: Path, *, tracked: bool, classified: bool) -> TrackDataStore:
    pytest.importorskip("duckdb")  # the store's merged table; the pure-helper tests above need no store
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            VOLUME: [10.0, 11.0, 20.0, 21.0],
            FEAT_A: [1.0, 2.0, 3.0, 4.0],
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


def _build(tmp_path: Path, *, tracked: bool = True, classified: bool = True):
    store = _store(tmp_path, tracked=tracked, classified=classified)
    return dv.build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))


def _find(node, comp_id):
    if getattr(node, "id", None) == comp_id:
        return node
    children = getattr(node, "children", None)
    if children is None:
        return None
    for child in children if isinstance(children, (list, tuple)) else [children]:
        found = _find(child, comp_id)
        if found is not None:
            return found
    return None


def _callback(*output_parts: str):
    """The inner closure of the registered callback whose output key holds every part."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    key = next(k for k in GLOBAL_CALLBACK_MAP if all(part in k for part in output_parts))
    return GLOBAL_CALLBACK_MAP[key]["callback"].__wrapped__


def _call(fn, prop_id: str, *args):
    """Call a callback closure with ``ctx.triggered`` set to ``prop_id`` (outside a request)."""
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop_id, "value": None}]))
    try:
        return fn(*args)
    finally:
        context_value.reset(token)


def _apply_cb():
    return _callback("dv-ctx-note.children@", "dv-ctx-x.data@")


def _populate_cb():
    return _callback("dv-ctx-type.value", "dv-ctx-note.children")


@pytest.mark.unit
@needs_dash
def test_default_color_is_none_without_a_classifier_run(tmp_path):
    # Regression: predicted_class always exists (all NULL without predictions), so the
    # default Color was that empty column: bar drew nothing, stacked_area "No data".
    app = _build(tmp_path, tracked=True, classified=False)
    assert _find(app.layout, "dv-color").value == NONE_OPTION


@pytest.mark.unit
@needs_dash
def test_default_color_is_the_class_with_a_classifier_run(tmp_path):
    app = _build(tmp_path, tracked=True, classified=True)
    assert _find(app.layout, "dv-color").value == "predicted_class"


@pytest.mark.unit
@needs_dash
def test_context_menu_wraps_each_field_and_offers_follow_rail(tmp_path):
    app = _build(tmp_path)
    menu = _find(app.layout, "dv-context-menu")
    assert CTX_FIELDS == MENU_FIELDS
    for field in MENU_FIELDS:
        assert _find(menu, {"type": "dv-ctx-field", "field": field}) is not None, field
    for cid in ("dv-ctx-follow-rail", "dv-ctx-note", "dv-ctx-lineage-view"):
        assert _find(menu, cid) is not None, cid
    assert _find(menu, "dv-ctx-color").clearable is False
    assert _find(app.layout, "dv-x-scatter-memory") is not None


@pytest.mark.unit
@needs_dash
def test_apply_ctx_config_callback_edits_only_the_target(tmp_path):
    _build(tmp_path)
    panels = _panels()
    out = _call(
        _apply_cb(),
        "dv-ctx-color.value",
        *(None, None, None, NONE_OPTION, "none", None, "none", None),
        PRIMARY_CHART_PANEL_ID,
        panels,
        "timepoint",
        [VOLUME],
        "predicted_class",
        "line",
        "S0",
        FIELD_IDS,
    )
    merged = out[0]
    assert merged[0] == {**panels[0], "color_by": NONE_OPTION}
    assert merged[1:] == panels[1:]
    assert out[6] == ""


@pytest.mark.unit
@needs_dash
def test_apply_ctx_config_type_change_refreshes_the_menu(tmp_path):
    _build(tmp_path)
    out = _call(
        _apply_cb(),
        "dv-ctx-type.value",
        *("bar", None, None, None, "none", None, "none", None),
        "panel-1",
        _panels(),
        FEAT_A,
        [VOLUME],
        "predicted_class",
        "scatter",
        "S0",
        FIELD_IDS,
    )
    assert out[0][2]["type"] == "bar"
    assert out[0][2]["x"] == "predicted_class"
    assert out[1] == "predicted_class"
    assert NONE_OPTION not in [o["value"] for o in out[2]]
    shown = {fid["field"] for fid, st in zip(FIELD_IDS, out[5], strict=True) if st == {}}
    assert shown == set(CTX_FIELDS_BY_TYPE["bar"])


@pytest.mark.unit
@needs_dash
def test_apply_ctx_config_echo_and_refused_colour(tmp_path):
    from dash import no_update

    _build(tmp_path, tracked=False)
    panels = [*_panels(), {"id": "panel-3", "type": "box"}]
    rail = (FEAT_A, [VOLUME], "predicted_class", "scatter", "S0", FIELD_IDS)
    echo = _call(
        _apply_cb(),
        "dv-ctx-color.value",
        *(None, None, None, "predicted_class", "none", None, "none", None),
        "panel-3",
        panels,
        *rail,
    )
    assert echo[0] is no_update
    refused = _call(
        _apply_cb(),
        "dv-ctx-color.value",
        *(None, None, None, "track_id", "none", None, "none", None),
        "panel-3",
        panels,
        *rail,
    )
    assert refused[0] is no_update
    assert refused[3] == "predicted_class"  # the menu goes back to what the box renders
    assert "track_id" in refused[6]  # all NULL without tracking


@pytest.mark.unit
@needs_dash
def test_populate_ctx_config_preloads_effective_values(tmp_path):
    # Regression (P1): the menu showed "(none)" for an extra panel that rendered the
    # rail colour predicted_class.
    _build(tmp_path)
    out = _call(
        _populate_cb(),
        "dv-ctx-panel.data",
        "panel-1",
        None,
        _panels(),
        FEAT_A,
        [VOLUME],
        "predicted_class",
        "scatter",
        "S0",
        FIELD_IDS,
    )
    assert out[0] == "scatter"
    assert out[1] == FEAT_A
    assert out[3] == [VOLUME]
    assert out[4] == "predicted_class"
    shown = {fid["field"] for fid, st in zip(FIELD_IDS, out[10], strict=True) if st == {}}
    assert shown == set(CTX_FIELDS_BY_TYPE["scatter"])
    from dash import no_update

    assert out[12] is no_update


@pytest.mark.unit
@needs_dash
def test_populate_ctx_config_lineage_menu_and_follow_rail(tmp_path):
    from dash import no_update

    _build(tmp_path)
    rail = (FEAT_A, [VOLUME], "predicted_class", "scatter", "S0", FIELD_IDS)
    lineage = _call(_populate_cb(), "dv-ctx-panel.data", PRIMARY_LINEAGE_PANEL_ID, None, _panels(), *rail)
    assert lineage[0] is no_update  # no chart type list for a lineage panel
    shown = {fid["field"] for fid, st in zip(FIELD_IDS, lineage[10], strict=True) if st == {}}
    assert shown == {"lineage_view"}
    panels = _panels()
    panels[0] = {**panels[0], "x": "scene_key", "color_by": NONE_OPTION}
    follow = _call(_populate_cb(), "dv-ctx-follow-rail.n_clicks", PRIMARY_CHART_PANEL_ID, 1, panels, *rail)
    assert follow[12][0]["x"] is None
    assert follow[12][0]["color_by"] is None
    assert follow[1] == FEAT_A
    assert follow[4] == "predicted_class"


@pytest.mark.unit
@needs_dash
def test_add_palette_panel_seeds_a_categorical_x_for_bar(tmp_path):
    _build(tmp_path, tracked=False, classified=False)
    fn = _callback("dv-panels.data@", "dv-panel-seq.data")
    trig = '{"ptype":"bar","type":"dv-palette-add"}.n_clicks'
    panels, seq = _call(fn, trig, [1], _panels(), 0, [], FEAT_A, [VOLUME], NONE_OPTION, "S0")
    assert seq == 1
    assert panels[-1]["type"] == "bar"
    assert panels[-1]["x"] == "scene_key"
    trig = '{"ptype":"scatter","type":"dv-palette-add"}.n_clicks'
    panels, _ = _call(fn, trig, [1], _panels(), 1, [], FEAT_A, [VOLUME], NONE_OPTION, "S0")
    assert panels[-1]["x"] is None  # a scatter keeps following the rail X


@pytest.mark.unit
@needs_dash
def test_menu_mirrors_write_back_only_real_changes(tmp_path):
    from dash import no_update

    _build(tmp_path)
    unselected = _callback("dv-3d-show-unselected.checked@", "dv-3d-unselected-opacity.value@")
    assert _call(unselected, "dv-ctx-show-unselected.checked", False, 0.3, False, 0.3) == (no_update, no_update)
    assert _call(unselected, "dv-ctx-show-unselected.checked", True, 0.3, False, 0.3) == (True, no_update)
    lineage_view = _callback("dv-lineage-view.value@")
    assert (
        _call(
            lineage_view,
            "dv-ctx-lineage-view.value",
            LINEAGE_VIEW_PARENT_DAUGHTERS,
            LINEAGE_VIEW_PARENT_DAUGHTERS,
        )
        is no_update
    )
    assert (
        _call(lineage_view, "dv-ctx-lineage-view.value", LINEAGE_VIEW_FULL_TREE, LINEAGE_VIEW_PARENT_DAUGHTERS)
        == LINEAGE_VIEW_FULL_TREE
    )
