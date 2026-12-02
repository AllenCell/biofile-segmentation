"""Unit tests for the Data Viewer view-mode registry (bfs2.ui.dashboard.modes)."""

from __future__ import annotations

import copy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from bfs2.analytics.dataset_traits import DatasetTraits
from bfs2.analytics.track_plots import CHART_TYPES, DOSE_RESPONSE_CHART, POPULATION_CHART_TYPE
from bfs2.ui.dashboard.context import NONE_OPTION, PRIMARY_CHART_PANEL_ID, PRIMARY_LINEAGE_PANEL_ID
from bfs2.ui.dashboard.modes import (
    ALL_SCENES,
    AUTO_MODE,
    CONTROL_RAIL_KEYS,
    DEFAULT_PRESET_NAME,
    MODE_SPECS,
    RAIL_KEYS,
    VIEW_CONFIG_SCHEMA,
    VIEW_MODES,
    AxisContext,
    adaptation_notice,
    allowed_chart_types,
    allowed_panel_types,
    default_preset_key,
    default_view_config,
    detect_mode,
    field_visibility,
    is_default_preset_name,
    mode_options,
    mode_unavailable_reason,
    offered_scene,
    resolve_axes,
    resolve_mode,
    sanitize_view_config,
    subtitle_text,
)
from bfs2.ui.dashboard.panels import (
    GRID_COLS,
    PANEL_CLASSIFIER_DEFAULT,
    PANEL_TYPES,
    PRIMARY_CHART_PANEL_TYPE,
    even_tile_layout,
)
from bfs2.ui.dashboard.view_config import (
    PRESET_CONTROL_KEYS,
    extra_panels_from_view_config,
    filters_from_view_config,
    layout_from_view_config,
    panels_from_view_config,
    serialize_view_config,
)

pytestmark = pytest.mark.unit

VOL = "gpu_volume_um3_C1_nuclei"
INT0 = "gpu_int_mean_C0_nuclei"
INT1 = "gpu_int_mean_C1_nuclei"
NUMERIC = (VOL, INT0, INT1)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _traits(**overrides) -> DatasetTraits:
    base = {
        "n_objects": 338,
        "n_scenes": 1,
        "max_timepoints": 1,
        "tracked_scenes": 0,
        "n_tracks": 0,
        "has_lineage": False,
        "has_predictions": False,
        "has_confidence": False,
        "is_3d": True,
        "size_col": VOL,
        "well_col": None,
        "group_cols": ("scene_key",),
        "class_cols": (),
    }
    base.update(overrides)
    return DatasetTraits(**base)


# Probe-derived traits for the real test projects named in the design.
TRACKING = _traits(
    n_objects=4963, max_timepoints=30, tracked_scenes=1, n_tracks=393, has_lineage=True, group_cols=("scene_key",)
)
PLATE = _traits(
    n_objects=9815,
    n_scenes=25,
    has_predictions=True,
    has_confidence=True,
    class_cols=("predicted_class",),
)
PLATE_NO_CLASS = replace(PLATE, has_predictions=False, has_confidence=False, class_cols=())
TIMELAPSE = _traits(n_objects=4963, max_timepoints=30)
SINGLE = _traits(has_predictions=True, class_cols=("predicted_class",))
ALL_COLUMNS = ("scene_key", "object_id", "timepoint", "track_id", "parent_id", "predicted_class", *NUMERIC)


def _layout_by_id(config: dict) -> dict[str, dict]:
    return {item["i"]: item for item in config["layout"]}


# ------------------------------------------------------------------ module
def test_modes_module_imports_without_dash_store_or_numpy():
    code = (
        "import sys, bfs2.ui.dashboard.modes\n"
        "heavy = [m for m in ('dash', 'dash_mantine_components', 'duckdb', 'numpy') if m in sys.modules]\n"
        "print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_constants_mirror_the_app():
    from bfs2.ui.dashboard import modes, view_config

    assert DEFAULT_PRESET_NAME == view_config.DEFAULT_PRESET_NAME
    assert modes.NONE_OPTION == NONE_OPTION
    assert modes.PANEL_CLASSIFIER_DEFAULT == PANEL_CLASSIFIER_DEFAULT
    assert modes.PRIMARY_CHART_PANEL_ID == PRIMARY_CHART_PANEL_ID
    assert modes.PRIMARY_LINEAGE_PANEL_ID == PRIMARY_LINEAGE_PANEL_ID
    assert modes.PRIMARY_CHART_PANEL_TYPE == PRIMARY_CHART_PANEL_TYPE
    assert modes.GRID_COLS == GRID_COLS
    assert set(CONTROL_RAIL_KEYS) <= set(PRESET_CONTROL_KEYS)
    assert set(CONTROL_RAIL_KEYS.values()) <= set(RAIL_KEYS)


def test_mode_specs_are_consistent():
    assert tuple(MODE_SPECS) == VIEW_MODES
    for mode, spec in MODE_SPECS.items():
        assert spec.mode == mode
        # The population line (P1-14, timelapse modes) and dose_response (drawn from per-well
        # readouts) are main-chart types only, never panels.
        main_only = {POPULATION_CHART_TYPE, DOSE_RESPONSE_CHART}
        assert set(spec.chart_types) <= {*CHART_TYPES, *main_only}
        assert set(spec.chart_types) - main_only <= set(spec.panel_types)
        assert set(spec.panel_types) <= {*PANEL_TYPES, "plate_map"}
        assert spec.rail_keys <= set(RAIL_KEYS)
        assert spec.default_chart in spec.chart_types
        assert spec.kpis[0] == "objects" and len(set(spec.kpis)) == len(spec.kpis)
    assert MODE_SPECS["tracking"].all_scenes is False
    assert MODE_SPECS["plate"].all_scenes is True


# --------------------------------------------------------------- detection
def test_detect_mode_partly_tracked_project_is_tracking():
    traits = _traits(n_scenes=3, max_timepoints=20, tracked_scenes=1, n_tracks=40)
    assert detect_mode(traits) == "tracking"


def test_detect_mode_two_timepoints_untracked_is_timelapse():
    assert detect_mode(_traits(max_timepoints=2)) == "timelapse"


def test_detect_mode_one_scene_with_well_metadata_is_plate():
    assert detect_mode(_traits(well_col="Metadata_Well")) == "plate"


def test_detect_mode_several_scenes_one_timepoint_is_plate():
    assert detect_mode(PLATE) == "plate"


def test_detect_mode_one_scene_one_timepoint_is_single():
    assert detect_mode(_traits()) == "single"
    assert detect_mode(_traits(n_objects=0, n_scenes=0, max_timepoints=0)) == "single"


def test_detect_mode_tracks_on_a_single_timepoint_are_not_tracking():
    assert detect_mode(_traits(n_scenes=4, tracked_scenes=4, n_tracks=9)) == "plate"


def test_mode_unavailable_reason():
    assert mode_unavailable_reason("tracking", PLATE) == "no tracking results"
    assert mode_unavailable_reason("tracking", _traits(tracked_scenes=1, n_tracks=3)) == "single timepoint"
    assert mode_unavailable_reason("timelapse", PLATE) == "single timepoint"
    assert mode_unavailable_reason("tracking", TRACKING) is None
    assert mode_unavailable_reason("plate", TRACKING) is None
    assert mode_unavailable_reason("single", PLATE) is None


def test_mode_options_lists_auto_first_and_disables_impossible_modes():
    opts = mode_options(PLATE)
    assert opts[0] == {"value": AUTO_MODE, "label": "Auto (Plate · 3D)"}
    by_value = {o["value"]: o for o in opts[1:]}
    assert list(by_value) == list(VIEW_MODES)
    assert by_value["tracking"] == {
        "value": "tracking",
        "label": "Tracking timelapse — no tracking results",
        "disabled": True,
    }
    assert by_value["timelapse"]["disabled"] is True
    assert "disabled" not in by_value["plate"]
    assert "disabled" not in by_value["single"]


def test_mode_options_auto_label_names_2d():
    assert mode_options(replace(TRACKING, is_3d=False))[0]["label"] == "Auto (Tracking · 2D)"


def test_resolve_mode_precedence_cli_then_settings_then_auto():
    assert resolve_mode("single", "plate", PLATE).mode == "single"
    assert resolve_mode("single", "plate", PLATE).source == "cli"
    assert resolve_mode(None, "single", PLATE).source == "settings"
    auto = resolve_mode(None, None, PLATE)
    assert (auto.mode, auto.source, auto.auto_mode, auto.dims, auto.notices) == ("plate", "auto", "plate", "3d", ())
    assert auto.spec is MODE_SPECS["plate"]


def test_resolve_mode_auto_and_blank_mean_no_override():
    assert resolve_mode("auto", "AUTO", TRACKING).source == "auto"
    assert resolve_mode("", " ", TRACKING).mode == "tracking"
    assert resolve_mode(" Plate ", None, TRACKING).mode == "plate"


def test_resolve_mode_refuses_tracking_without_tracks():
    resolved = resolve_mode("tracking", None, PLATE)
    assert resolved.mode == "plate"
    assert resolved.source == "auto"
    assert resolved.notices == ("Ignored view mode 'tracking' from the --mode launch argument: no tracking results.",)


def test_resolve_mode_falls_through_an_invalid_cli_to_the_saved_setting():
    resolved = resolve_mode("tracking", "single", PLATE)
    assert (resolved.mode, resolved.source) == ("single", "settings")
    assert len(resolved.notices) == 1


def test_resolve_mode_reports_an_unknown_mode():
    resolved = resolve_mode(None, "kymograph", PLATE)
    assert resolved.mode == "plate"
    assert "expected one of auto, tracking, timelapse, plate, single" in resolved.notices[0]
    assert "the saved viewer setting" in resolved.notices[0]


def test_subtitle_text_plate_and_tracking_examples():
    assert subtitle_text(MODE_SPECS["plate"], PLATE) == "Plate / endpoint · 3D · 25 scenes · 9,815 objects"
    assert (
        subtitle_text(MODE_SPECS["tracking"], TRACKING) == "Tracking timelapse · 3D · 1 scene · 393 tracks · 30 frames"
    )


def test_subtitle_text_timelapse_single_and_2d():
    assert subtitle_text(MODE_SPECS["timelapse"], TIMELAPSE) == (
        "Timelapse (untracked) · 3D · 1 scene · 4,963 objects · 30 frames"
    )
    one = _traits(n_objects=1, is_3d=False)
    assert subtitle_text(MODE_SPECS["single"], one) == "Single sample · 2D · 1 scene · 1 object"


# --------------------------------------------------------------------- rail
def test_field_visibility_covers_every_rail_key():
    for spec in MODE_SPECS.values():
        assert set(field_visibility(spec, TRACKING)) == set(RAIL_KEYS)


def test_field_visibility_plate_hides_tracking_and_time_controls():
    vis = field_visibility(MODE_SPECS["plate"], PLATE)
    for key in ("max_tracks", "tracks", "trellis_cols", "min_track_length", "mp4", "interval", "x_units", "tp_filter"):
        assert vis[key] is False, key
    for key in ("nn", "3d_mode", "3d_timepoint", "unselected_3d", "zone"):
        assert vis[key] is False, key
    for key in ("scene", "class", "confidence", "outlier", "kpi_settings", "classifier", "compare"):
        assert vis[key] is True, key


def test_field_visibility_tracking_shows_track_controls_and_hides_kpi_settings():
    vis = field_visibility(MODE_SPECS["tracking"], TRACKING)
    for key in ("max_tracks", "tracks", "trellis_cols", "min_track_length", "mp4", "tp_filter", "nn", "3d_mode"):
        assert vis[key] is True, key
    assert vis["kpi_settings"] is False


def test_field_visibility_hides_3d_keys_on_2d_data():
    vis = field_visibility(MODE_SPECS["tracking"], replace(TRACKING, is_3d=False))
    for key in ("nn", "3d_mode", "3d_timepoint", "unselected_3d", "zone"):
        assert vis[key] is False, key
    assert vis["tracks"] is True


def test_field_visibility_trait_gates():
    spec = MODE_SPECS["tracking"]
    vis = field_visibility(spec, TRACKING)
    assert vis["class"] is False and vis["confidence"] is False
    assert field_visibility(spec, replace(TRACKING, size_col=None))["outlier"] is False
    assert field_visibility(spec, replace(TRACKING, tracked_scenes=0))["tracks"] is False
    assert field_visibility(MODE_SPECS["single"], SINGLE)["scene"] is False


# ------------------------------------------------------ chart and panel types
def _values(opts: list[dict]) -> list[str]:
    return [o["value"] for o in opts]


def test_allowed_chart_types_tracking_offers_everything_in_order():
    assert _values(allowed_chart_types(MODE_SPECS["tracking"], replace(TRACKING, class_cols=("x",)))) == [
        *CHART_TYPES,
        POPULATION_CHART_TYPE,
    ]


def test_allowed_chart_types_has_no_per_track_lines_on_single_timepoint_data():
    for mode in ("plate", "single"):
        values = _values(allowed_chart_types(MODE_SPECS[mode], PLATE))
        assert not {"line", "line+markers", "trellis"} & set(values)
    # Even a forced tracking spec does not offer lines on a single timepoint.
    forced = _values(allowed_chart_types(MODE_SPECS["tracking"], PLATE))
    assert "line" not in forced and "scatter" in forced


def test_allowed_chart_types_disables_stacked_area_without_a_class_column():
    opts = {o["value"]: o for o in allowed_chart_types(MODE_SPECS["plate"], PLATE_NO_CLASS)}
    assert opts["stacked_area"]["disabled"] is True
    assert opts["stacked_area"]["label"] == "stacked_area (needs a classifier run or a category column)"
    assert "disabled" not in opts["box"]


def test_allowed_chart_types_metadata_category_enables_stacked_area():
    traits = replace(PLATE_NO_CLASS, group_cols=("Metadata_Compound", "scene_key"))
    opts = {o["value"]: o for o in allowed_chart_types(MODE_SPECS["plate"], traits)}
    assert "disabled" not in opts["stacked_area"]


def test_allowed_chart_types_omits_scatter3d_in_2d():
    assert "scatter3d" not in _values(allowed_chart_types(MODE_SPECS["single"], replace(SINGLE, is_3d=False)))
    assert "scatter3d" in _values(allowed_chart_types(MODE_SPECS["single"], SINGLE))


def test_allowed_panel_types_per_mode():
    tracking = _values(allowed_panel_types(MODE_SPECS["tracking"], TRACKING))
    assert "lineage" in tracking and "table" in tracking and "plate_map" not in tracking
    plate = _values(allowed_panel_types(MODE_SPECS["plate"], PLATE))
    assert "lineage" not in plate and "plate_map" in plate and "table" in plate
    single = _values(allowed_panel_types(MODE_SPECS["single"], SINGLE))
    assert "plate_map" not in single and "lineage" not in single


def test_allowed_panel_types_registered_filter_and_plate_map_reason():
    assert "plate_map" in _values(allowed_panel_types(MODE_SPECS["plate"], PLATE, registered=PANEL_TYPES))
    assert "plate_map" not in _values(
        allowed_panel_types(MODE_SPECS["plate"], PLATE, registered=[t for t in PANEL_TYPES if t != "plate_map"])
    )
    one_scene = {o["value"]: o for o in allowed_panel_types(MODE_SPECS["timelapse"], TIMELAPSE)}
    assert one_scene["plate_map"]["disabled"] is True
    assert "needs several scenes or well metadata" in one_scene["plate_map"]["label"]


def test_allowed_panel_types_omits_the_lineage_without_tracks():
    assert "lineage" not in _values(allowed_panel_types(MODE_SPECS["tracking"], TIMELAPSE))


# --------------------------------------------------------------------- axes
def _ctx(mode: str, traits: DatasetTraits, **kw) -> AxisContext:
    return AxisContext.from_traits(mode, traits, NUMERIC, y=VOL, **kw)


def test_resolve_axes_bar_on_continuous_x_moves_to_the_group_column():
    res = resolve_axes("bar", INT0, "predicted_class", None, _ctx("plate", PLATE))
    assert res.x == "scene_key"
    assert res.color_by == "predicted_class"
    assert res.changed == ("x",)
    assert res.last_numeric_x == INT0


def test_resolve_axes_bar_prefers_the_well_then_conditions():
    traits = replace(PLATE, group_cols=("Metadata_Well", "Metadata_Compound", "scene_key"))
    assert resolve_axes("bar", INT0, None, None, _ctx("plate", traits)).x == "Metadata_Well"


def test_resolve_axes_bar_tracking_uses_the_class_column_else_none():
    with_class = replace(TRACKING, class_cols=("predicted_class",))
    res = resolve_axes("bar", INT0, "predicted_class", None, _ctx("tracking", with_class))
    assert res.x == "predicted_class"
    assert res.color_by is None  # colour cleared: it equals the class X
    assert resolve_axes("bar", INT0, None, None, _ctx("tracking", TRACKING)).x is None


def test_resolve_axes_bar_timelapse_groups_by_scene_and_box_by_time():
    assert resolve_axes("bar", INT0, None, None, _ctx("timelapse", TIMELAPSE)).x == "scene_key"
    assert resolve_axes("box", INT0, None, None, _ctx("timelapse", TIMELAPSE)).x == "timepoint"


def test_resolve_axes_scatter_with_only_the_y_feature_uses_it():
    ctx = AxisContext.from_traits("single", SINGLE, (VOL,), y=VOL)
    assert resolve_axes("scatter", None, None, None, ctx).x == VOL


def test_resolve_axes_stacked_area_x_is_time_or_group_by_mode():
    tl = replace(TIMELAPSE, class_cols=("predicted_class",))
    res = resolve_axes("stacked_area", INT0, None, None, _ctx("timelapse", tl))
    assert (res.x, res.color_by) == ("timepoint", "predicted_class")
    tracking = resolve_axes("stacked_area", INT0, "track_id", "track_id", _ctx("tracking", tl))
    assert (tracking.x, tracking.color_by, tracking.facet_by) == ("timepoint", "predicted_class", "track_id")
    plate = resolve_axes("stacked_area", INT0, None, None, _ctx("plate", PLATE))
    assert (plate.x, plate.color_by) == ("scene_key", "predicted_class")


def test_resolve_axes_stacked_area_falls_back_to_a_metadata_category():
    traits = replace(PLATE_NO_CLASS, group_cols=("Metadata_Well", "Metadata_Compound", "scene_key"))
    res = resolve_axes("stacked_area", "Metadata_Well", None, None, _ctx("plate", traits))
    assert (res.x, res.color_by) == ("Metadata_Well", "Metadata_Compound")


def test_resolve_axes_scatter_keeps_a_numeric_x():
    res = resolve_axes("scatter", INT1, "predicted_class", None, _ctx("plate", PLATE))
    assert (res.x, res.changed) == (INT1, ())


def test_resolve_axes_scatter_restores_the_last_numeric_x():
    res = resolve_axes("scatter", "scene_key", None, None, _ctx("plate", PLATE, last_numeric_x=INT1))
    assert res.x == INT1 and res.changed == ("x",)


def test_resolve_axes_scatter_picks_the_first_numeric_that_is_not_y():
    assert resolve_axes("scatter", "scene_key", None, None, _ctx("plate", PLATE)).x == INT0


def test_resolve_axes_scatter_keeps_time_on_a_timelapse():
    assert resolve_axes("scatter", "timepoint", None, None, _ctx("tracking", TRACKING)).changed == ()


def test_resolve_axes_line_forces_timepoint():
    res = resolve_axes("trellis", INT0, None, "track_id", _ctx("tracking", TRACKING))
    assert (res.x, res.facet_by, res.changed) == ("timepoint", "track_id", ("x",))


def test_resolve_axes_box_group_by_mode():
    assert resolve_axes("box", INT0, None, None, _ctx("plate", PLATE)).x == "scene_key"
    assert resolve_axes("violin", INT0, None, None, _ctx("timelapse", TIMELAPSE)).x == "timepoint"
    assert resolve_axes("box", INT0, None, None, _ctx("single", SINGLE)).x == "predicted_class"
    assert resolve_axes("box", None, None, None, _ctx("tracking", TRACKING)).changed == ()


def test_resolve_axes_histogram_and_scatter3d_leave_x_alone():
    for ctype in ("histogram", "scatter3d"):
        assert resolve_axes(ctype, INT0, None, None, _ctx("plate", PLATE)).changed == ()


def test_resolve_axes_clears_a_track_facet_outside_tracking_and_normalizes_none():
    res = resolve_axes("scatter", INT0, "(none)", "track_id", _ctx("plate", PLATE))
    assert (res.color_by, res.facet_by, res.changed) == (None, None, ("facet_by",))


# ------------------------------------------------------------ view configs
def test_default_preset_key_and_name_check():
    assert default_preset_key("plate") == "__default__:plate"
    assert is_default_preset_name("__default__:plate")
    assert is_default_preset_name("__default__")
    assert not is_default_preset_name("my preset")
    assert not is_default_preset_name(None)
    with pytest.raises(ValueError, match="Valid modes: tracking, timelapse, plate, single"):
        default_preset_key("auto")


@pytest.mark.parametrize(
    ("mode", "traits"),
    [("tracking", TRACKING), ("timelapse", TIMELAPSE), ("plate", PLATE), ("single", SINGLE)],
)
def test_default_view_config_round_trips_through_the_app_readers(mode, traits):
    cfg = default_view_config(MODE_SPECS[mode], traits, numeric_cols=NUMERIC, registered_panel_types=PANEL_TYPES)
    assert (cfg["mode"], cfg["dims"], cfg["schema"]) == (mode, "3d", VIEW_CONFIG_SCHEMA)
    panels = panels_from_view_config(cfg)
    layout = layout_from_view_config(cfg)
    assert [p["id"] for p in panels] == [item["i"] for item in cfg["layout"]]
    assert [p["type"] for p in panels] == [item["type"] for item in cfg["layout"]]
    assert [g["i"] for g in layout] == [p["id"] for p in panels]
    assert panels[0]["id"] == PRIMARY_CHART_PANEL_ID
    # Every tile sits inside the 12 x 12 grid and no two overlap.
    cells: set[tuple[int, int]] = set()
    for g in layout:
        assert g["x"] + g["w"] <= GRID_COLS and g["y"] + g["h"] <= 12
        tile = {(cx, cy) for cx in range(g["x"], g["x"] + g["w"]) for cy in range(g["y"], g["y"] + g["h"])}
        assert not cells & tile
        cells |= tile
    controls = filters_from_view_config(cfg)
    assert controls == cfg["filters"]
    assert controls["chart_type"] in MODE_SPECS[mode].chart_types
    assert controls["y"] == [VOL]
    # Re-serializing the restored model gives the same layout back.
    again = serialize_view_config(panels, layout, controls)
    assert again["layout"] == cfg["layout"]


def test_default_view_config_tracking_matches_todays_view():
    cfg = default_view_config(MODE_SPECS["tracking"], TRACKING, numeric_cols=NUMERIC)
    assert [item["type"] for item in cfg["layout"]] == ["chart", "lineage", "line"]
    assert cfg["filters"] == {
        "chart_type": "line",
        "x": "timepoint",
        "y": [VOL],
        "color_by": "(none)",
        "facet_by": "track_id",
    }
    with_class = replace(TRACKING, has_predictions=True, class_cols=("predicted_class",))
    assert default_view_config(MODE_SPECS["tracking"], with_class)["filters"]["color_by"] == "predicted_class"


def test_default_view_config_plate():
    cfg = default_view_config(MODE_SPECS["plate"], PLATE, numeric_cols=NUMERIC)
    assert [item["type"] for item in cfg["layout"]] == ["chart", "plate_map", "stacked_area", "table"]
    assert cfg["filters"]["chart_type"] == "box"
    assert cfg["filters"]["x"] == "scene_key"
    assert "scene" not in cfg["filters"]
    stacked = cfg["layout"][2]
    assert (stacked["cfg_x"], stacked["cfg_color_by"]) == ("scene_key", "predicted_class")
    assert all(item["type"] != "lineage" for item in cfg["layout"])


def test_default_view_config_plate_without_classes_uses_a_bar_and_skips_unregistered_panels():
    cfg = default_view_config(
        MODE_SPECS["plate"], PLATE_NO_CLASS, numeric_cols=NUMERIC, registered_panel_types=PANEL_TYPES
    )
    assert [item["type"] for item in cfg["layout"]] == ["chart", "plate_map", "bar", "table"]
    bar = cfg["layout"][2]
    assert (bar["cfg_x"], bar["cfg_y"]) == ("scene_key", VOL)
    without_map = [t for t in PANEL_TYPES if t != "plate_map"]
    cfg = default_view_config(
        MODE_SPECS["plate"], PLATE_NO_CLASS, numeric_cols=NUMERIC, registered_panel_types=without_map
    )
    assert [item["type"] for item in cfg["layout"]] == ["chart", "bar", "table"]


def test_default_view_config_plate_opens_on_all_scenes_when_asked():
    cfg = default_view_config(MODE_SPECS["plate"], PLATE, all_scenes=True)
    assert cfg["filters"]["scene"] == ALL_SCENES
    assert "scene" not in default_view_config(MODE_SPECS["single"], SINGLE, all_scenes=True)["filters"]


def test_default_view_config_timelapse_uses_box_without_classes():
    cfg = default_view_config(MODE_SPECS["timelapse"], TIMELAPSE, numeric_cols=NUMERIC)
    assert (cfg["filters"]["chart_type"], cfg["filters"]["x"]) == ("box", "timepoint")
    assert [item["type"] for item in cfg["layout"]] == ["chart", "histogram", "table"]
    assert cfg["layout"][1]["cfg_y"] == VOL
    with_class = replace(TIMELAPSE, has_predictions=True, class_cols=("predicted_class",))
    stacked = default_view_config(MODE_SPECS["timelapse"], with_class)["filters"]
    assert (stacked["chart_type"], stacked["x"], stacked["color_by"]) == (
        "stacked_area",
        "timepoint",
        "predicted_class",
    )


def test_default_view_config_single_scatter_and_2d():
    cfg = default_view_config(MODE_SPECS["single"], SINGLE, numeric_cols=NUMERIC)
    assert cfg["filters"]["chart_type"] == "scatter"
    assert (cfg["filters"]["x"], cfg["filters"]["color_by"]) == (INT0, "predicted_class")
    assert [item["type"] for item in cfg["layout"]] == ["chart", "histogram", "scatter3d", "table"]
    flat = default_view_config(MODE_SPECS["single"], replace(SINGLE, is_3d=False), numeric_cols=NUMERIC)
    assert flat["dims"] == "2d"
    assert "scatter3d" not in [item["type"] for item in flat["layout"]]


def test_default_view_config_chart_alone_fills_the_grid():
    cfg = default_view_config(MODE_SPECS["single"], SINGLE, registered_panel_types=())
    assert [(g["i"], g["x"], g["y"], g["w"], g["h"]) for g in cfg["layout"]] == [("panel-chart", 0, 0, 12, 12)]


def test_default_view_config_prefers_an_explicit_primary_y():
    cfg = default_view_config(MODE_SPECS["single"], SINGLE, numeric_cols=NUMERIC, primary_y=INT1)
    assert cfg["filters"]["y"] == [INT1]
    assert cfg["filters"]["x"] == VOL


def _tracking_preset() -> dict:
    panels = [
        {"id": PRIMARY_CHART_PANEL_ID, "type": "chart"},
        {"id": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage"},
        {"id": "panel-3", "type": "line", "x": "timepoint", "y": [VOL], "color_by": "predicted_class"},
        {"id": "panel-4", "type": "histogram"},
    ]
    layout = even_tile_layout([p["id"] for p in panels])
    controls = {
        "scene": "S0",
        "chart_type": "line",
        "x": "timepoint",
        "y": [VOL],
        "color_by": "predicted_class",
        "facet_by": "track_id",
        "max_tracks": 50,
        "tracks": ["12"],
        "tp_filter": [0, 29],
        "min_track_length": 3,
        "class_filter": ["interphase"],
        "conf_filter": [0.0, 1.0],
        "outlier_factor": 2.5,
        "qc_mode": "exclude",
    }
    return serialize_view_config(panels, layout, controls, numeric_filters=[(INT0, 1.0, 2.0)])


FULL_TRACKING = replace(
    TRACKING, has_predictions=True, has_confidence=True, class_cols=("predicted_class",), size_col=VOL
)


def test_sanitize_view_config_keeps_a_tracking_preset_intact_in_tracking():
    preset = _tracking_preset()
    cfg, notes = sanitize_view_config(preset, MODE_SPECS["tracking"], FULL_TRACKING, columns=ALL_COLUMNS)
    assert cfg == preset
    assert notes == []


def test_sanitize_view_config_adapts_a_legacy_tracking_preset_to_plate():
    preset = _tracking_preset()
    assert "mode" not in preset  # saved before modes existed
    before = copy.deepcopy(preset)
    cfg, notes = sanitize_view_config(
        preset, MODE_SPECS["plate"], PLATE, columns=ALL_COLUMNS, registered_panel_types=PANEL_TYPES
    )
    assert preset == before  # input untouched
    assert [item["type"] for item in cfg["layout"]] == ["chart", "scatter", "histogram"]
    assert notes == ["removed Lineage", "line → scatter", "chart type line → box"]
    filters = cfg["filters"]
    for hidden in ("max_tracks", "tracks", "tp_filter", "min_track_length"):
        assert hidden not in filters, hidden
    assert filters["class_filter"] == ["interphase"]  # the class filter stays visible on the plate
    assert extra_panels_from_view_config(cfg)[0]["type"] == "scatter"


def test_sanitize_view_config_drops_columns_missing_from_the_project():
    preset = _tracking_preset()
    cols = [c for c in ALL_COLUMNS if c not in (INT0, "predicted_class")]
    cfg, notes = sanitize_view_config(preset, MODE_SPECS["tracking"], FULL_TRACKING, columns=cols)
    assert "color_by" not in cfg["filters"]
    assert "numeric" not in cfg["filters"]  # the feature filter row on INT0
    assert _layout_by_id(cfg)["panel-3"]["cfg_color_by"] is None
    assert notes == [f"dropped columns not in this project: {INT0}, predicted_class"]


def test_sanitize_view_config_keeps_the_present_part_of_a_multi_y():
    preset = {"filters": {"y": [VOL, "gone"]}, "layout": [{"i": "panel-9", "type": "box", "cfg_y": ["gone"]}]}
    cfg, _ = sanitize_view_config(preset, MODE_SPECS["single"], SINGLE, columns=ALL_COLUMNS)
    assert cfg["filters"]["y"] == [VOL]
    assert cfg["layout"][0]["cfg_y"] is None
    gone, notes = sanitize_view_config({"filters": {"y": "gone"}}, MODE_SPECS["single"], SINGLE, columns=ALL_COLUMNS)
    assert gone == {"filters": {}}
    assert notes == ["dropped columns not in this project: gone"]


def test_sanitize_view_config_flat_legacy_preset_and_all_scenes():
    flat = {
        "scene": ALL_SCENES,
        "chart_type": "trellis",
        "x": "timepoint",
        "cat_filter_col": "gone",
        "cat_filter_vals": ["a"],
    }
    cfg, notes = sanitize_view_config(flat, MODE_SPECS["tracking"], FULL_TRACKING, columns=ALL_COLUMNS)
    assert cfg == {"chart_type": "trellis", "x": "timepoint"}
    assert notes == ["All scenes → current scene", "dropped columns not in this project: gone"]
    kept, _ = sanitize_view_config({"scene": ALL_SCENES}, MODE_SPECS["plate"], PLATE)
    assert kept == {"scene": ALL_SCENES}


def test_offered_scene_keeps_an_offered_value_else_the_current_one_else_the_first():
    offered = ["S0", "S1", "S2"]
    assert offered_scene("S2", offered, "S1") == "S2"
    assert offered_scene(ALL_SCENES, offered, "S1") == "S1"
    assert offered_scene(ALL_SCENES, offered, ALL_SCENES) == "S0"
    assert offered_scene("S9", offered) == "S0"
    assert offered_scene(None, offered, None) == "S0"
    assert offered_scene("S9", []) is None


def test_sanitize_view_config_leaves_the_scene_picker_on_a_scene_it_offers():
    """REV-13: from plate mode ("All scenes") to tracking or single mode, which show one scene at a time.

    The sanitizer deleted "All scenes" and the tracking/single defaults carry no scene, so the
    picker kept "All scenes" while its options no longer offered it (and every scene's tracks
    were pooled). Given the picker's options, it now picks the current scene where it is
    still offered, else the first.
    """
    tracking, scenes = MODE_SPECS["tracking"], ["S0", "S1"]

    def run(block, spec=tracking, traits=FULL_TRACKING, **kw):
        return sanitize_view_config({"filters": block}, spec, traits, scenes=kw.pop("offered", scenes), **kw)

    cfg, notes = run({"scene": ALL_SCENES}, current_scene="S1")
    assert cfg["filters"]["scene"] == "S1" and notes == ["All scenes → current scene"]
    cfg, notes = run({"scene": ALL_SCENES}, current_scene=ALL_SCENES)
    assert cfg["filters"]["scene"] == "S0" and notes == ["All scenes → S0"]
    # The view itself names no scene (a built-in tracking or single default) but the picker
    # still holds "All scenes" from the plate: it moves to the first scene, with no notice.
    cfg, notes = run({"chart_type": "line"}, current_scene=ALL_SCENES)
    assert cfg["filters"]["scene"] == "S0" and notes == []
    single, _ = run({}, spec=MODE_SPECS["single"], traits=SINGLE, current_scene=ALL_SCENES)
    assert single["filters"]["scene"] == "S0"
    # An offered current scene, or an unknown one, is left as it is.
    assert "scene" not in run({}, current_scene="S1")[0]["filters"]
    assert "scene" not in run({})[0]["filters"]
    # A scene this project does not have becomes one it offers.
    cfg, notes = run({"scene": "S9"})
    assert cfg["filters"]["scene"] == "S0" and notes == ["scene S9 → S0"]
    # A mode that offers "All scenes" keeps it.
    cfg, notes = run({"scene": ALL_SCENES}, spec=MODE_SPECS["plate"], traits=PLATE, offered=[ALL_SCENES, *scenes])
    assert cfg["filters"]["scene"] == ALL_SCENES and notes == []


def test_sanitize_view_config_drops_scatter3d_in_2d_and_unknown_panel_types():
    cfg = {
        "layout": [
            {"i": "panel-chart", "type": "chart"},
            {"i": "panel-1", "type": "scatter3d"},
            {"i": "panel-2", "type": "kymograph"},
            "junk",
        ]
    }
    out, notes = sanitize_view_config(cfg, MODE_SPECS["single"], replace(SINGLE, is_3d=False))
    assert [item["i"] if isinstance(item, dict) else item for item in out["layout"]] == ["panel-chart", "junk"]
    assert notes == ["removed scatter3d", "removed kymograph"]


def test_sanitize_view_config_handles_empty_input():
    assert sanitize_view_config(None, MODE_SPECS["plate"], PLATE) == ({}, [])


def test_adaptation_notice():
    assert adaptation_notice("qc", "tracking", ["removed Lineage", "line → scatter"]) == (
        "Adapted preset 'qc' (saved in Tracking timelapse mode): removed Lineage; line → scatter"
    )
    assert adaptation_notice("qc", None, ["removed Lineage"]) == "Adapted preset 'qc': removed Lineage"
    assert adaptation_notice("__default__", "bogus", ["x"]) == "Adapted the saved default view: x"
    assert adaptation_notice("qc", "plate", []) == ""
