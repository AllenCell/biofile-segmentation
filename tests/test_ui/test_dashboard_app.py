"""Unit tests for the Data Viewer Dash app (pure helpers + layout build)."""

from __future__ import annotations

import importlib.util
import itertools
import logging
import time
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

# DMC / dash / ag-grid are optional ([analytics] extra) and absent in CI, so the
# layout-build test is skipped there; the pure helpers below need none of them.
_DASH_DEPS = (
    "dash",
    "dash_mantine_components",
    "dash_ag_grid",
    "dash_iconify",
    "dash_dynamic_grid_layout",
)
_HAS_DASH = all(importlib.util.find_spec(m) is not None for m in _DASH_DEPS)

from bfs2.analytics.track_data import (
    FilterSpec,
    TrackDataStore,
    discover_sources,
    list_prediction_sources,
)
from bfs2.analytics.track_plots import ChartSpec
from bfs2.ui.dashboard.app import build_dash_app, select_react_for_dmc
from bfs2.ui.dashboard.chart_callbacks import advance_timepoint, resolve_3d_centroid_mode
from bfs2.ui.dashboard.chart_spec import (
    DEFAULT_MAX_OBJECTS,
    DEFAULT_MAX_TRACKS,
    apply_dblclick_highlight,
    build_chart_spec,
    chart_interval_min,
    default_chart_controls,
    dual_axis_for_y,
    parse_frame_interval_min,
    query_for_spec,
    read_frame_interval_min,
    resolve_highlight_xy,
    x_units_scale,
    x_units_to_chart,
)
from bfs2.ui.dashboard.context import (
    PRIMARY_CHART_PANEL_ID,
    PRIMARY_LINEAGE_PANEL_ID,
    PRIMARY_PANEL_IDS,
    DashboardConfig,
    debug_env_enabled,
    dv_verbose,
    make_color_map,
    make_track_color_map,
    set_dv_verbose,
)
from bfs2.ui.dashboard.context_menu import metadata_pairs
from bfs2.ui.dashboard.export_callbacks import (
    EXPORT_FORMATS,
    MP4_FPS_DEFAULT,
    MP4_FPS_MAX,
    MP4_FPS_MIN,
    _single_track,
    format_mp4_status,
    mp4_status_path,
    outlier_export_filenames,
    parse_mp4_fps,
    read_mp4_status,
    run_mp4_export_job,
    track_movie_filename,
    write_mp4_status,
)
from bfs2.ui.dashboard.filter_rows import find_merge_column
from bfs2.ui.dashboard.filter_spec_builder import build_filter_spec, qc_mode_to_invert, slider_bounds
from bfs2.ui.dashboard.filter_state import FilterState
from bfs2.ui.dashboard.fit_panel import (
    _selection_frames,
    selection_xy,
    y_unit_for_column,
)
from bfs2.ui.dashboard.kpi_row import (
    object_count_text,
    plotted_track_count,
    track_count_text,
)
from bfs2.ui.dashboard.launch import (
    build_config,
    debug_sentinel_path,
    find_free_port,
    parse_args,
    resolve_debug,
    resolve_log_dir,
)
from bfs2.ui.dashboard.lineage_panel import (
    LINEAGE_FULL_TREE_MAX_FOREST,
    LINEAGE_VIEW_FULL_TREE,
    LINEAGE_VIEW_PARENT_DAUGHTERS,
    lineage_click_to_group,
    lineage_focus_tracks,
    lineage_path_tracks,
    lineage_render_graph,
    lineage_reselect,
    lineage_selection_to_group,
    lineage_should_fit,
    lineage_view_group,
    resolve_lineage_selection,
)
from bfs2.ui.dashboard.panels import (
    BIN_MODES,
    GRID_COLS,
    MAXIMIZE_FULL_H,
    NO_BIN,
    PANEL_CLASSIFIER_DEFAULT,
    PANEL_DEFAULT_H,
    PANEL_DEFAULT_W,
    PANEL_GRAPH_MIN_HEIGHT,
    PANEL_TYPES,
    add_panel,
    classifier_color_column,
    default_unified_layout,
    default_unified_panels,
    even_tile_layout,
    global_panel_defaults,
    grid_items_match_panels,
    make_panel_id,
    maximize_item_layout,
    merge_panel_classifiers,
    merge_panel_config,
    merge_panels_with_primaries,
    next_panel_origin,
    normalize_panel,
    normalize_panels,
    panel_classifier_options,
    panel_config_map,
    panel_is_maximized,
    panel_type_map,
    remove_panel,
    resolve_panel_color_by,
    seed_panel_config,
    sync_layout,
    toggle_maximized_panel,
)
from bfs2.ui.dashboard.rail import (
    NAVBAR_MAX_PX,
    NAVBAR_MIN_PX,
    NAVBAR_WIDTHS,
    active_classifier_text,
    clamp_navbar_width,
    classifier_options,
)
from bfs2.ui.dashboard.selection import (
    _emit_heartbeat,
    _push_to_napari,
    _resolve_scene_folder,
    apply_incoming_selection,
    assemble_zone_bounds,
    build_dblclick_highlight,
    click_point_xy,
    click_to_track_and_timepoint,
    merge_track_selection,
    panel_click_payload,
    panel_click_to_track_ids,
    scatter3d_click_to_track,
)
from bfs2.ui.dashboard.table_panel import (
    TABLE_DEFAULT_LIMIT,
    TABLE_NARROW_LIMIT,
    TABLE_PAGE_SIZE,
    TABLE_PAGE_SIZE_ALL,
    TABLE_PAGE_SIZE_OPTIONS,
    parse_table_page_size,
    table_column_defs,
    table_columns_for,
    table_row_limit,
)
from bfs2.ui.dashboard.view_config import (
    DEFAULT_PRESET_NAME,
    NUMERIC_FILTERS_KEY,
    PRESET_CONTROL_KEYS,
    extra_panels_from_view_config,
    filters_from_view_config,
    layout_from_view_config,
    numeric_filters_from_preset,
    numeric_filters_from_view_config,
    numeric_filters_to_preset,
    panel_classifiers_from_config,
    panels_from_view_config,
    preset_from_controls,
    preset_to_control_values,
    serialize_view_config,
)


def _make_store(root: Path) -> TrackDataStore:
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "volume": [10.0, 11.0, 20.0, 21.0],
            "area": [1.0, 2.0, 3.0, 4.0],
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
            "parent_id": [-1, -1, -1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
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


def _make_untracked_store(root: Path) -> TrackDataStore:
    """A fixed single-timepoint project: features + predictions, no tracked/ results."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 3,
            "timepoint": [0, 0, 0],
            "object_id": [1, 2, 3],
            "volume": [10.0, 20.0, 30.0],
            "area": [1.0, 2.0, 3.0],
        }
    ).to_parquet(feat / "features.parquet")
    cls = root / "classifier_predictions" / "m1"
    cls.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 3,
            "timepoint": [0, 0, 0],
            "object_id": [1, 2, 3],
            "predicted_class": ["G1", "S", "M"],
            "confidence": [0.9, 0.8, 0.7],
        }
    ).to_csv(cls / "predictions.csv", index=False)
    return TrackDataStore(discover_sources(root))


def _make_store_with_tracking_stats(root: Path) -> TrackDataStore:
    """Build a store that also carries a per-(track, timepoint) tracking_statistics.csv (F22)."""
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "volume": [10.0, 11.0, 20.0, 21.0],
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
            "parent_id": [-1, -1, -1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    pd.DataFrame(
        {
            "position": ["Position_S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "track_id": [100, 100, 200, 200],
            "displacement": [0.0, 1.5, 0.0, 2.0],
            "linearity": [0.0, 0.9, 0.0, 0.8],
            "lifetime": [2, 2, 2, 2],
            "distance_traveled": [0.0, 1.5, 0.0, 2.0],
        }
    ).to_csv(trk / "tracking_statistics.csv", index=False)
    return TrackDataStore(discover_sources(root))


def _make_store_two_classifiers(root: Path) -> TrackDataStore:
    """Build a store with TWO classifier runs (F39/F40).

    The newer run is the primary (drives predicted_class); the older one is merged
    as an extra comparison source, so the store exposes a ``class__<run>`` column.
    """
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "volume": [10.0, 11.0, 20.0, 21.0],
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
            "parent_id": [-1, -1, 100, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    for run, classes in (("rf_old", ["G1", "S", "G1", "M"]), ("rf_new", ["M", "M", "S", "G1"])):
        cls = root / "classifier_predictions" / run
        cls.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 4,
                "timepoint": [0, 1, 0, 1],
                "object_id": [1, 1, 2, 2],
                "predicted_class": classes,
                "confidence": [0.9, 0.8, 0.7, 0.95],
            }
        ).to_csv(cls / "predictions.csv", index=False)
        time.sleep(0.05)
    names = [name for name, _path in list_prediction_sources(root)]
    extra = [n for n in names if "rf_old" in n]
    return TrackDataStore(discover_sources(root, extra_predictions_names=extra))


@pytest.mark.unit
def test_make_color_map_stable():
    cmap = make_color_map(["G1", "S", "M"])
    assert set(cmap) == {"G1", "S", "M"}
    assert make_color_map(["G1", "S", "M"]) == cmap  # deterministic


@pytest.mark.unit
def test_make_track_color_map_str_keyed_distinct_and_stable():
    cmap = make_track_color_map([3, 1, 3, 2])  # dups collapse, keyed by str
    assert set(cmap) == {"1", "2", "3"}
    assert make_track_color_map([3, 1, 2]) == {k: cmap[k] for k in ["3", "1", "2"]}
    assert make_track_color_map([]) == {}


@pytest.mark.unit
def test_build_chart_spec_normalizes_none():
    spec = build_chart_spec("line", "", "volume", "(none)", "(none)")
    assert spec.x == "timepoint"
    assert spec.color_by is None
    assert spec.facet_by is None


@pytest.mark.unit
def test_build_chart_spec_accepts_single_string_y():
    spec = build_chart_spec("scatter", "timepoint", "volume", "(none)", "(none)")
    assert spec.y == "volume"
    assert spec.y_extra == ()


@pytest.mark.unit
def test_build_chart_spec_multi_y_splits_primary_and_extra():
    spec = build_chart_spec("line", "timepoint", ["volume", "area", "solidity"], "(none)", "track_id")
    assert spec.y == "volume"
    assert spec.y_extra == ("area", "solidity")


@pytest.mark.unit
def test_build_chart_spec_dual_axis_only_for_two_y():
    two = build_chart_spec("line", "timepoint", ["volume", "area"], "(none)", None, dual_axis=True)
    assert two.dual_axis is True
    three = build_chart_spec("line", "timepoint", ["volume", "area", "ext"], "(none)", None, dual_axis=True)
    assert three.dual_axis is False


# ----------------------------------------- F42: auto dual-axis for two Y
@pytest.mark.unit
def test_dual_axis_for_y_true_only_for_two_features():
    assert dual_axis_for_y(["volume", "area"]) is True
    assert dual_axis_for_y(["volume"]) is False
    assert dual_axis_for_y(["volume", "area", "solidity"]) is False
    assert dual_axis_for_y([]) is False
    assert dual_axis_for_y(None) is False


@pytest.mark.unit
def test_dual_axis_for_y_handles_single_string_and_blanks():
    # A bare string single Y is one feature; blanks are dropped before counting.
    assert dual_axis_for_y("volume") is False
    assert dual_axis_for_y(["volume", "", "area"]) is True


@pytest.mark.unit
def test_dual_axis_for_y_feeds_build_chart_spec():
    # F42: the app passes dual_axis_for_y(y) into build_chart_spec, so two Y -> a
    # dual-axis ChartSpec; one Y -> single axis.
    two = build_chart_spec(
        "line", "timepoint", ["volume", "area"], None, None, dual_axis=dual_axis_for_y(["volume", "area"])
    )
    assert two.dual_axis is True
    one = build_chart_spec("line", "timepoint", ["volume"], None, None, dual_axis=dual_axis_for_y(["volume"]))
    assert one.dual_axis is False


@pytest.mark.unit
def test_build_chart_spec_empty_y_list():
    spec = build_chart_spec("histogram", "timepoint", [], "(none)", "(none)")
    assert spec.y == ""
    assert spec.y_extra == ()


@pytest.mark.unit
def test_query_for_spec_timeseries(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "predicted_class", "track_id")
    df = query_for_spec(store, spec, "S0", [100])
    assert set(df["track_id"]) == {100}
    assert "volume" in df.columns


@pytest.mark.unit
def test_query_for_spec_distribution(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("histogram", "timepoint", "volume", "(none)", "(none)")
    df = query_for_spec(store, spec, "S0", None)
    assert "volume" in df.columns


@pytest.mark.unit
def test_query_for_spec_stacked_area(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("stacked_area", "timepoint", "volume", "predicted_class", "(none)")
    df = query_for_spec(store, spec, "S0", None)
    assert {"x", "category", "fraction"}.issubset(df.columns)


@pytest.mark.unit
def test_query_for_spec_defaults_to_all_tracks(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id")
    df = query_for_spec(store, spec, "S0", None)
    assert set(df["track_id"]) == {100, 200}


@pytest.mark.unit
def test_query_for_spec_multi_y_carries_extra_columns(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", ["volume", "area"], "(none)", "track_id")
    df = query_for_spec(store, spec, "S0", None)
    assert {"volume", "area"}.issubset(df.columns)


@pytest.mark.unit
def test_query_for_spec_threads_filter_spec_class(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id")
    fspec = build_filter_spec("S0", None, ["M"], None, None, None)
    df = query_for_spec(store, spec, "S0", None, filter_spec=fspec)
    # Only the M-class object (track 200) survives the class filter.
    assert set(df["track_id"]) == {200}


@pytest.mark.unit
def test_query_for_spec_threads_filter_spec_timepoint(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("histogram", "timepoint", "volume", "(none)", "(none)")
    fspec = build_filter_spec("S0", None, None, [0, 0], None, None)
    df = query_for_spec(store, spec, "S0", None, filter_spec=fspec)
    # Timepoint window [0, 0] keeps one row per object (2 objects).
    assert len(df) == 2


@pytest.mark.unit
def test_query_for_spec_filter_spec_stacked_area(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("stacked_area", "timepoint", "volume", "predicted_class", "(none)")
    fspec = build_filter_spec("S0", None, ["G1"], None, None, None)
    df = query_for_spec(store, spec, "S0", None, filter_spec=fspec)
    assert set(df["category"]) == {"G1"}


@pytest.mark.unit
def test_build_chart_spec_max_facets_overrides_default():
    spec = build_chart_spec("trellis", "timepoint", "volume", "(none)", "track_id", max_facets=120)
    assert spec.max_facets == 120


@pytest.mark.unit
def test_build_chart_spec_max_facets_none_keeps_default():
    default = ChartSpec().max_facets
    spec = build_chart_spec("trellis", "timepoint", "volume", "(none)", "track_id", max_facets=None)
    assert spec.max_facets == default


@pytest.mark.unit
def test_build_chart_spec_max_facets_nonpositive_keeps_default():
    default = ChartSpec().max_facets
    spec = build_chart_spec("trellis", "timepoint", "volume", "(none)", "track_id", max_facets=0)
    assert spec.max_facets == default


@pytest.mark.unit
def test_query_for_spec_respects_max_tracks(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id")
    # Two tracks exist (100, 200); a cap of 1 keeps only the first track id.
    df = query_for_spec(store, spec, "S0", None, max_tracks=1)
    assert set(df["track_id"]) == {100}


@pytest.mark.unit
def test_query_for_spec_max_tracks_default_when_none(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id")
    df = query_for_spec(store, spec, "S0", None, max_tracks=None)
    assert set(df["track_id"]) == {100, 200}


@pytest.mark.unit
def test_query_for_spec_explicit_tracks_ignore_max_tracks(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id")
    # An explicit selection wins over the cap.
    df = query_for_spec(store, spec, "S0", [100, 200], max_tracks=1)
    assert set(df["track_id"]) == {100, 200}


@pytest.mark.unit
def test_plotted_track_count_uses_track_id_column():
    df = pd.DataFrame({"track_id": [100, 100, 200], "volume": [1, 2, 3]})
    assert plotted_track_count(df, fallback=99) == 2


@pytest.mark.unit
def test_plotted_track_count_counts_each_scenes_track_once():
    # Follow-up 1: an All-scenes frame repeats track ids per scene; a one-scene frame counts its ids.
    df = pd.DataFrame({"scene_key": ["S0", "S0", "S1", "S1", "S1"], "track_id": [1, 2, 1, 2, None]})
    assert plotted_track_count(df, fallback=99) == 4
    assert plotted_track_count(df[df["scene_key"] == "S0"], fallback=99) == 2
    projects = df.assign(dataset_id=["A", "A", "A", "B", "B"], scene_key="S0")
    assert plotted_track_count(projects, fallback=99) == 3  # (A, 1), (A, 2), (B, 2)


@pytest.mark.unit
def test_plotted_track_count_falls_back_without_column():
    df = pd.DataFrame({"x": [0, 1], "fraction": [0.5, 0.5]})
    assert plotted_track_count(df, fallback=7) == 7


@pytest.mark.unit
def test_track_count_text_all_shown():
    assert track_count_text(2102, 2102) == "Showing 2,102 of 2,102 tracks"


@pytest.mark.unit
def test_track_count_text_capped_hints_to_raise_limit():
    text = track_count_text(DEFAULT_MAX_TRACKS, 2102)
    assert text.startswith("Showing 50 of 2,102 tracks")
    assert "Max tracks to plot" in text


@pytest.mark.unit
def test_query_for_spec_untracked_scene_returns_every_object(tmp_path):
    # No tracking LUT: the track-keyed query found nothing and every chart was blank.
    store = _make_untracked_store(tmp_path)
    spec = build_chart_spec("line", "area", "volume", "predicted_class", "(none)")
    df = query_for_spec(store, spec, "S0", None)
    assert sorted(df["object_id"]) == [1, 2, 3]
    assert df["track_id"].isna().all()
    assert {"area", "volume", "predicted_class"}.issubset(df.columns)


@pytest.mark.unit
def test_query_for_spec_untracked_scene_threads_filter_spec(tmp_path):
    store = _make_untracked_store(tmp_path)
    spec = build_chart_spec("scatter", "area", "volume", "predicted_class", "(none)")
    fspec = FilterSpec(classes=("G1", "M"))
    df = query_for_spec(store, spec, "S0", None, filter_spec=fspec)
    assert sorted(df["predicted_class"]) == ["G1", "M"]


@pytest.mark.unit
def test_query_for_spec_untracked_line_renders_points(tmp_path):
    # The line builder groups by track and drops NULL ids; untracked rows must
    # still draw (as points) rather than an empty figure.
    from bfs2.analytics.track_plots import build_figure

    store = _make_untracked_store(tmp_path)
    spec = build_chart_spec("line", "area", "volume", "(none)", "(none)")
    fig = build_figure(query_for_spec(store, spec, "S0", None), spec)
    assert len(fig.data) == 1
    assert fig.data[0].mode == "markers"
    assert len(fig.data[0].x) == 3


@pytest.mark.unit
def test_query_for_spec_untracked_bar_groups_by_x(tmp_path):
    # With Color by cleared, bars group by track id; all-null ids would drop every bar.
    from bfs2.analytics.track_plots import build_figure

    store = _make_untracked_store(tmp_path)
    spec = build_chart_spec("bar", "predicted_class", "volume", "(none)", "(none)")
    fig = build_figure(query_for_spec(store, spec, "S0", None), spec)
    assert sorted(fig.data[0].x) == ["G1", "M", "S"]
    # With a Color by set, X still decides the bars; the class only splits them.
    spec = build_chart_spec("bar", "area", "volume", "predicted_class", "(none)")
    fig = build_figure(query_for_spec(store, spec, "S0", None), spec)
    assert sorted(x for trace in fig.data for x in trace.x) == [1.0, 2.0, 3.0]
    # A features-only project has an all-null class column; the bars must survive it.
    df = query_for_spec(store, spec, "S0", None).assign(predicted_class=None)
    fig = build_figure(df, spec)
    assert sorted(x for trace in fig.data for x in trace.x) == [1.0, 2.0, 3.0]


@pytest.mark.unit
def test_default_chart_controls_tracked_opens_line_over_timepoint():
    assert default_chart_controls(["timepoint", "volume"], ["volume"], "volume", tracked=True) == (
        "line",
        "timepoint",
    )


@pytest.mark.unit
def test_default_chart_controls_untracked_opens_feature_scatter():
    cols = ["timepoint", "object_id", "volume", "area"]
    assert default_chart_controls(cols, ["volume", "area"], "volume", tracked=False) == ("scatter", "area")


@pytest.mark.unit
def test_default_chart_controls_untracked_single_feature_falls_back_to_timepoint():
    assert default_chart_controls(["timepoint", "volume"], ["volume"], "volume", tracked=False) == (
        "scatter",
        "timepoint",
    )


@pytest.mark.unit
def test_object_count_text_counts_and_flags_cap():
    assert object_count_text(3) == "Showing 3 objects (no tracking results)"
    assert "capped" in object_count_text(DEFAULT_MAX_OBJECTS)
    assert object_count_text(None) == "Showing objects (no tracking results)"


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_untracked_defaults_to_feature_scatter(tmp_path):
    store = _make_untracked_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    assert _find_component(app.layout, "dv-chart-type").value == "scatter"
    assert _find_component(app.layout, "dv-x").value == "area"


@pytest.mark.unit
def test_track_count_text_explicit_selection_no_hint():
    text = track_count_text(1, 2102, explicit_selection=True)
    assert text == "Showing 1 of 2,102 tracks"
    assert "Max tracks" not in text


@pytest.mark.unit
def test_build_filter_spec_full():
    spec = build_filter_spec("Position_S0", ["100", "200"], ["G1"], [0, 5], [("volume", 1.0, 2.0)], [0.5, 1.0])
    assert isinstance(spec, FilterSpec)
    assert spec.scene == "Position_S0"
    assert spec.track_ids == (100, 200)
    assert spec.classes == ("G1",)
    assert spec.timepoint_range == (0.0, 5.0)
    assert spec.numeric_ranges == (("volume", 1.0, 2.0),)
    assert spec.confidence_range == (0.5, 1.0)


@pytest.mark.unit
def test_build_filter_spec_empty_is_all():
    spec = build_filter_spec(None, [], [], None, [], None)
    assert spec == FilterSpec()


@pytest.mark.unit
def test_build_filter_spec_none_sentinel_scene():
    spec = build_filter_spec("(none)", None, None, None, None, None)
    assert spec.scene is None


@pytest.mark.unit
def test_build_filter_spec_full_confidence_range_is_no_filter():
    spec = build_filter_spec("S0", None, None, None, None, [0.0, 1.0])
    assert spec.confidence_range is None


@pytest.mark.unit
def test_build_filter_spec_confidence_lower_bound_set():
    spec = build_filter_spec("S0", None, None, None, None, [0.6, 1.0])
    assert spec.confidence_range == (0.6, 1.0)


@pytest.mark.unit
def test_build_filter_spec_partial_timepoint_ignored():
    spec = build_filter_spec("S0", None, None, [None, 5], None, None)
    assert spec.timepoint_range is None


@pytest.mark.unit
def test_slider_bounds_degenerate_range():
    b = slider_bounds(5.0, 5.0)
    assert b["min"] == 5.0
    assert b["max"] == 6.0
    assert b["step"] > 0
    assert b["value"] == [5.0, 6.0]


@pytest.mark.unit
def test_slider_bounds_normal_range():
    b = slider_bounds(0.0, 100.0)
    assert b["min"] == 0.0
    assert b["max"] == 100.0
    assert b["step"] == pytest.approx(1.0)
    assert b["value"] == [0.0, 100.0]


@pytest.mark.unit
def test_table_column_defs_marks_numeric_columns():
    defs = table_column_defs(["scene_key", "timepoint", "gpu_volume_um3", "predicted_class"])
    by_field = {d["field"]: d for d in defs}
    assert by_field["timepoint"]["type"] == "numericColumn"
    assert by_field["gpu_volume_um3"]["type"] == "numericColumn"
    assert "type" not in by_field["scene_key"]
    assert all(d["sortable"] and d["filter"] for d in defs)


@pytest.mark.unit
def test_table_columns_for_includes_keys_and_selected_y(tmp_path):
    store = _make_store(tmp_path)
    cols = table_columns_for(store, "volume", ("area",))
    assert "scene_key" in cols
    assert "timepoint" in cols
    assert "track_id" in cols
    assert "predicted_class" in cols
    assert cols[-2:] == ["volume", "area"]


@pytest.mark.unit
def test_table_columns_for_untracked_drops_empty_track_id(tmp_path):
    store = _make_untracked_store(tmp_path)
    cols = table_columns_for(store, "volume", tracked=False)
    assert "track_id" not in cols
    assert cols == ["scene_key", "timepoint", "object_id", "predicted_class", "volume"]


# --------------------------------------------------- F39/F40 classifier helpers


@pytest.mark.unit
def test_classifier_options_lists_runs_newest_first(tmp_path):
    # F39: the Classifier Select options come from list_prediction_sources, newest
    # first, exposing the run NAME as both label and value.
    _make_store_two_classifiers(tmp_path)
    opts = classifier_options(str(tmp_path))
    values = [o["value"] for o in opts]
    assert len(values) == 2
    assert all(o["label"] == o["value"] for o in opts)
    assert "rf_new" in values[0]  # newest run first


@pytest.mark.unit
def test_classifier_options_empty_for_no_project():
    # No project root (or a project with no predictions) yields no options so the
    # Classifier control stays hidden.
    assert classifier_options(None) == []
    assert classifier_options("") == []


@pytest.mark.unit
def test_active_classifier_text_describes_primary_and_compares():
    assert active_classifier_text("rf_v2") == "Classifier: rf_v2"
    assert active_classifier_text(None) == "Classifier: none"
    # Extras that repeat the primary don't inflate the compared count.
    text = active_classifier_text("rf_v2", ["rf_v1", "rf_v2", "rf_v3"])
    assert text == "Classifier: rf_v2 (+2 compared)"


@pytest.mark.unit
def test_classifier_color_column_maps_run_to_class_column():
    # The primary run colors by predicted_class; a compared run by class__<suffix>.
    assert classifier_color_column("rf_v2", "rf_v2") == "predicted_class"
    assert classifier_color_column("2025-run", "rf_v2") == "class___2025_run"
    # The default sentinel / a missing name is no override.
    assert classifier_color_column(PANEL_CLASSIFIER_DEFAULT, "rf_v2") is None
    assert classifier_color_column(None, "rf_v2") is None


@pytest.mark.unit
def test_panel_classifier_options_only_lists_runs_when_comparing():
    # With no comparison runs the panel control offers only the default sentinel
    # (nothing to compare); with extras it lists the primary + each compared run.
    only_default = panel_classifier_options("rf_v2", [])
    assert [o["value"] for o in only_default] == [PANEL_CLASSIFIER_DEFAULT]
    opts = panel_classifier_options("rf_v2", ["rf_v1", "rf_v2"])
    values = [o["value"] for o in opts]
    # default first, then primary, then the compared run (primary not duplicated).
    assert values == [PANEL_CLASSIFIER_DEFAULT, "rf_v2", "rf_v1"]


@pytest.mark.unit
def test_resolve_panel_color_by_override_and_fallback():
    # A per-panel classifier choice overrides the shared color-by with that run's
    # class column; the default sentinel falls back to the shared color-by.
    assert resolve_panel_color_by("rf_v1", "predicted_class", "rf_v2") == "class__rf_v1"
    assert resolve_panel_color_by("rf_v2", "volume", "rf_v2") == "predicted_class"
    assert resolve_panel_color_by(PANEL_CLASSIFIER_DEFAULT, "volume", "rf_v2") == "volume"
    assert resolve_panel_color_by(None, None, "rf_v2") is None


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_builds_layout(tmp_path):
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    assert app.layout is not None
    # The color map for predicted_class was built.
    assert isinstance(app._bfs_color_map, dict)


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_has_mp4_fps_and_rail_resize_and_preset_widgets(tmp_path):
    # F70/F72/F69: the FPS NumberInput, rail drag handle + px store, and the preset
    # path caption are all constructed in the built layout.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    fps = _find_component(app.layout, "dv-mp4-fps")
    assert fps is not None
    assert fps.value == MP4_FPS_DEFAULT and fps.min == MP4_FPS_MIN and fps.max == MP4_FPS_MAX
    assert _find_component(app.layout, "dv-rail-resizer") is not None
    px = _find_component(app.layout, "dv-navbar-px")
    assert px is not None and px.data == NAVBAR_WIDTHS["wide"]
    # F69: the caption naming where presets / exports are written, plus the path.
    caption = _find_component(app.layout, "dv-preset-paths")
    assert caption is not None
    assert str(tmp_path) in str(caption.children)


def _find_component(node, comp_id):
    """Depth-first search a built Dash layout tree for the component with ``id == comp_id``."""
    if getattr(node, "id", None) == comp_id:
        return node
    children = getattr(node, "children", None)
    if children is None:
        return None
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        found = _find_component(child, comp_id)
        if found is not None:
            return found
    return None


def _option_values(data):
    """Normalize a DMC Select/MultiSelect ``data`` list to the set of option values."""
    out = set()
    for opt in data or []:
        out.add(opt["value"] if isinstance(opt, dict) else opt)
    return out


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_tracking_features_appear_in_dropdowns(tmp_path):
    # F22: the X/Y/color/filter dropdown option lists are sourced from the store's
    # column accessors, so the merged tracking_statistics.csv features (trk_*) must
    # show up automatically — confirming the option lists are NOT hardcoded.
    store = _make_store_with_tracking_stats(tmp_path)
    numeric = store.numeric_feature_columns()
    assert "trk_displacement" in numeric
    assert "trk_linearity" in numeric
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    from types import SimpleNamespace

    from bfs2.ui.dashboard.feature_browser import wiring_from_ctx

    x_opts = _option_values(_find_deep(app.layout, "dv-x").data)
    y_opts = _option_values(_find_deep(app.layout, "dv-y").data)
    # The feature filter rows are added from the feature browser over the numeric columns.
    numfilter_opts = wiring_from_ctx(SimpleNamespace(store=store)).columns("numeric")
    assert "trk_displacement" in x_opts
    assert "trk_displacement" in y_opts
    assert "trk_displacement" in numfilter_opts


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_color_by_dropdowns_offer_track_id(tmp_path):
    # "Color by" (rail + right-click menu) must offer track_id as a discrete color,
    # even though it's numeric (so it's not in the categorical set).
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    assert "track_id" in _option_values(_find_component(app.layout, "dv-color").data)
    assert "track_id" in _option_values(_find_deep(app.layout, "dv-ctx-color").data)


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_unselected_centroids_controls_present(tmp_path):
    # The grey unselected-centroids overlay checkbox + opacity slider exist.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    assert _find_component(app.layout, "dv-3d-show-unselected") is not None
    assert _find_component(app.layout, "dv-3d-unselected-opacity") is not None


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_chart_type_control_offers_scatter3d(tmp_path):
    # F23: scatter3d must be a selectable chart-type option (it was clipped by the
    # 10-item vertical SegmentedControl on the narrow rail; now a searchable Select).
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    type_ctl = _find_component(app.layout, "dv-chart-type")
    assert "scatter3d" in _option_values(type_ctl.data)


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_x_units_control_offers_frames_minutes_hours(tmp_path):
    # F49: the X-units SegmentedControl offers THREE options — Frames/Minutes/Hours
    # — and still defaults to Frames.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    x_units = _find_component(app.layout, "dv-x-units")
    assert _option_values(x_units.data) == {"frames", "minutes", "hours"}
    assert x_units.value == "frames"


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_napari_poll_and_heartbeat_intervals_throttled(tmp_path):
    # F78: the reverse-channel napari poll (and its per-tick heartbeat write) ran
    # every 1 s, flooding the console/network. Throttle the poll to 5 s (latency-only,
    # no liveness impact) and the heartbeat to 4 s (still inside ipc.is_alive's 6 s
    # staleness window). The Flask access log for these is silenced in launch.py.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    assert _find_component(app.layout, "dv-napari-poll").interval == 5000
    assert _find_component(app.layout, "dv-heartbeat").interval == 4000
    # Heartbeat must stay strictly under the 6 s liveness window or napari would
    # falsely flag the dashboard as dead between ticks.
    assert _find_component(app.layout, "dv-heartbeat").interval < 6000


def _find_deep(node, comp_id):
    """Search a Dash tree by id, ALSO descending into dash-dynamic-grid-layout ``items``.

    The unified grid (F35) holds its panels in ``DashGridLayout.items`` (a prop,
    not ``children``), so the plain :func:`_find_component` can't reach the
    singleton ``dv-chart`` / ``dv-lineage`` graphs nested inside the draggable
    wrappers. This variant follows both ``children`` and ``items``.
    """
    if getattr(node, "id", None) == comp_id:
        return node
    branches = []
    children = getattr(node, "children", None)
    if children is not None:
        branches.extend(children if isinstance(children, (list, tuple)) else [children])
    branches.extend(getattr(node, "items", None) or [])
    for child in branches:
        found = _find_deep(child, comp_id)
        if found is not None:
            return found
    return None


def _first_descendant_id(node):
    """First non-None id found anywhere under ``node`` (depth-first), or None."""
    nid = getattr(node, "id", None)
    if nid is not None:
        return nid
    children = getattr(node, "children", None)
    if children is None:
        return None
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        found = _first_descendant_id(child)
        if found is not None:
            return found
    return None


def _find_stack_containing(node, comp_ids):
    """Find the INNERMOST node whose list ``children`` descend-contain every id in ``comp_ids``.

    Recurses first so the deepest qualifying node wins — that is the main-area
    Stack where the KPI row, the fit controls and the grid are SEPARATE sibling
    children, letting the relative ORDER be asserted (F47).
    """
    branches = []
    children = getattr(node, "children", None)
    as_list = None
    if children is not None:
        as_list = children if isinstance(children, (list, tuple)) else [children]
        branches.extend(as_list)
    branches.extend(getattr(node, "items", None) or [])
    for child in branches:
        found = _find_stack_containing(child, comp_ids)
        if found is not None:
            return found
    if isinstance(children, (list, tuple)) and all(_find_deep(node, cid) is not None for cid in comp_ids):
        return node
    return None


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_unified_grid_uses_items_and_holds_every_panel(tmp_path):
    # F35: there is ONE unified grid (dv-grid). It must be a DashGridLayout
    # constructed with items= (a list of DraggableWrapper) — NOT children= — and
    # must hold the two primary singletons (so their stable graphs render). A
    # children= grid would have raised on build; this asserts the items contract.
    import dash_dynamic_grid_layout as dgl

    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    grid = _find_component(app.layout, "dv-grid")
    assert isinstance(grid, dgl.DashGridLayout)
    assert isinstance(grid.items, (list, tuple)) and grid.items
    assert all(isinstance(it, dgl.DraggableWrapper) for it in grid.items)
    assert {it.id for it in grid.items} == set(PRIMARY_PANEL_IDS)
    # The old split grid must be gone.
    assert _find_component(app.layout, "dv-grid-extra") is None
    # The singleton graphs live INSIDE the unified grid's items.
    assert _find_deep(app.layout, "dv-chart") is not None
    assert _find_deep(app.layout, "dv-lineage") is not None
    # F35: the panel-set store is seeded with the two primaries.
    assert _find_component(app.layout, "dv-panels").data == default_unified_panels()


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_grid_initial_itemlayout_spans_full_rows(tmp_path):
    # The grid must MOUNT with a full-height (12-row) itemLayout so it fills the card
    # on first paint — not the stacked >12-row fallback that loaded Y-compressed until
    # "Even split" was clicked. (The component renders from itemLayout, not currentLayout.)
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    grid = _find_component(app.layout, "dv-grid")
    assert grid.itemLayout, "grid mounts with an itemLayout"
    assert max(it["y"] + it["h"] for it in grid.itemLayout) == 12


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_top_toolbar_and_maximize_controls_present(tmp_path):
    # F36: a top "Add panel" menu (not an expanded palette). F38: a maximized-view
    # close button and a per-panel maximize control on each primary panel.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    assert _find_component(app.layout, "dv-add-menu-target") is not None
    assert _find_component(app.layout, "dv-maximize-close") is not None
    assert _find_component(app.layout, "dv-maximized") is not None
    # Each primary panel carries a pattern-matching maximize control.
    for pid in PRIMARY_PANEL_IDS:
        assert _find_deep(app.layout, {"type": "dv-maximize", "panel": pid}) is not None


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_context_menu_config_dropdowns_paint_above_menu(tmp_path):
    # Bug fix: the per-panel right-click config menu (Paper #dv-context-menu) is
    # position:fixed zIndex:5000. Its Mantine comboboxes portal their option list
    # to <body> at the default popover z-index (300), so without an override the
    # dropdown paints BEHIND the menu and option clicks hit the menu instead of the
    # option -- the selection never applies. Each config dropdown must carry a
    # comboboxProps zIndex ABOVE the menu Paper so the options are clickable.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    menu = _find_deep(app.layout, "dv-context-menu")
    assert menu is not None
    menu_z = menu.style["zIndex"]
    for cid in ("dv-ctx-type", "dv-ctx-x", "dv-ctx-y", "dv-ctx-color"):
        ctl = _find_deep(app.layout, cid)
        assert ctl is not None, cid
        assert ctl.comboboxProps["zIndex"] > menu_z, cid


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_rebuilds_grid_items_for_added_and_maximized_panels(tmp_path):
    # F35/F38: rebuilding the grid items for a model with an extra panel, and
    # applying the maximize geometry, must construct without error (the items= /
    # DraggableWrapper contract holds for every panel, including extras and the
    # maximized full-view geometry).
    import dash_dynamic_grid_layout as dgl

    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    grid = _find_component(app.layout, "dv-grid")
    # Simulate _render_grid for a model with an added extra box panel.
    panels = [*default_unified_panels(), {"id": "panel-1", "type": "box"}]
    layout = sync_layout(panels, grid.itemLayout)
    # Maximize the extra panel and rebuild the grid items the same way the callback
    # does — this must not raise.
    max_layout = maximize_item_layout(layout, "panel-1")
    rebuilt = dgl.DashGridLayout(id="dv-grid", items=[], itemLayout=max_layout)
    assert rebuilt.itemLayout == max_layout
    # The maximized panel fills the grid; primaries are parked (h=0).
    by_id = {item["i"]: item for item in max_layout}
    assert by_id["panel-1"]["w"] == GRID_COLS
    assert by_id[PRIMARY_CHART_PANEL_ID]["h"] == 0


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_table_is_addable_panel_not_bottom_card(tmp_path):
    # F46: the filtered-objects table is now an ADDABLE panel, not an always-on
    # bottom card. The singleton bottom-card ids must be gone, the palette must
    # offer "table", and building a table panel (the AgGrid + per-panel rows-per-
    # page Select with pattern-matching ids) must not raise.
    import dash_dynamic_grid_layout as dgl

    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    # The permanent bottom table card + its controls are removed.
    assert _find_component(app.layout, "dv-table") is None
    assert _find_component(app.layout, "dv-table-page-size") is None
    assert _find_component(app.layout, "dv-sort-y") is None
    assert _find_component(app.layout, "dv-table-csv-btn") is None
    # The palette offers the "table" type.
    assert _find_deep(app.layout, {"type": "dv-palette-add", "ptype": "table"}) is not None
    # Building a table panel via the same wrapper _render_grid uses must construct;
    # the panel carries the pattern-matching AgGrid + rows-per-page Select ids.
    wrapper = app._bfs_panel_wrapper({"id": "panel-1", "type": "table"})
    assert isinstance(wrapper, dgl.DraggableWrapper)
    assert _find_deep(wrapper, {"type": "dv-panel-table", "panel": "panel-1"}) is not None
    assert _find_deep(wrapper, {"type": "dv-panel-table-page", "panel": "panel-1"}) is not None
    # V5-REVIEW-MED3: the table panel restores its CSV export — an "Export CSV"
    # button keyed to the panel (its clientside callback flips the grid's
    # exportDataAsCsv). The grid keeps csvExportParams for the filename.
    assert _find_deep(wrapper, {"type": "dv-panel-table-export", "panel": "panel-1"}) is not None


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_extra_panel_graph_has_min_height_for_axis_title(tmp_path):
    # F61: an extra palette panel's Graph reserves a min-height (PANEL_GRAPH_MIN_HEIGHT)
    # so the X-axis title (kept on-screen by the builder's automargin) is not clipped
    # in the small multi-panel grid.

    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    wrapper = app._bfs_panel_wrapper({"id": "panel-1", "type": "trellis"})
    graph = _find_deep(wrapper, {"type": "dv-panel-graph", "panel": "panel-1"})
    assert graph is not None
    assert graph.style.get("minHeight") == PANEL_GRAPH_MIN_HEIGHT


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_panels_fill_their_grid_cell(tmp_path):
    # F63: every panel graph FILLS its grid cell — height/width 100% + responsive
    # config — and the grid pins draggableChildStyle to full height so the panel
    # Card stretches edge-to-edge (no grey bars). Confirm the primary chart, the
    # primary lineage, and an extra panel all carry the fill sizing.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))

    chart = _find_deep(app.layout, "dv-chart")
    assert chart.style.get("height") == "100%" and chart.style.get("width") == "100%"
    assert chart.config.get("responsive") is True

    # F20/F64: the lineage is self-sized when UNFOCUSED (the figure carries its own
    # width/height so a dense tree scrolls uncompressed; explicit size overrides
    # autosize, so responsive doesn't compress it) and autosized to FIT when focused.
    # responsive True (track the focused fit) + displayModeBar True (pan/zoom/autoscale).
    lineage = _find_deep(app.layout, "dv-lineage")
    assert lineage.style.get("width") == "100%"
    assert lineage.config.get("responsive") is True
    assert lineage.config.get("displayModeBar") is True

    extra = _find_deep(
        app._bfs_panel_wrapper({"id": "panel-1", "type": "line"}), {"type": "dv-panel-graph", "panel": "panel-1"}
    )
    assert extra.style.get("height") == "100%" and extra.style.get("width") == "100%"
    assert extra.config.get("responsive") is True

    # The grid fills each item's content wrapper to the full cell (overrides the
    # default 95% maxHeight / 10px padding that leaves a grey band).
    grid = _find_component(app.layout, "dv-grid")
    assert grid.draggableChildStyle.get("height") == "100%"
    assert grid.draggableChildStyle.get("maxHeight") == "100%"
    assert grid.draggableChildStyle.get("padding") == 0


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_has_even_split_button(tmp_path):
    # F64: an "Even split" button sits next to the "Add panel" control.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    assert _find_component(app.layout, "dv-even-split") is not None


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_grid_uses_twelve_cols_at_every_breakpoint(tmp_path):
    # F64 GUARD (the even-split "splits in x but not y" root cause): every layout
    # (even_tile_layout, default/maximize geometry) assumes GRID_COLS (12) columns.
    # If the responsive grid drops below 12 cols at a narrow width, a tile like
    # lineage (x=6, w=6) overflows the column budget and WRAPS to the next row — the
    # reported symptom. The grid must therefore use GRID_COLS at every breakpoint.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    grid = _find_component(app.layout, "dv-grid")
    assert grid is not None
    assert set(grid.cols.values()) == {GRID_COLS}, grid.cols


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_grid_is_persistent_not_remounted(tmp_path):
    # F64 PERF: the grid is a PERSISTENT component — the render callback updates its
    # items/itemLayout in place rather than swapping grid-card.children (which would
    # tear down + re-render EVERY panel on each add/maximize, blanking all plots for
    # seconds). So the grid card's direct child IS the DashGridLayout (no keyed
    # remount wrapper), and there is no dv-relayout remount-signal store.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    card = _find_component(app.layout, "dv-grid-card")
    assert card is not None
    assert getattr(card.children, "id", None) == "dv-grid", "grid card child must be the persistent grid"
    assert _find_component(app.layout, "dv-relayout") is None


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_minimal_default_and_regression_at_top_and_qc_default(tmp_path):
    # F45: the grid opens with just the two primary singletons (minimal default).
    # F73: the plot GRID renders FIRST (top of the main area, filling the canvas),
    # with the KPI stats and the regression Fit controls compact BENEATH it.
    # The QC mode SegmentedControl defaults to "exclude" (Hide flagged).
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    # F45: the seeded panel set is just the two primaries (the built-in minimal
    # default's single extra panel is added by the bootstrap callback at runtime).
    assert _find_component(app.layout, "dv-panels").data == default_unified_panels()
    grid = _find_component(app.layout, "dv-grid")
    assert {it.id for it in grid.items} == set(PRIMARY_PANEL_IDS)
    # The fit controls + the grid are both present; the fit controls are not tucked
    # in the sidebar/below the chart.
    assert _find_component(app.layout, "dv-fit-run") is not None
    assert _find_component(app.layout, "dv-fit-models") is not None
    # F73/P1-11: the compact KPI strip is the top row of the main column, then the
    # plot grid (so the draggable panels fill the canvas right of the rail), with the
    # fit controls BENEATH it. Find the main container and compare sibling positions.
    main_stack = _find_stack_containing(app.layout, ["dv-kpis", "dv-grid", "dv-fit-run"])
    assert main_stack is not None
    order = [_first_descendant_id(child) for child in main_stack.children]

    def _idx(cid):
        return next(i for i, child in enumerate(main_stack.children) if _find_deep(child, cid) is not None)

    assert _idx("dv-kpis") < _idx("dv-grid") < _idx("dv-fit-run")
    assert order  # the stack has positional children
    # The QC mode opens on "exclude" (Hide flagged); with the outlier rule off by
    # default, nothing is hidden.
    assert _find_component(app.layout, "dv-qc-mode").value == "exclude"


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_main_is_top_aligned_flex_column_with_growing_grid(tmp_path):
    # F73 GUARD: the main content must be a flex COLUMN (so children stack top→
    # bottom from the top, never bottom-aligned like the old fixed-height ScrollArea)
    # and the plot grid card must flex-GROW so the panels fill the canvas instead of
    # collapsing to a short block under a tall empty band. Reintroducing a
    # bottom-aligning / content-sized wrapper would fail here.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    main_col = _find_stack_containing(app.layout, ["dv-kpis", "dv-grid", "dv-fit-run"])
    assert main_col is not None
    col_style = getattr(main_col, "style", {}) or {}
    assert col_style.get("display") == "flex"
    assert col_style.get("flexDirection") == "column"
    # The column is BOUNDED to the viewport (a calc minus the header/padding) and
    # scrolls internally — not a bare unbounded 100vh that would push the grid off.
    height = str(col_style.get("height", ""))
    assert height.startswith("calc(") and height != "100vh"
    assert col_style.get("overflowY") == "auto"
    # The grid card (parent of dv-grid) flex-grows to consume the column's slack.
    grid_card = next(c for c in main_col.children if _find_deep(c, "dv-grid") is not None)
    grid_flex = str((getattr(grid_card, "style", {}) or {}).get("flex", ""))
    assert grid_flex.startswith("1"), grid_flex


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_navbar_does_not_override_fixed_position(tmp_path):
    # F73 GUARD (the real root cause): Mantine's AppShell gives the navbar
    # ``position: fixed`` so it sits BESIDE <main> (which gets a matching
    # padding-left). A ``style={"position": "relative"/"static"}`` override puts the
    # navbar back into normal flow, where it STACKS above <main> and shoves the whole
    # plot canvas ~one viewport down (the empty-band bug). The navbar must NOT set a
    # non-fixed position.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    navbar = _find_component(app.layout, "dv-navbar")
    assert navbar is not None
    pos = (getattr(navbar, "style", {}) or {}).get("position")
    assert pos in (None, "fixed"), f"navbar position override {pos!r} breaks the AppShell side-by-side layout"


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_classifier_controls_present_with_multiple_runs(tmp_path):
    # F39/F40: with two classifier runs (one primary + one merged extra) the app
    # builds, exposes the Classifier Select + Compare MultiSelect (seeded with the
    # store's active selection), surfaces the active run, exposes a per-run
    # class__<run> comparison column, and renders a per-panel "Color by classifier"
    # control. Component construction (the dict-pattern ids etc.) must not raise —
    # a pure-helper test would not catch that.
    store = _make_store_two_classifiers(tmp_path)
    # The merge exposed a per-run comparison column for the extra run.
    assert any(c.startswith("class__") for c in store.all_columns())
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    classifier_ctl = _find_component(app.layout, "dv-classifier")
    compare_ctl = _find_component(app.layout, "dv-compare-classifiers")
    assert classifier_ctl is not None and compare_ctl is not None
    # The primary defaults to the newest run; the extra is pre-selected to compare.
    assert classifier_ctl.value == store.sources.predictions_name
    assert compare_ctl.value == [s.name for s in store.sources.extra_predictions]
    # The active classifier is surfaced in the status text.
    status = _find_component(app.layout, "dv-classifier-status")
    assert status.children == active_classifier_text(
        store.sources.predictions_name, [s.name for s in store.sources.extra_predictions]
    )
    # Per-panel "Color by classifier" controls render for the primary chart and as
    # a pattern-matching component; the lineage primary has none (no color-by).
    assert _find_deep(app.layout, {"type": "dv-panel-classifier", "panel": PRIMARY_CHART_PANEL_ID}) is not None
    assert _find_deep(app.layout, {"type": "dv-panel-classifier", "panel": PRIMARY_LINEAGE_PANEL_ID}) is None


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_right_click_config_menu_present(tmp_path):
    # F67/F68: the right-click config menu carries the per-panel config controls
    # (chart type, X, Y, Color-by, X/Y binning) plus the active-panel tracking
    # store. Construction (the menu + its controls) must not raise — a pure-helper
    # test would not catch a bad component build.
    store = _make_store(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    # The store tracking which panel the menu targets.
    assert _find_component(app.layout, "dv-ctx-panel") is not None
    # Each config control is present inside the floating menu.
    for cid in (
        "dv-ctx-type",
        "dv-ctx-x",
        "dv-ctx-y",
        "dv-ctx-color",
        "dv-ctx-xbin-mode",
        "dv-ctx-xbin-val",
        "dv-ctx-ybin-mode",
        "dv-ctx-ybin-val",
    ):
        assert _find_component(app.layout, cid) is not None, cid
    # The metadata sub-container the hover callback writes into is still present.
    assert _find_component(app.layout, "dv-context-meta") is not None
    # The X/Y bin-mode SegmentedControl offers the three modes.
    xbin = _find_component(app.layout, "dv-ctx-xbin-mode")
    assert _option_values(xbin.data) == set(BIN_MODES)


@pytest.mark.unit
def test_scatter3d_query_path_returns_centroids(tmp_path):
    # F23: the scatter3d data path feeds get_track_centroids_3d -> build_scatter3d.
    # Confirm the centroid query returns per-track rows with centroid_{x,y,z}.
    feat = tmp_path / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 0, 1],
            "object_id": [1, 1, 2, 2],
            "gpu_centroid_x_um": [0.0, 0.0, 5.0, 5.0],
            "gpu_centroid_y_um": [0.0, 0.0, 5.0, 5.0],
            "gpu_centroid_z_um": [0.0, 0.0, 5.0, 5.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = tmp_path / "tracked" / "Position_S0"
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
    store = TrackDataStore(discover_sources(tmp_path))
    df = store.get_track_centroids_3d(scene="S0")
    assert set(df["track_id"]) == {100, 200}
    assert {"centroid_x", "centroid_y", "centroid_z"}.issubset(df.columns)


@pytest.mark.unit
def test_parse_args_and_build_config():
    args = parse_args(["--project-root", "/p", "--mask-dirs", "/m", "--source-type", "zarr", "--session-id", "abc"])
    cfg = build_config(args)
    assert cfg.project_root == "/p"
    assert cfg.source_type == "zarr"
    assert cfg.session_id == "abc"
    assert cfg.mask_dirs == ["/m"]
    # Annotation defaults off.
    assert cfg.annotation_mode is False
    assert cfg.annotation_classes == ""
    assert cfg.annotation_save_name == "annotations"
    assert cfg.annotation_add_timestamp is True


@pytest.mark.unit
def test_parse_args_build_config_annotation_flags():
    args = parse_args(
        [
            "--project-root",
            "/p",
            "--session-id",
            "abc",
            "--annotation-mode",
            "--annotation-classes",
            "a,b,c",
            "--annotation-save-name",
            "foo",
            "--annotation-add-timestamp",
            "0",
            "--annotation-file",
            "/p/annotations/prev.json",
        ]
    )
    cfg = build_config(args)
    assert cfg.annotation_mode is True
    assert cfg.annotation_classes == "a,b,c"
    assert cfg.annotation_save_name == "foo"
    assert cfg.annotation_add_timestamp is False
    assert cfg.annotation_file == "/p/annotations/prev.json"


@pytest.mark.unit
def test_find_free_port_returns_int():
    port = find_free_port()
    assert isinstance(port, int)
    assert port > 0


@pytest.mark.unit
def test_single_track_selection():
    assert _single_track([5]) == 5
    assert _single_track([]) is None
    assert _single_track(["1", "2"]) is None
    assert _single_track(None) is None


@pytest.mark.unit
def test_resolve_scene_folder_matches_by_normalized_token(monkeypatch):
    # Dashboard sends normalized "S1"; the loader needs the real long folder name.
    folders = ["20260220_H2B lumenoid_..._S0", "20260220_H2B lumenoid_..._S1"]
    monkeypatch.setattr("bfs2.visualization.napari_viewer.discover_positions", lambda _d: folders)
    assert _resolve_scene_folder("/mask", "S1", "tif") == folders[1]


@pytest.mark.unit
def test_resolve_scene_folder_falls_back_when_no_match(monkeypatch):
    monkeypatch.setattr("bfs2.visualization.napari_viewer.discover_positions", lambda _d: ["only_S0"])
    # No S9 folder -> return the requested value unchanged (store re-normalizes it).
    assert _resolve_scene_folder("/mask", "S9", "tif") == "S9"


@pytest.mark.unit
def test_resolve_scene_folder_empty_inputs():
    assert _resolve_scene_folder("", "S0", "tif") == "S0"
    assert _resolve_scene_folder("/mask", None, "tif") is None


@pytest.mark.unit
def test_click_to_track_and_timepoint_extracts_both():
    click = {"points": [{"customdata": [123], "x": 7}]}
    track_id, tp = click_to_track_and_timepoint(click, "timepoint")
    assert track_id == 123
    assert tp == 7


@pytest.mark.unit
def test_click_to_track_and_timepoint_rounds_float_x():
    click = {"points": [{"customdata": [5], "x": 12.6}]}
    track_id, tp = click_to_track_and_timepoint(click, "timepoint")
    assert track_id == 5
    assert tp == 13


@pytest.mark.unit
def test_click_to_track_and_timepoint_missing_customdata():
    click = {"points": [{"x": 4}]}
    track_id, tp = click_to_track_and_timepoint(click, "timepoint")
    assert track_id is None
    assert tp is None


@pytest.mark.unit
def test_click_to_track_and_timepoint_none_and_empty():
    assert click_to_track_and_timepoint(None, "timepoint") == (None, None)
    assert click_to_track_and_timepoint({}, "timepoint") == (None, None)
    assert click_to_track_and_timepoint({"points": []}, "timepoint") == (None, None)


@pytest.mark.unit
def test_click_to_track_and_timepoint_non_timepoint_x_is_none():
    # When X is not "timepoint" we still get the track id, but no timepoint.
    click = {"points": [{"customdata": [9], "x": 42.0}]}
    track_id, tp = click_to_track_and_timepoint(click, "volume")
    assert track_id == 9
    assert tp is None


@pytest.mark.unit
def test_click_to_track_and_timepoint_non_numeric_x_is_none():
    click = {"points": [{"customdata": [9], "x": "not-a-number"}]}
    track_id, tp = click_to_track_and_timepoint(click, "timepoint")
    assert track_id == 9
    assert tp is None


@pytest.mark.unit
def test_click_to_track_and_timepoint_scatter3d_uses_customdata_timepoint():
    # scatter3d's X is a spatial axis, but customdata[1] carries the timepoint —
    # so a click still resolves the frame (the fix for "scatter3d loads track 1").
    click = {"points": [{"customdata": [5, 12]}]}
    assert click_to_track_and_timepoint(click, "centroid_x") == (5, 12)


@pytest.mark.unit
def test_click_to_track_and_timepoint_customdata_beats_x():
    # When both exist, customdata[1] wins over the X value.
    click = {"points": [{"customdata": [5, 12, "mitotic", 0.9], "x": 99}]}
    assert click_to_track_and_timepoint(click, "volume") == (5, 12)


@pytest.mark.unit
def test_click_to_track_and_timepoint_falls_back_to_x_when_no_cd_timepoint():
    # Mean mode: customdata has only the track id, so fall back to X (timepoint axis).
    assert click_to_track_and_timepoint({"points": [{"customdata": [5], "x": 7}]}, "timepoint") == (5, 7)
    # customdata[1] is None -> also falls back.
    assert click_to_track_and_timepoint({"points": [{"customdata": [5, None], "x": 7}]}, "timepoint") == (5, 7)


@pytest.mark.unit
def test_click_point_xy_extracts_2d_coords():
    assert click_point_xy({"points": [{"x": 3.5, "y": 9.0}]}) == (3.5, 9.0, None)


@pytest.mark.unit
def test_click_point_xy_extracts_3d_coords():
    assert click_point_xy({"points": [{"x": 1.0, "y": 2.0, "z": 3.0}]}) == (1.0, 2.0, 3.0)


@pytest.mark.unit
def test_click_point_xy_none_and_non_numeric():
    assert click_point_xy(None) == (None, None, None)
    assert click_point_xy({"points": []}) == (None, None, None)
    # Each coordinate is independently None when missing/non-numeric.
    assert click_point_xy({"points": [{"x": "bad", "y": 4}]}) == (None, 4.0, None)


@pytest.mark.unit
def test_build_dblclick_highlight_assembles_payload():
    # Track id + timepoint (customdata) plus the plotted x/y -> the store payload.
    click = {"points": [{"customdata": [42, 7], "x": 1.5, "y": 2.5}]}
    assert build_dblclick_highlight(click, "centroid_x") == {
        "track_id": 42,
        "timepoint": 7,
        "x": 1.5,
        "y": 2.5,
        "z": None,
    }


@pytest.mark.unit
def test_build_dblclick_highlight_none_when_no_track():
    # No resolvable track id -> None, so a stray click never clobbers the highlight.
    assert build_dblclick_highlight({"points": [{"x": 1, "y": 2}]}, "timepoint") is None
    assert build_dblclick_highlight(None, "timepoint") is None


@pytest.mark.unit
def test_resolve_highlight_xy_2d_3d_and_missing():
    import pandas as pd

    from bfs2.analytics.track_plots import ChartSpec

    df2d = pd.DataFrame({"track_id": [5, 5, 9], "timepoint": [3, 4, 3], "tp": [3.0, 4.0, 3.0], "vol": [1.0, 2.0, 9.0]})
    spec2d = ChartSpec(chart_type="line", x="tp", y="vol")
    # 2D: the (track 5, t=3) point's plotted x/y come from THIS plot's own columns.
    assert resolve_highlight_xy(df2d, spec2d, 5, 3, is_3d=False) == (3.0, 1.0, None)
    df3d = pd.DataFrame(
        {
            "track_id": [5, 9],
            "timepoint": [3, 3],
            "centroid_x": [1.0, 7.0],
            "centroid_y": [2.0, 8.0],
            "centroid_z": [3.0, 9.0],
        }
    )
    spec3d = ChartSpec(chart_type="scatter3d")
    # 3D: resolved from the centroid columns regardless of spec.x/y.
    assert resolve_highlight_xy(df3d, spec3d, 5, 3, is_3d=True) == (1.0, 2.0, 3.0)
    # Point absent in this plot (wrong timepoint) or no track id -> None.
    assert resolve_highlight_xy(df3d, spec3d, 5, 99, is_3d=True) is None
    assert resolve_highlight_xy(df2d, spec2d, None, 3, is_3d=False) is None


@pytest.mark.unit
def test_dblclick_highlight_sits_on_the_point_of_a_timepoint_axis_in_minutes_or_hours():
    # Regression: the chart plots frame 12 at a five-minute interval at X=60 (and at
    # X=1 in hours), but the highlight was placed at the raw frame index, X=12.
    import pandas as pd

    from bfs2.analytics.track_plots import ChartSpec, build_figure

    df = pd.DataFrame({"track_id": [5] * 3, "timepoint": [11, 12, 13], "vol": [1.0, 2.0, 3.0]})
    for unit, expected in (("minutes", 60.0), ("hours", 1.0)):
        spec = ChartSpec(chart_type="line", x="timepoint", y="vol", x_time_interval_min=5.0, x_time_unit=unit)
        assert resolve_highlight_xy(df, spec, 5, 12, is_3d=False) == (expected, 2.0, None)
        fig = build_figure(df, spec, fast=True)
        plotted = {float(v) for t in fig.data for v in (t.x if t.x is not None else ())}
        apply_dblclick_highlight(fig, {"track_id": 5, "timepoint": 12}, df, spec, is_3d=False)
        marker = next(t for t in fig.data if t.name == "dblclick-highlight")
        assert marker.x[0] == expected and expected in plotted
    # Without an interval the axis stays in frames.
    frames = ChartSpec(chart_type="line", x="timepoint", y="vol", x_time_unit="minutes")
    assert resolve_highlight_xy(df, frames, 5, 12, is_3d=False) == (12.0, 2.0, None)


@pytest.mark.unit
def test_apply_dblclick_highlight_2d_adds_marker_and_annotation():
    import pandas as pd
    import plotly.graph_objects as go

    from bfs2.analytics.track_plots import ChartSpec

    fig = go.Figure()
    df = pd.DataFrame({"track_id": [5], "timepoint": [3], "tp": [1.0], "vol": [2.0]})
    spec = ChartSpec(chart_type="scatter", x="tp", y="vol")
    apply_dblclick_highlight(fig, {"track_id": 5, "timepoint": 3}, df, spec, is_3d=False)
    # One highlight marker trace pinned at the point (resolved from df) + annotation.
    assert any(t.name == "dblclick-highlight" for t in fig.data)
    assert len(fig.layout.annotations) == 1
    assert fig.layout.annotations[0].x == 1.0 and fig.layout.annotations[0].y == 2.0
    assert "T5" in fig.layout.annotations[0].text and "t3" in fig.layout.annotations[0].text


@pytest.mark.unit
def test_apply_dblclick_highlight_3d_adds_scatter3d_marker():
    import pandas as pd
    import plotly.graph_objects as go

    from bfs2.analytics.track_plots import ChartSpec

    fig = go.Figure()
    df = pd.DataFrame({"track_id": [8], "centroid_x": [1.0], "centroid_y": [2.0], "centroid_z": [3.0]})
    apply_dblclick_highlight(fig, {"track_id": 8, "timepoint": None}, df, ChartSpec(chart_type="scatter3d"), is_3d=True)
    hl = [t for t in fig.data if t.name == "dblclick-highlight"]
    assert len(hl) == 1
    assert hl[0].type == "scatter3d"
    # No timepoint -> the label carries only the track id (no " · t").
    assert "T8" in hl[0].text[0] and "·" not in hl[0].text[0]


@pytest.mark.unit
def test_apply_dblclick_highlight_noops_without_point_or_type():
    import pandas as pd
    import plotly.graph_objects as go

    from bfs2.analytics.track_plots import ChartSpec

    df = pd.DataFrame({"track_id": [5], "timepoint": [3], "tp": [1.0], "vol": [2.0]})
    fig = go.Figure()
    # None highlight, a track absent from this plot, and an unhighlightable chart
    # type (aggregate) are all no-ops.
    apply_dblclick_highlight(fig, None, df, ChartSpec(chart_type="scatter", x="tp", y="vol"), is_3d=False)
    apply_dblclick_highlight(
        fig, {"track_id": 999, "timepoint": 3}, df, ChartSpec(chart_type="scatter", x="tp", y="vol"), is_3d=False
    )
    apply_dblclick_highlight(
        fig, {"track_id": 5, "timepoint": 3}, df, ChartSpec(chart_type="histogram", x="tp", y="vol"), is_3d=False
    )
    assert len(fig.data) == 0
    assert len(fig.layout.annotations) == 0


@pytest.mark.unit
def test_navbar_widths_ordered_and_wide_default():
    assert NAVBAR_WIDTHS["narrow"] < NAVBAR_WIDTHS["wide"] < NAVBAR_WIDTHS["wider"]
    # Wide default is wider than the old fixed 330 so labels don't truncate.
    assert NAVBAR_WIDTHS["wide"] > 330


@pytest.mark.unit
def test_push_to_napari_noop_without_session():
    # No project_root/session_id -> no IPC at all (early return, no import error).
    _push_to_napari(DashboardConfig(), "S0", [1], timepoint=3, zoom=True)


@pytest.mark.unit
def test_push_to_napari_forwards_timepoint_and_zoom(monkeypatch):
    cfg = DashboardConfig(project_root="/p", session_id="s", mask_dirs=["/m"])
    captured = {}

    def _fake_write(project_root, session_id, **kwargs):
        captured.update(kwargs)
        captured["project_root"] = project_root
        captured["session_id"] = session_id
        return 1

    import bfs2.visualization.ipc as ipc_mod

    monkeypatch.setattr(ipc_mod, "is_alive", lambda *a, **k: True)
    monkeypatch.setattr(ipc_mod, "write_napari_command", _fake_write)
    # Avoid disk discovery in _resolve_scene_folder.
    monkeypatch.setattr("bfs2.visualization.napari_viewer.discover_positions", lambda _d: [])

    _push_to_napari(cfg, "S0", [42], timepoint=7, zoom=True)

    assert captured["track_ids"] == [42]
    assert captured["timepoint"] == 7
    assert captured["zoom"] is True
    assert captured["mode"] == "overlay"


@pytest.mark.unit
def test_push_to_napari_defaults_no_timepoint_no_zoom(monkeypatch):
    cfg = DashboardConfig(project_root="/p", session_id="s", mask_dirs=["/m"])
    captured = {}

    import bfs2.visualization.ipc as ipc_mod

    monkeypatch.setattr(ipc_mod, "is_alive", lambda *a, **k: True)
    monkeypatch.setattr(ipc_mod, "write_napari_command", lambda *a, **k: captured.update(k) or 1)
    monkeypatch.setattr("bfs2.visualization.napari_viewer.discover_positions", lambda _d: [])

    _push_to_napari(cfg, "S0", [1, 2, 3])

    assert captured["track_ids"] == [1, 2, 3]
    assert captured["timepoint"] is None
    assert captured["zoom"] is False


@pytest.mark.unit
def test_push_to_napari_forwards_annotation_mode_on_cold_launch(monkeypatch):
    # When napari isn't alive yet, _push_to_napari spawns it via launch_napari and
    # must forward the annotation settings from the config (the misclassification
    # workflow). Mirrors the cold-launch path (is_alive False).
    cfg = DashboardConfig(
        project_root="/p",
        session_id="s",
        mask_dirs=["/m"],
        annotation_mode=True,
        annotation_classes="healthy,apoptotic",
        annotation_save_name="myset",
        annotation_add_timestamp=False,
    )
    captured = {}

    import bfs2.visualization.ipc as ipc_mod
    import bfs2.visualization.napari_launch as nl_mod

    monkeypatch.setattr(ipc_mod, "is_alive", lambda *a, **k: False)
    monkeypatch.setattr(ipc_mod, "write_napari_command", lambda *a, **k: 1)
    monkeypatch.setattr(nl_mod, "launch_napari", lambda *a, **k: captured.update(k))
    monkeypatch.setattr("bfs2.visualization.napari_viewer.discover_positions", lambda _d: [])

    _push_to_napari(cfg, "S0", [42])

    assert captured["annotation_mode"] is True
    assert captured["annotation_classes"] == "healthy,apoptotic"
    assert captured["annotation_save_name"] == "myset"
    assert captured["annotation_add_timestamp"] is False
    assert captured["annotation_file"] == ""


@pytest.mark.unit
def test_push_to_napari_does_not_relaunch_during_cold_start(monkeypatch):
    # Duplicate-window fix: while napari is still cold-starting (is_alive False but
    # a launch just happened, within the grace window), a SECOND click must NOT
    # spawn another window — it updates via IPC instead.
    cfg = DashboardConfig(project_root="/p", session_id="s", mask_dirs=["/m"])
    launches = []
    cmds = []

    import bfs2.visualization.ipc as ipc_mod
    import bfs2.visualization.napari_launch as nl_mod

    monkeypatch.setattr(ipc_mod, "is_alive", lambda *a, **k: False)
    monkeypatch.setattr(ipc_mod, "write_napari_command", lambda *a, **k: cmds.append(k) or 1)
    monkeypatch.setattr(nl_mod, "launch_napari", lambda *a, **k: launches.append(k))
    monkeypatch.setattr("bfs2.visualization.napari_viewer.discover_positions", lambda _d: [])

    _push_to_napari(cfg, "S0", [1], timepoint=3, zoom=True, select_cell=True)  # first -> launches
    _push_to_napari(cfg, "S0", [2], timepoint=4, zoom=True, select_cell=True)  # within grace -> no relaunch

    assert len(launches) == 1
    # The second click still reached napari via an IPC command with its selection.
    assert any(c.get("track_ids") == [2] for c in cmds)
    assert all(c.get("select_cell") for c in cmds)


# --------------------------------------------------------------- marker size (FIX A)
@pytest.mark.unit
def test_build_chart_spec_carries_marker_size():
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id", marker_size=14)
    assert spec.marker_size == 14


@pytest.mark.unit
def test_build_chart_spec_marker_size_defaults_to_six():
    spec = build_chart_spec("line", "timepoint", "volume", "(none)", "track_id")
    assert spec.marker_size == 6


# ----------------------------------------------------- metadata columns query (FIX B)
@pytest.mark.unit
def test_query_for_spec_timeseries_includes_metadata_columns(tmp_path):
    store = _make_store(tmp_path)
    # Color/facet by track_id so predicted_class is NOT otherwise requested; the
    # query must still carry track_id, timepoint AND predicted_class for customdata.
    spec = build_chart_spec("line", "timepoint", "volume", "track_id", "track_id")
    df = query_for_spec(store, spec, "S0", [100])
    assert {"track_id", "timepoint", "predicted_class"}.issubset(df.columns)


@pytest.mark.unit
def test_query_for_spec_distribution_unaffected_by_metadata_change(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("histogram", "timepoint", "volume", "(none)", "(none)")
    df = query_for_spec(store, spec, "S0", None)
    # Distribution path is unchanged: still returns the feature column.
    assert "volume" in df.columns


@pytest.mark.unit
def test_query_for_spec_stacked_area_unaffected_by_metadata_change(tmp_path):
    store = _make_store(tmp_path)
    spec = build_chart_spec("stacked_area", "timepoint", "volume", "predicted_class", "(none)")
    df = query_for_spec(store, spec, "S0", None)
    assert {"x", "category", "fraction"}.issubset(df.columns)


# ------------------------------------------------------- metadata menu helper (FIX C)
@pytest.mark.unit
def test_metadata_pairs_full_row():
    pairs = metadata_pairs([100, 7, "G1", 12.5])
    assert pairs == [("Track", "100"), ("Timepoint", "7"), ("Class", "G1"), ("Value", "12.5")]


@pytest.mark.unit
def test_metadata_pairs_scalar_legacy_customdata():
    # Legacy flat customdata (just the track id) still labels the first field.
    assert metadata_pairs(100) == [("Track", "100")]


@pytest.mark.unit
def test_metadata_pairs_none_is_empty():
    assert metadata_pairs(None) == []


@pytest.mark.unit
def test_metadata_pairs_handles_none_value_and_extra_fields():
    pairs = metadata_pairs([5, None, "M", 1.0, "S3", 12, "extra"])
    assert pairs[0] == ("Track", "5")
    assert pairs[1] == ("Timepoint", "—")
    # The object key (P1-13) is labelled; a field beyond the labels gets a generic name.
    assert pairs[4:6] == [("Scene", "S3"), ("Object", "12")]
    assert pairs[6] == ("Field 7", "extra")


# -------------------------------------------------------------- table row cap (FIX E)
@pytest.mark.unit
def test_table_row_limit_lifts_for_single_track():
    assert table_row_limit([100]) == TABLE_NARROW_LIMIT


@pytest.mark.unit
def test_table_row_limit_default_for_no_selection():
    assert table_row_limit([]) == TABLE_DEFAULT_LIMIT
    assert table_row_limit(None) == TABLE_DEFAULT_LIMIT


@pytest.mark.unit
def test_table_row_limit_default_for_broad_selection():
    assert table_row_limit(list(range(50))) == TABLE_DEFAULT_LIMIT


@pytest.mark.unit
def test_table_row_limit_untracked_fetches_up_to_object_cap():
    # The default untracked view is an object table; 500 rows would hide most of a plate.
    assert table_row_limit(None, tracked=False) == DEFAULT_MAX_OBJECTS
    # Stale track ids restored from a saved view must not lift it to the narrow-track limit.
    assert table_row_limit([100], tracked=False) == DEFAULT_MAX_OBJECTS


@pytest.mark.unit
def test_get_table_page_returns_all_rows_for_isolated_track(tmp_path):
    # A single track with MORE timepoints than the default cap must come back in
    # full when the table-callback path lifts the limit via table_row_limit.
    n = TABLE_DEFAULT_LIMIT + 50
    feat = tmp_path / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * (n + 1),
            "timepoint": [*range(n), 0],  # n rows for object 1, 1 row for object 2
            "object_id": [1] * n + [2],
            "volume": [float(i) for i in range(n)] + [999.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = tmp_path / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * (n + 1),
            "timepoint": [*range(n), 0],
            "object_id": [1] * n + [2],
            "track_id": [100] * n + [200],
            "parent_id": [-1] * (n + 1),
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    store = TrackDataStore(discover_sources(tmp_path))

    fspec = build_filter_spec("S0", ["100"], None, None, None, None)
    df = store.get_table_page(["timepoint", "track_id", "volume"], spec=fspec, limit=table_row_limit([100]))
    assert len(df) == n
    assert set(df["track_id"]) == {100}


@pytest.mark.unit
def test_get_table_page_desc_returns_true_largest_under_cap(tmp_path):
    # v2 MED-2: a capped DESC sort must return the TRUE largest rows in SQL, not a
    # capped ASC page reversed client-side (which would return the smallest rows).
    n = 50
    feat = tmp_path / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * n,
            "timepoint": list(range(n)),
            "object_id": list(range(n)),
            "volume": [float(i) for i in range(n)],  # 0..49
        }
    ).to_parquet(feat / "features.parquet")
    store = TrackDataStore(discover_sources(tmp_path))
    # Cap at 5 rows, sort DESC: must be the 5 LARGEST volumes (49..45), not 4..0.
    df = store.get_table_page(["timepoint", "volume"], limit=5, order_by="volume", desc=True)
    assert list(df["volume"]) == [49.0, 48.0, 47.0, 46.0, 45.0]


# --------------------------------------------------------- merge-object filter (F1)
@pytest.mark.unit
def test_find_merge_column_matches_substring_case_insensitive():
    cols = ["gpu_volume_um3", "merge_score", "area"]
    assert find_merge_column(cols) == "merge_score"
    assert find_merge_column(["gpu_MergeFlag_C1", "x"]) == "gpu_MergeFlag_C1"


@pytest.mark.unit
def test_find_merge_column_returns_none_when_absent():
    assert find_merge_column(["volume", "area"]) is None
    assert find_merge_column([]) is None


# --------------------------------------------- generalized categorical filter (F1/F3)
@pytest.mark.unit
def test_build_filter_spec_categorical_filter_on_arbitrary_column():
    from bfs2.analytics.store_filters import CategoricalPredicate

    spec = build_filter_spec("S0", None, None, None, None, None, cat_filter=("cell_type", ["alpha", "beta"]))
    assert spec.categorical == (CategoricalPredicate("cell_type", ("alpha", "beta")),)
    assert spec.classes == ()


@pytest.mark.unit
def test_build_filter_spec_predicted_class_chips_and_cat_filter_both_apply():
    # The class chips and the category filter are two ANDed clauses; the category
    # filter used to be dropped whenever a chip was selected.
    from bfs2.analytics.store_filters import CategoricalPredicate

    spec = build_filter_spec("S0", None, ["G1"], None, None, None, cat_filter=("cell_type", ["alpha"]))
    assert spec.classes == ("G1",)
    assert spec.classes_column == "predicted_class"
    assert spec.categorical == (CategoricalPredicate("cell_type", ("alpha",)),)


@pytest.mark.unit
def test_build_filter_spec_empty_cat_filter_is_no_filter():
    spec = build_filter_spec("S0", None, None, None, None, None, cat_filter=("cell_type", []))
    assert spec.classes == ()
    assert spec.categorical == ()
    assert spec.classes_column == "predicted_class"


@pytest.mark.unit
def test_build_filter_spec_cat_filter_none_default():
    # The default (no cat_filter arg) keeps the historical predicted_class behavior.
    spec = build_filter_spec("S0", None, ["G1"], None, None, None)
    assert spec.classes == ("G1",)
    assert spec.classes_column == "predicted_class"


# ------------------------------------------------------------- trellis columns (F13)
@pytest.mark.unit
def test_build_chart_spec_sets_trellis_cols():
    spec = build_chart_spec("trellis", "timepoint", "volume", "(none)", "predicted_class", trellis_cols=4)
    assert spec.trellis_cols == 4


@pytest.mark.unit
def test_build_chart_spec_trellis_cols_none_keeps_default():
    default = ChartSpec().trellis_cols
    spec = build_chart_spec("trellis", "timepoint", "volume", "(none)", "track_id", trellis_cols=None)
    assert spec.trellis_cols == default


@pytest.mark.unit
def test_build_chart_spec_trellis_cols_nonpositive_keeps_default():
    default = ChartSpec().trellis_cols
    spec = build_chart_spec("trellis", "timepoint", "volume", "(none)", "track_id", trellis_cols=0)
    assert spec.trellis_cols == default


# ------------------------------------------------------------------- presets (F12)
@pytest.mark.unit
def test_preset_from_controls_keeps_known_keys_only():
    values = {
        "scene": "S0",
        "chart_type": "trellis",
        "y": ["volume", "area"],
        "trellis_cols": 6,
        "bogus": "ignored",
    }
    preset = preset_from_controls(values)
    assert preset == {"scene": "S0", "chart_type": "trellis", "y": ["volume", "area"], "trellis_cols": 6}
    assert "bogus" not in preset


@pytest.mark.unit
def test_preset_from_controls_drops_none_values():
    preset = preset_from_controls({"scene": None, "chart_type": "line"})
    assert preset == {"chart_type": "line"}


@pytest.mark.unit
def test_preset_to_control_values_round_trips_known_keys():
    values = {"scene": "S0", "chart_type": "line", "marker_size": 10, "max_tracks": 25}
    restored = preset_to_control_values(preset_from_controls(values))
    assert restored == values


@pytest.mark.unit
def test_preset_to_control_values_rejects_foreign_keys():
    restored = preset_to_control_values({"scene": "S0", "__danger__": "x"})
    assert restored == {"scene": "S0"}


@pytest.mark.unit
def test_preset_to_control_values_empty():
    assert preset_to_control_values(None) == {}
    assert preset_to_control_values({}) == {}


# ------------------------------------------------- panel / view-config helpers (F18/F19/F24)
@pytest.mark.unit
def test_panel_types_include_every_chart_type_plus_lineage_and_table():
    # F46: the palette offers every chart type, the lineage dendrogram, AND the
    # filtered-objects table (an addable panel, not an always-on bottom card).
    from bfs2.analytics.track_plots import CHART_TYPES

    assert set(CHART_TYPES).issubset(set(PANEL_TYPES))
    assert "lineage" in PANEL_TYPES
    assert "table" in PANEL_TYPES
    assert len(PANEL_TYPES) == len(set(PANEL_TYPES))


@pytest.mark.unit
def test_add_panel_accepts_table_type():
    # F46: a table panel is a valid addable panel model.
    panels, layout = add_panel([], [], "table", "panel-1")
    # F65: the entry now carries the full per-panel schema (defaulted axes).
    assert panels[0]["id"] == "panel-1"
    assert panels[0]["type"] == "table"
    assert layout[0]["i"] == "panel-1"


@pytest.mark.unit
def test_make_panel_id_is_stable_string():
    assert make_panel_id(3) == "panel-3"
    assert make_panel_id(0) == "panel-0"


@pytest.mark.unit
def test_next_panel_origin_empty_layout_is_zero():
    assert next_panel_origin(None) == (0, 0)
    assert next_panel_origin([]) == (0, 0)


@pytest.mark.unit
def test_next_panel_origin_stacks_below_lowest_panel():
    layout = [
        {"i": "a", "x": 0, "y": 0, "w": 6, "h": 4},
        {"i": "b", "x": 6, "y": 0, "w": 6, "h": 8},
    ]
    # Lowest occupied row is y=0 + h=8 = 8.
    assert next_panel_origin(layout) == (0, 8)


@pytest.mark.unit
def test_next_panel_origin_ignores_malformed_entries():
    layout = ["not-a-dict", {"i": "a", "y": "bad", "h": 4}, {"i": "b", "x": 0, "y": 2, "w": 6, "h": 3}]
    assert next_panel_origin(layout) == (0, 5)


@pytest.mark.unit
def test_add_panel_appends_model_and_layout():
    panels, layout = add_panel([], [], "scatter", "panel-1")
    # F65: the new panel carries the full per-panel schema; with no defaults its
    # axes default to None (the figure callback falls back to the global controls).
    assert panels[0]["id"] == "panel-1"
    assert panels[0]["type"] == "scatter"
    assert panels[0]["x_bin"] == {"mode": "none"} and panels[0]["y_bin"] == {"mode": "none"}
    assert layout == [{"i": "panel-1", "x": 0, "y": 0, "w": PANEL_DEFAULT_W, "h": PANEL_DEFAULT_H}]
    panels, layout = add_panel(panels, layout, "lineage", "panel-2")
    assert panels[-1]["id"] == "panel-2"
    assert panels[-1]["type"] == "lineage"
    # Second panel stacks below the first (y = 0 + PANEL_DEFAULT_H).
    assert layout[-1]["y"] == PANEL_DEFAULT_H


@pytest.mark.unit
def test_add_panel_seeds_per_panel_config_from_defaults():
    # F65: a new panel opens with the GLOBAL X/Y/Color as its per-panel defaults.
    defaults = global_panel_defaults("timepoint", ["volume"], "predicted_class")
    panels, _layout = add_panel([], [], "box", "panel-1", defaults)
    assert panels[0]["x"] == "timepoint"
    assert panels[0]["y"] == ["volume"]
    assert panels[0]["color_by"] == "predicted_class"
    assert panels[0]["x_bin"] == {"mode": "none"}


@pytest.mark.unit
def test_add_panel_without_defaults_leaves_axes_unset_to_track_rail():
    # F64: a palette-added panel seeds NO x/y (defaults=None) so it TRACKS the live
    # rail X/Y (via _render_extra_panels' `pcfg.get("x") or x` fallback) instead of
    # freezing the rail values at add time (which left it blank/stale). The unset
    # axes are None, and the figure callback then falls back to the global controls.
    panels, _layout = add_panel([], [], "trellis", "panel-1", None)
    assert panels[0]["x"] is None
    assert panels[0]["y"] is None
    assert panels[0]["color_by"] is None
    assert panels[0]["type"] == "trellis"


@pytest.mark.unit
def test_add_panel_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unknown panel type"):
        add_panel([], [], "not_a_chart", "panel-1")


# ----------------------------------------------------- F65/F66/F68 per-panel model


@pytest.mark.unit
def test_global_panel_defaults_bundles_xyc():
    assert global_panel_defaults("timepoint", ["volume"], "predicted_class") == {
        "x": "timepoint",
        "y": ["volume"],
        "color_by": "predicted_class",
    }


@pytest.mark.unit
def test_normalize_panel_old_entry_takes_defaults_and_is_unbinned():
    # Back-compat: an old {id,type} entry loads x/y/color from the global defaults
    # and opens unbinned.
    defaults = global_panel_defaults("timepoint", ["volume"], "predicted_class")
    out = normalize_panel({"id": "p1", "type": "scatter"}, defaults)
    assert out == {
        "id": "p1",
        "type": "scatter",
        "x": "timepoint",
        "y": ["volume"],
        "color_by": "predicted_class",
        "x_bin": NO_BIN,
        "y_bin": NO_BIN,
        # F69: an old entry has no classifier -> the default sentinel.
        "classifier": PANEL_CLASSIFIER_DEFAULT,
    }


@pytest.mark.unit
def test_normalize_panel_keeps_existing_per_panel_fields():
    # An already-configured panel keeps its own x/y/color over the defaults.
    defaults = global_panel_defaults("timepoint", ["volume"], None)
    out = normalize_panel(
        {"id": "p1", "type": "box", "x": "area", "y": ["volume"], "color_by": "predicted_class"},
        defaults,
    )
    assert out["x"] == "area"
    assert out["color_by"] == "predicted_class"


@pytest.mark.unit
def test_normalize_panel_sanitizes_bad_bin_to_none():
    out = normalize_panel({"id": "p1", "type": "box", "x_bin": {"mode": "bogus", "value": 3}})
    assert out["x_bin"] == NO_BIN
    out2 = normalize_panel({"id": "p1", "type": "box", "y_bin": {"mode": "percentile", "value": 4}})
    assert out2["y_bin"] == {"mode": "percentile", "value": 4}


@pytest.mark.unit
def test_normalize_panels_skips_idless_entries():
    out = normalize_panels([{"id": "p1", "type": "box"}, {"type": "line"}, "garbage"], {})
    assert [p["id"] for p in out] == ["p1"]


@pytest.mark.unit
def test_seed_panel_config_stamps_defaults():
    defaults = global_panel_defaults("volume", ["area"], None)
    out = seed_panel_config({"id": "p9", "type": "violin"}, defaults)
    assert out["x"] == "volume"
    assert out["y"] == ["area"]
    assert out["color_by"] is None
    assert out["x_bin"] == NO_BIN


@pytest.mark.unit
def test_merge_panel_config_partial_edit_leaves_other_fields():
    panels = normalize_panels(
        [{"id": "p1", "type": "scatter"}],
        global_panel_defaults("timepoint", ["volume"], "predicted_class"),
    )
    merged = merge_panel_config(panels, "p1", {"x_bin": {"mode": "percentile", "value": 5}})
    assert merged[0]["x_bin"] == {"mode": "percentile", "value": 5}
    # The untouched fields survive.
    assert merged[0]["x"] == "timepoint"
    assert merged[0]["color_by"] == "predicted_class"


@pytest.mark.unit
def test_merge_panel_config_changes_type_and_axes():
    panels = [{"id": "p1", "type": "scatter", "x": "timepoint", "y": ["volume"], "color_by": None}]
    merged = merge_panel_config(panels, "p1", {"type": "box", "x": "area", "color_by": "predicted_class"})
    assert merged[0]["type"] == "box"
    assert merged[0]["x"] == "area"
    assert merged[0]["color_by"] == "predicted_class"
    assert merged[0]["y"] == ["volume"]  # unchanged


@pytest.mark.unit
def test_merge_panel_config_bad_bin_collapses_to_none():
    panels = [{"id": "p1", "type": "box", "x_bin": {"mode": "percentile", "value": 3}}]
    merged = merge_panel_config(panels, "p1", {"x_bin": {"mode": "none"}})
    assert merged[0]["x_bin"] == NO_BIN


@pytest.mark.unit
def test_merge_panel_config_unknown_id_is_noop():
    panels = [{"id": "p1", "type": "box", "x": "volume"}]
    merged = merge_panel_config(panels, "missing", {"x": "area"})
    assert merged == panels
    # Returns copies, not the same objects (so callers can't mutate the input).
    assert merged is not panels


@pytest.mark.unit
def test_merge_panel_config_only_targets_named_panel():
    panels = [
        {"id": "p1", "type": "box", "x": "volume"},
        {"id": "p2", "type": "scatter", "x": "timepoint"},
    ]
    merged = merge_panel_config(panels, "p2", {"x": "area"})
    assert merged[0]["x"] == "volume"  # p1 untouched
    assert merged[1]["x"] == "area"  # p2 edited


@pytest.mark.unit
def test_panel_config_map_keys_by_id_and_normalizes():
    panels = [{"id": "p1", "type": "box", "x": "volume"}, {"type": "line"}]
    cfg_map = panel_config_map(panels)
    assert set(cfg_map) == {"p1"}
    assert cfg_map["p1"]["x"] == "volume"
    assert cfg_map["p1"]["x_bin"] == NO_BIN


@pytest.mark.unit
def test_bin_modes_constant_lists_the_three_modes():
    assert set(BIN_MODES) == {"none", "percentile", "absolute"}
    assert NO_BIN == {"mode": "none"}


@pytest.mark.unit
def test_build_chart_spec_threads_axis_binning():
    spec = build_chart_spec(
        "box",
        "volume",
        ["area"],
        None,
        None,
        x_bin={"mode": "percentile", "value": 4},
        y_bin={"mode": "absolute", "value": 2.5},
    )
    assert spec.x_bin == {"mode": "percentile", "value": 4}
    assert spec.y_bin == {"mode": "absolute", "value": 2.5}


@pytest.mark.unit
def test_build_chart_spec_binning_defaults_to_none():
    spec = build_chart_spec("line", "timepoint", ["volume"], None, None)
    assert spec.x_bin == {"mode": "none"}
    assert spec.y_bin == {"mode": "none"}


@pytest.mark.unit
def test_remove_panel_drops_matching_id():
    panels = [{"id": "p1", "type": "scatter"}, {"id": "p2", "type": "box"}]
    layout = [{"i": "p1", "x": 0, "y": 0, "w": 6, "h": 8}, {"i": "p2", "x": 0, "y": 8, "w": 6, "h": 8}]
    panels, layout = remove_panel(panels, layout, "p1")
    assert panels == [{"id": "p2", "type": "box"}]
    assert layout == [{"i": "p2", "x": 0, "y": 8, "w": 6, "h": 8}]


@pytest.mark.unit
def test_remove_panel_unknown_id_is_noop():
    panels = [{"id": "p1", "type": "scatter"}]
    layout = [{"i": "p1", "x": 0, "y": 0, "w": 6, "h": 8}]
    out_panels, out_layout = remove_panel(panels, layout, "missing")
    assert out_panels == panels
    assert out_layout == layout


@pytest.mark.unit
def test_panel_type_map_builds_lookup_and_skips_idless():
    panels = [{"id": "p1", "type": "scatter"}, {"type": "box"}, {"id": "p3"}]
    assert panel_type_map(panels) == {"p1": "scatter", "p3": "line"}


@pytest.mark.unit
def test_grid_items_match_panels_detects_a_dropped_rebuild():
    panels = [{"id": "panel-chart"}, {"id": "panel-lineage"}, {"id": "panel-default-1", "type": "table"}]
    # The launch race: the grid still has only the two primaries mounted.
    assert not grid_items_match_panels(["panel-chart", "panel-lineage"], panels)
    assert grid_items_match_panels(["panel-chart", "panel-lineage", "panel-default-1"], panels)
    assert grid_items_match_panels([], [])


@pytest.mark.unit
def test_sync_layout_prefers_live_geometry_and_drops_dead_panels():
    panels = [{"id": "p1", "type": "scatter"}, {"id": "p2", "type": "box"}]
    # currentLayout names p1 (moved) and a stale p9 (no longer a panel).
    current = [
        {"i": "p1", "x": 3, "y": 4, "w": 5, "h": 6},
        {"i": "p9", "x": 0, "y": 0, "w": 6, "h": 8},
    ]
    out = sync_layout(panels, current)
    assert out[0] == {"i": "p1", "x": 3, "y": 4, "w": 5, "h": 6}
    # p2 has no live geometry -> stacked default below p1 (y = 4 + 6 = 10).
    assert out[1]["i"] == "p2"
    assert out[1]["y"] == 10
    # The stale p9 is not emitted (only live panels survive).
    assert {e["i"] for e in out} == {"p1", "p2"}


@pytest.mark.unit
def test_serialize_view_config_captures_panels_and_filters():
    panels = [{"id": "p1", "type": "scatter"}, {"id": "p2", "type": "lineage"}]
    current = [{"i": "p1", "x": 1, "y": 2, "w": 4, "h": 5}]
    controls = {"scene": "S0", "y": ["volume"], "bogus": "drop-me"}
    cfg = serialize_view_config(panels, current, controls)
    assert cfg["filters"] == {"scene": "S0", "y": ["volume"]}
    assert "bogus" not in cfg["filters"]
    layout = {item["i"]: item for item in cfg["layout"]}
    # Grid GEOMETRY x/y stay distinct from the per-panel AXIS config (cfg_*).
    assert layout["p1"]["i"] == "p1"
    assert layout["p1"]["type"] == "scatter"
    assert (layout["p1"]["x"], layout["p1"]["y"], layout["p1"]["w"], layout["p1"]["h"]) == (1, 2, 4, 5)
    # p2 has no live geometry -> stacked default, type preserved.
    assert layout["p2"]["type"] == "lineage"
    assert layout["p2"]["w"] == PANEL_DEFAULT_W


@pytest.mark.unit
def test_view_config_round_trips_panels_layout_and_filters():
    # F65: the panel model now carries per-panel axis config too, so a round-trip
    # restores id/type AND the (defaulted, here None) x/y/color/binning fields.
    panels = [{"id": "p1", "type": "bar"}, {"id": "p2", "type": "violin"}]
    current = [
        {"i": "p1", "x": 0, "y": 0, "w": 6, "h": 8},
        {"i": "p2", "x": 6, "y": 0, "w": 6, "h": 8},
    ]
    controls = {"scene": "S0", "chart_type": "line", "max_tracks": 25}
    cfg = serialize_view_config(panels, current, controls)
    restored = panels_from_view_config(cfg)
    assert [(p["id"], p["type"]) for p in restored] == [("p1", "bar"), ("p2", "violin")]
    assert all(p["x_bin"] == NO_BIN and p["y_bin"] == NO_BIN for p in restored)
    assert layout_from_view_config(cfg) == current
    assert filters_from_view_config(cfg) == controls


@pytest.mark.unit
def test_view_config_round_trips_per_panel_axes_and_binning():
    # F65/F66/F68: the per-panel x/y/color/binning survive a serialize -> restore.
    panels = [
        {
            "id": "p1",
            "type": "box",
            "x": "volume",
            "y": ["area"],
            "color_by": "predicted_class",
            "x_bin": {"mode": "percentile", "value": 4},
            "y_bin": {"mode": "none"},
        }
    ]
    current = [{"i": "p1", "x": 1, "y": 2, "w": 6, "h": 8}]
    cfg = serialize_view_config(panels, current, {"scene": "S0"})
    restored = panels_from_view_config(cfg)[0]
    assert restored["x"] == "volume"
    assert restored["y"] == ["area"]
    assert restored["color_by"] == "predicted_class"
    assert restored["x_bin"] == {"mode": "percentile", "value": 4}
    assert restored["y_bin"] == NO_BIN


@pytest.mark.unit
def test_panels_from_view_config_sanitizes_type_and_skips_idless():
    cfg = {
        "layout": [
            {"i": "p1", "type": "scatter"},
            {"type": "box"},  # no id -> skipped
            {"i": "p3", "type": "evil_injection"},  # unknown -> falls back to line
        ]
    }
    restored = panels_from_view_config(cfg)
    assert [(p["id"], p["type"]) for p in restored] == [("p1", "scatter"), ("p3", "line")]


@pytest.mark.unit
def test_panels_from_view_config_preserves_primary_chart_type():
    # The editable PRIMARY chart panel's model type ("chart") is NOT a palette
    # plot type but IS a valid model type, so it must survive a config round-trip
    # (it backs the singleton dv-chart graph the core callbacks output to).
    cfg = {"layout": [{"i": "panel-chart", "type": "chart"}, {"i": "panel-lineage", "type": "lineage"}]}
    restored = panels_from_view_config(cfg)
    assert [(p["id"], p["type"]) for p in restored] == [("panel-chart", "chart"), ("panel-lineage", "lineage")]


@pytest.mark.unit
def test_panels_from_view_config_flat_preset_yields_empty():
    # An older (F12) flat control preset has no "layout" block.
    assert panels_from_view_config({"scene": "S0", "chart_type": "line"}) == []


@pytest.mark.unit
def test_filters_from_view_config_falls_back_to_flat_preset():
    # No "filters" block -> treat the whole config as flat control values (F12).
    flat = {"scene": "S0", "chart_type": "trellis", "__danger__": "x"}
    assert filters_from_view_config(flat) == {"scene": "S0", "chart_type": "trellis"}
    assert filters_from_view_config(None) == {}


@pytest.mark.unit
def test_layout_from_view_config_coerces_geometry_defaults():
    cfg = {"layout": [{"i": "p1"}, {"id": "p2", "x": 2, "y": 3}]}
    out = layout_from_view_config(cfg)
    assert out[0] == {"i": "p1", "x": 0, "y": 0, "w": PANEL_DEFAULT_W, "h": PANEL_DEFAULT_H}
    assert out[1] == {"i": "p2", "x": 2, "y": 3, "w": PANEL_DEFAULT_W, "h": PANEL_DEFAULT_H}


# --------------------------------------------- F69: per-panel CLASSIFIER persistence
@pytest.mark.unit
def test_normalize_panel_defaults_classifier_to_sentinel():
    # An entry without a classifier gets the "(default)" sentinel (panel uses its
    # own Color-by).
    out = normalize_panel({"id": "p1", "type": "box"})
    assert out["classifier"] == PANEL_CLASSIFIER_DEFAULT


@pytest.mark.unit
def test_normalize_panel_keeps_explicit_classifier():
    out = normalize_panel({"id": "p1", "type": "box", "classifier": "run_a"})
    assert out["classifier"] == "run_a"


@pytest.mark.unit
def test_merge_panel_config_can_set_classifier():
    # F67/F69: the right-click/config edit path accepts a classifier change.
    panels = [{"id": "p1", "type": "box", "classifier": PANEL_CLASSIFIER_DEFAULT}]
    out = merge_panel_config(panels, "p1", {"classifier": "run_b"})
    assert out[0]["classifier"] == "run_b"


@pytest.mark.unit
def test_merge_panel_classifiers_folds_widget_values_into_model():
    # F69: the per-panel classifier lives in a separate widget keyed by panel id;
    # before serialization it is folded into the panel model.
    panels = [{"id": "p1", "type": "box"}, {"id": "p2", "type": "scatter"}]
    out = merge_panel_classifiers(panels, {"p1": "run_a", "p2": PANEL_CLASSIFIER_DEFAULT})
    assert out[0]["classifier"] == "run_a"
    assert out[1]["classifier"] == PANEL_CLASSIFIER_DEFAULT
    # Original list is not mutated (entries copied).
    assert "classifier" not in panels[0]


@pytest.mark.unit
def test_merge_panel_classifiers_leaves_unmapped_panel_unchanged():
    panels = [{"id": "p1", "type": "box", "classifier": "kept"}]
    out = merge_panel_classifiers(panels, {"p2": "other"})
    assert out[0]["classifier"] == "kept"


@pytest.mark.unit
def test_merge_panel_classifiers_tolerates_none():
    assert merge_panel_classifiers(None, None) == []


@pytest.mark.unit
def test_panel_classifiers_from_config_extracts_map():
    # The mirror of merge_panel_classifiers: pull each restored panel's classifier
    # back into a {panel_id: choice} map.
    panels = [
        {"id": "p1", "type": "box", "classifier": "run_a"},
        {"id": "p2", "type": "scatter"},
    ]
    cfg = serialize_view_config(panels, [], {"scene": "S0"})
    cmap = panel_classifiers_from_config(cfg)
    assert cmap["p1"] == "run_a"
    assert cmap["p2"] == PANEL_CLASSIFIER_DEFAULT


@pytest.mark.unit
def test_view_config_round_trips_per_panel_classifier():
    # F69: a panel's "Color by classifier" choice survives serialize -> restore.
    panels = [{"id": "p1", "type": "box", "classifier": "run_x"}]
    cfg = serialize_view_config(panels, [{"i": "p1", "x": 0, "y": 0, "w": 6, "h": 8}], {"scene": "S0"})
    restored = panels_from_view_config(cfg)[0]
    assert restored["classifier"] == "run_x"


@pytest.mark.unit
def test_serialize_view_config_writes_cfg_classifier_key():
    # The classifier is stored under cfg_classifier so it can't collide with grid
    # geometry; an old config without it restores to the default sentinel.
    panels = [{"id": "p1", "type": "box", "classifier": "run_y"}]
    cfg = serialize_view_config(panels, [], {})
    assert cfg["layout"][0]["cfg_classifier"] == "run_y"
    legacy = {"layout": [{"i": "p1", "type": "box"}]}
    assert panels_from_view_config(legacy)[0]["classifier"] == PANEL_CLASSIFIER_DEFAULT


@pytest.mark.unit
def test_merge_panels_with_primaries_restores_primary_classifier():
    # F69: the restored primary chart entry carries its saved classifier through the
    # primaries+extras merge, while a default merge leaves it at the sentinel.
    primaries = [{"id": PRIMARY_CHART_PANEL_ID, "type": "chart", "classifier": "run_z"}]
    merged = merge_panels_with_primaries([], primaries)
    chart = next(p for p in merged if p["id"] == PRIMARY_CHART_PANEL_ID)
    assert chart["classifier"] == "run_z"
    # No primaries passed -> default (no classifier key, or sentinel from normalize).
    plain = merge_panels_with_primaries([])
    plain_chart = next(p for p in plain if p["id"] == PRIMARY_CHART_PANEL_ID)
    assert plain_chart.get("classifier", PANEL_CLASSIFIER_DEFAULT) == PANEL_CLASSIFIER_DEFAULT


@pytest.mark.unit
def test_view_config_round_trips_full_per_panel_config():
    # F69 end-to-end: type + axes + color + binning + classifier + layout all survive
    # a serialize -> restore so a loaded view rebuilds every panel exactly.
    panels = [
        {
            "id": "p1",
            "type": "box",
            "x": "volume",
            "y": ["area"],
            "color_by": "predicted_class",
            "x_bin": {"mode": "percentile", "value": 4},
            "y_bin": {"mode": "absolute", "value": 2.5},
            "classifier": "run_a",
        }
    ]
    current = [{"i": "p1", "x": 3, "y": 4, "w": 5, "h": 6}]
    cfg = serialize_view_config(panels, current, {"scene": "S0"})
    restored = panels_from_view_config(cfg)[0]
    assert restored["type"] == "box"
    assert restored["x"] == "volume"
    assert restored["y"] == ["area"]
    assert restored["color_by"] == "predicted_class"
    assert restored["x_bin"] == {"mode": "percentile", "value": 4}
    assert restored["y_bin"] == {"mode": "absolute", "value": 2.5}
    assert restored["classifier"] == "run_a"
    # Layout geometry round-trips too.
    geom = layout_from_view_config(cfg)[0]
    assert (geom["x"], geom["y"], geom["w"], geom["h"]) == (3, 4, 5, 6)


# --------------------------------------------- F70: rail drag-resize width clamp
@pytest.mark.unit
def test_navbar_drag_bounds_are_sane_and_contain_presets():
    assert NAVBAR_MIN_PX < NAVBAR_MAX_PX
    # Every preset width fits inside the drag range so presets stay reachable.
    assert all(NAVBAR_MIN_PX <= w <= NAVBAR_MAX_PX for w in NAVBAR_WIDTHS.values())


@pytest.mark.unit
def test_clamp_navbar_width_clamps_to_range():
    assert clamp_navbar_width(NAVBAR_MIN_PX - 100) == NAVBAR_MIN_PX
    assert clamp_navbar_width(NAVBAR_MAX_PX + 100) == NAVBAR_MAX_PX
    assert clamp_navbar_width(400) == 400


@pytest.mark.unit
def test_clamp_navbar_width_rounds_and_coerces_strings():
    assert clamp_navbar_width("420.6") == 421
    assert clamp_navbar_width(333.2) == 333


@pytest.mark.unit
def test_clamp_navbar_width_defaults_on_bad_input():
    assert clamp_navbar_width(None) == NAVBAR_WIDTHS["wide"]
    assert clamp_navbar_width("abc") == NAVBAR_WIDTHS["wide"]


# --------------------------------------------- F71: MP4 filename (scene + id + source)
@pytest.mark.unit
def test_track_movie_filename_embeds_scene_track_and_feature():
    assert track_movie_filename("S0", 7, "volume") == "S0_track7_volume.mp4"


@pytest.mark.unit
def test_track_movie_filename_includes_source_token_when_present():
    assert track_movie_filename("S0", 7, "volume", source="exp42") == "exp42_S0_track7_volume.mp4"


@pytest.mark.unit
def test_track_movie_filename_distinguishes_scenes_for_same_track():
    # The whole point of F71: two scenes' exports of the same track/feature differ.
    a = track_movie_filename("S0", 5, "area")
    b = track_movie_filename("S1", 5, "area")
    assert a != b
    assert a == "S0_track5_area.mp4" and b == "S1_track5_area.mp4"


@pytest.mark.unit
def test_track_movie_filename_sanitizes_traversal_and_separators():
    # A scene / feature with path separators or traversal can't escape the dir.
    name = track_movie_filename("../evil/scene", 3, "a/b..c")
    assert "/" not in name and "\\" not in name
    assert name.endswith(".mp4")
    assert name.startswith("evil_scene_track3_") or name.startswith("_evil")


@pytest.mark.unit
def test_track_movie_filename_falls_back_for_blank_tokens():
    name = track_movie_filename(None, 1, None)
    assert name == "scene_track1_feature.mp4"


# --------------------------------------------- F72: MP4 fps control
@pytest.mark.unit
def test_mp4_fps_constants_default_is_slow_and_in_range():
    assert MP4_FPS_MIN <= MP4_FPS_DEFAULT <= MP4_FPS_MAX
    assert MP4_FPS_DEFAULT < 30  # slower than the old fast default


@pytest.mark.unit
def test_parse_mp4_fps_clamps_and_defaults():
    assert parse_mp4_fps(None) == MP4_FPS_DEFAULT
    assert parse_mp4_fps("") == MP4_FPS_DEFAULT
    assert parse_mp4_fps("notnum") == MP4_FPS_DEFAULT
    assert parse_mp4_fps(0) == MP4_FPS_MIN
    assert parse_mp4_fps(999) == MP4_FPS_MAX
    assert parse_mp4_fps("12") == 12
    assert parse_mp4_fps(9.7) == 10


@pytest.mark.unit
def test_run_mp4_export_job_passes_fps_to_export(tmp_path, monkeypatch):
    # F72: the chosen fps is threaded through the job to the movie export.
    import bfs2.ui.dashboard.export_callbacks as export_mod

    captured = {}

    def _fake_export(store, cfg, scene, track_id, feature, color_by, on_progress=None, fps=7):
        captured["fps"] = fps
        return tmp_path / "m.mp4"

    monkeypatch.setattr(export_mod, "_export_track_movie", _fake_export)
    status_path = mp4_status_path(str(tmp_path), "s")
    run_mp4_export_job(
        status_path, _make_store(tmp_path), DashboardConfig(project_root=str(tmp_path)), "S0", 1, "v", None, fps=15
    )
    assert captured["fps"] == 15


# ------------------------------------------------------------- export constants (F11)
@pytest.mark.unit
def test_export_formats_includes_html_png_svg():
    assert set(EXPORT_FORMATS) == {"html", "png", "svg"}


@pytest.mark.unit
def test_preset_control_keys_unique_and_nonempty():
    assert len(PRESET_CONTROL_KEYS) == len(set(PRESET_CONTROL_KEYS))
    assert all(isinstance(k, str) and k for k in PRESET_CONTROL_KEYS)


# ------------------------------------------- 3D selection + nearest neighbours (F6)
@pytest.mark.unit
def test_merge_track_selection_unions_and_sorts():
    assert merge_track_selection(["100"], [200, 100]) == ["100", "200"]


@pytest.mark.unit
def test_merge_track_selection_skips_non_numeric_and_dedupes():
    assert merge_track_selection(["1", "x", "2"], [2, None, "3"]) == ["1", "2", "3"]


@pytest.mark.unit
def test_merge_track_selection_empty_inputs():
    assert merge_track_selection(None, None) == []
    assert merge_track_selection([], []) == []


@pytest.mark.unit
def test_apply_incoming_selection_new_seq_returns_ids():
    cmd = {"seq": 3, "action": "select_tracks", "track_ids": [200, 100]}
    ids, seq = apply_incoming_selection(cmd, last_seq=1)
    assert ids == ["200", "100"]  # preserves command order (ints stringified)
    assert seq == 3


@pytest.mark.unit
def test_apply_incoming_selection_stale_seq_is_noop():
    cmd = {"seq": 1, "action": "select_tracks", "track_ids": [1]}
    ids, seq = apply_incoming_selection(cmd, last_seq=1)
    assert ids is None
    assert seq == 1


@pytest.mark.unit
def test_apply_incoming_selection_missing_command():
    assert apply_incoming_selection(None, last_seq=5) == (None, 5)


@pytest.mark.unit
def test_apply_incoming_selection_non_selection_advances_seq():
    cmd = {"seq": 9, "action": "something_else"}
    ids, seq = apply_incoming_selection(cmd, last_seq=2)
    assert ids is None
    assert seq == 9  # advanced past it so it isn't re-evaluated forever


@pytest.mark.unit
def test_apply_incoming_selection_skips_bad_track_ids():
    cmd = {"seq": 2, "action": "select_tracks", "track_ids": [1, "x", 3, None]}
    ids, _ = apply_incoming_selection(cmd, last_seq=0)
    assert ids == ["1", "3"]


@pytest.mark.unit
def test_nearest_neighbor_tracks_via_store(tmp_path):
    # Build a store with 3D centroid columns so NN expansion has data.
    feat = tmp_path / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 3,
            "timepoint": [0, 0, 0],
            "object_id": [1, 2, 3],
            "gpu_centroid_x_um": [0.0, 1.0, 50.0],
            "gpu_centroid_y_um": [0.0, 0.0, 0.0],
            "gpu_centroid_z_um": [0.0, 0.0, 0.0],
            "volume": [10.0, 11.0, 12.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = tmp_path / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 3,
            "timepoint": [0, 0, 0],
            "object_id": [1, 2, 3],
            "track_id": [100, 200, 300],
            "parent_id": [-1, -1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    store = TrackDataStore(discover_sources(tmp_path))
    # Track 100 at (0,0,0); its nearest neighbour is 200 at (1,0,0), then 300.
    assert store.nearest_neighbor_tracks(100, k=1) == [200]


# ------------------------------------------------------- lineage click -> group (F7)
@pytest.mark.unit
def test_lineage_click_to_group_returns_parent_and_daughters():
    # Graph: child 20 has parent 10; children 30,31 have parent 20.
    graph = {20: [10], 30: [20], 31: [20]}
    click = {"points": [{"customdata": [20]}]}
    group = lineage_click_to_group(click, graph)
    assert group == ["10", "20", "30", "31"]


@pytest.mark.unit
def test_lineage_click_to_group_no_track_id():
    assert lineage_click_to_group({"points": [{}]}, {20: [10]}) == []
    assert lineage_click_to_group(None, {20: [10]}) == []


@pytest.mark.unit
def test_lineage_click_to_group_empty_graph():
    assert lineage_click_to_group({"points": [{"customdata": [20]}]}, {}) == []


# ---------------------------------------------- lineage lasso/box -> group (F20)
@pytest.mark.unit
def test_lineage_selection_to_group_unions_each_nodes_family():
    # Graph: 20<-10; 30,31<-20. Lasso the two daughters -> their shared parent 20
    # plus themselves (10 is NOT in either daughter's parent/daughter group).
    graph = {20: [10], 30: [20], 31: [20]}
    selected = {"points": [{"customdata": [30]}, {"customdata": [31]}]}
    assert lineage_selection_to_group(selected, graph) == ["20", "30", "31"]


@pytest.mark.unit
def test_lineage_selection_to_group_empty_or_no_graph():
    assert lineage_selection_to_group(None, {20: [10]}) == []
    assert lineage_selection_to_group({"points": []}, {20: [10]}) == []
    assert lineage_selection_to_group({"points": [{"customdata": [20]}]}, {}) == []


# ------------------------------------- lineage selection is non-gating/safe (F21)
@pytest.mark.unit
def test_resolve_lineage_selection_keeps_only_existing_tracks():
    # Group names 10/20/999; only 10/20 exist in the scene -> 999 is dropped.
    assert resolve_lineage_selection(["10", "20", "999"], [10, 20, 30]) == ["10", "20"]


@pytest.mark.unit
def test_resolve_lineage_selection_empty_intersection_returns_none():
    # No id in the group exists in the scene -> None so the caller leaves the
    # current selection unchanged rather than blanking every plot (F21).
    assert resolve_lineage_selection(["999"], [10, 20]) is None
    assert resolve_lineage_selection([], [10, 20]) is None
    assert resolve_lineage_selection(["10"], []) is None
    assert resolve_lineage_selection(None, [10, 20]) is None


@pytest.mark.unit
def test_resolve_lineage_selection_ignores_non_numeric_ids():
    assert resolve_lineage_selection(["abc", "20"], [20]) == ["20"]


# ----------------------------------------- F41: lineage focus-tracks selection
@pytest.mark.unit
def test_lineage_focus_tracks_none_without_filter():
    # No explicit track filter -> None so build_lineage_tree_figure fits the FULL
    # zoomable tree (the bug was seeding it to the capped plotted set ≈ whole tree).
    assert lineage_focus_tracks([]) is None
    assert lineage_focus_tracks(None) is None


@pytest.mark.unit
def test_lineage_focus_tracks_frames_explicit_filter():
    # An explicit filter (e.g. a clicked node's parent/daughter group) frames
    # exactly that group's subtrees.
    assert lineage_focus_tracks([10, 20]) == [10, 20]
    # Returns a copy (the input list is not aliased).
    src = [5]
    out = lineage_focus_tracks(src)
    assert out == [5] and out is not src


@pytest.mark.unit
def test_extra_panel_lineage_focus_seeds_like_primary():
    # V5-REVIEW-MED1: the EXTRA (palette-added) lineage panel must seed its focus
    # through the SAME rule the primary _update_lineage uses — lineage_focus_tracks(
    # track_ids or None) — NOT the old `track_ids or store.track_ids(scene)[:cap]`
    # that re-introduced F41 (framing the whole tree when nothing is filtered).
    # No filter (the empty track list _render_extra_panels passes) -> None (full tree):
    assert lineage_focus_tracks([] or None) is None
    # An explicit filter frames exactly that group's subtrees:
    assert lineage_focus_tracks([7, 8] or None) == [7, 8]


# ----------------------------------------- lineage view mode: full tree vs parent -> daughters
# An organoid grown from ONE founder: 1 -> 2,3 -> 4..7 -> 8..15 (child -> [parent]),
# plus an unrelated second founder tree 100 -> 101,102.
_ORGANOID = {c: [c // 2] for c in range(2, 16)}
_ORGANOID_TREE = list(range(1, 16))
_TWO_TREES = {**_ORGANOID, 101: [100], 102: [100]}


@pytest.mark.unit
def test_lineage_view_group_default_reproduces_parent_daughter_group():
    # The default mode (and an unknown/None mode) is exactly the old click group.
    from bfs2.analytics.lineage import parent_daughter_group

    for tid in [1, 5, 13, 999]:
        expected = parent_daughter_group(_ORGANOID, tid)
        assert lineage_view_group(LINEAGE_VIEW_PARENT_DAUGHTERS, [tid], _ORGANOID) == expected
        assert lineage_view_group(None, [tid], _ORGANOID) == expected
        click = {"points": [{"customdata": [tid]}]}
        assert lineage_click_to_group(click, _ORGANOID) == [str(t) for t in expected]


@pytest.mark.unit
@pytest.mark.parametrize("tid", [13, 5, 1])
def test_lineage_view_group_full_tree_selects_the_founders_whole_tree(tid):
    # A leaf, an internal node and the founder all select the whole 15-cell tree.
    assert lineage_view_group(LINEAGE_VIEW_FULL_TREE, [tid], _ORGANOID) == _ORGANOID_TREE
    click = {"points": [{"customdata": [tid]}]}
    assert lineage_click_to_group(click, _ORGANOID, LINEAGE_VIEW_FULL_TREE) == [str(t) for t in _ORGANOID_TREE]


@pytest.mark.unit
def test_lineage_view_group_full_tree_never_pulls_another_root():
    assert lineage_view_group(LINEAGE_VIEW_FULL_TREE, [102], _TWO_TREES) == [100, 101, 102]
    assert lineage_view_group(LINEAGE_VIEW_FULL_TREE, [13], _TWO_TREES) == _ORGANOID_TREE
    selected = {"points": [{"customdata": [102]}, {"customdata": [101]}]}
    assert lineage_selection_to_group(selected, _TWO_TREES, LINEAGE_VIEW_FULL_TREE) == ["100", "101", "102"]
    assert lineage_view_group(LINEAGE_VIEW_FULL_TREE, [], _TWO_TREES) == []
    assert lineage_view_group(LINEAGE_VIEW_FULL_TREE, [13], {}) == []


@pytest.mark.unit
def test_lineage_reselect_mode_switch_keeps_the_clicked_track():
    # Clicked leaf 13 in parent -> daughters mode: dv-tracks holds [6, 13].
    last = {"seeds": [13], "tracks": ["6", "13"]}
    full = lineage_reselect(LINEAGE_VIEW_FULL_TREE, last, ["6", "13"], _TWO_TREES)
    assert full == _ORGANOID_TREE
    # ...and switching back regroups the SAME clicked track, not the whole tree.
    back = {"seeds": [13], "tracks": [str(t) for t in full]}
    assert lineage_reselect(LINEAGE_VIEW_PARENT_DAUGHTERS, back, [str(t) for t in full], _TWO_TREES) == [6, 13]


@pytest.mark.unit
def test_lineage_reselect_leaves_a_replaced_selection_alone():
    last = {"seeds": [13], "tracks": ["6", "13"]}
    # Another panel / a scene change / Clear replaced the lineage selection.
    assert lineage_reselect(LINEAGE_VIEW_FULL_TREE, last, ["42"], _ORGANOID) is None
    assert lineage_reselect(LINEAGE_VIEW_FULL_TREE, last, [], _ORGANOID) is None
    assert lineage_reselect(LINEAGE_VIEW_FULL_TREE, None, ["6", "13"], _ORGANOID) is None


@pytest.mark.unit
def test_lineage_path_tracks_only_in_full_tree_mode():
    tree = [str(t) for t in _ORGANOID_TREE]
    last = {"seeds": [13], "tracks": tree}
    assert lineage_path_tracks(LINEAGE_VIEW_FULL_TREE, last, tree, _ORGANOID) == [1, 3, 6, 13]
    assert lineage_path_tracks(LINEAGE_VIEW_PARENT_DAUGHTERS, last, tree, _ORGANOID) is None
    # A selection made elsewhere carries no clicked-track path.
    assert lineage_path_tracks(LINEAGE_VIEW_FULL_TREE, last, ["13"], _ORGANOID) is None


def _big_forest() -> dict[int, list[int]]:
    """Three-node trees (root 10k -> 10k+1, 10k+2) past the forest threshold, plus _ORGANOID."""
    graph: dict[int, list[int]] = dict(_ORGANOID)
    for k in range(LINEAGE_FULL_TREE_MAX_FOREST // 3 + 1):
        root = 10 * (k + 100)
        graph[root + 1] = [root]
        graph[root + 2] = [root]
    assert len(set(graph).union(*graph.values())) > LINEAGE_FULL_TREE_MAX_FOREST
    return graph


@pytest.mark.unit
def test_lineage_render_graph_large_forest_full_tree_lays_out_only_the_selected_tree():
    import bfs2.analytics.lineage as lineage_mod

    sub = lineage_render_graph(LINEAGE_VIEW_FULL_TREE, _big_forest(), _ORGANOID_TREE)
    assert set(sub).union(*sub.values()) == set(_ORGANOID_TREE)
    # The figure's layout only ever receives the selected tree's tracks.
    with mock.patch.object(lineage_mod, "lineage_layout", wraps=lineage_mod.lineage_layout) as layout:
        fig = lineage_mod.build_lineage_tree_figure(sub, focus_tracks=_ORGANOID_TREE)
    assert layout.call_args_list
    for call in layout.call_args_list:
        assert set(call.args[0]).union(*call.args[0].values()) == set(_ORGANOID_TREE)
    node = next(t for t in fig.data if getattr(t, "customdata", None) is not None)
    assert sorted(int(row[0]) for row in node.customdata) == _ORGANOID_TREE


@pytest.mark.unit
def test_lineage_render_graph_keeps_the_whole_forest_otherwise():
    big = _big_forest()
    # Parent -> daughters mode, or no selection: the whole forest (today's behaviour).
    assert lineage_render_graph(LINEAGE_VIEW_PARENT_DAUGHTERS, big, [13]) is big
    assert lineage_render_graph(LINEAGE_VIEW_FULL_TREE, big, None) is big
    # A small forest in full-tree mode is still drawn whole (the tree is framed).
    assert lineage_render_graph(LINEAGE_VIEW_FULL_TREE, _TWO_TREES, _ORGANOID_TREE) is _TWO_TREES


# --------------------------------------------------- box-select -> fit selection (F10)
@pytest.mark.unit
def test_selection_xy_extracts_paired_arrays():
    selected = {"points": [{"x": 0, "y": 1.0}, {"x": 1, "y": 2.0}, {"x": 2, "y": 3.0}]}
    xs, ys = selection_xy(selected, "timepoint", "volume")
    assert xs == [0.0, 1.0, 2.0]
    assert ys == [1.0, 2.0, 3.0]


@pytest.mark.unit
def test_selection_xy_skips_points_missing_coords():
    selected = {"points": [{"x": 0, "y": 1.0}, {"x": None, "y": 2.0}, {"y": 3.0}]}
    xs, ys = selection_xy(selected, "timepoint", "volume")
    assert xs == [0.0]
    assert ys == [1.0]


@pytest.mark.unit
def test_selection_xy_empty_selection():
    assert selection_xy(None, "x", "y") == ([], [])
    assert selection_xy({"points": []}, "x", "y") == ([], [])


# ----------------------------------------- merged-object outlier filter (F14)
@pytest.mark.unit
def test_build_filter_spec_outlier_rule_above():
    spec = build_filter_spec("S0", None, None, None, None, None, outlier_factor=2.5, outlier_direction="above")
    # Defaults the discriminator to the volume sentinel and arms the rule.
    assert spec.outlier_factor == 2.5
    assert spec.outlier_direction == "above"
    assert spec.outlier_col == "__volume__"


@pytest.mark.unit
def test_build_filter_spec_outlier_explicit_column_overrides_sentinel():
    spec = build_filter_spec("S0", None, None, None, None, None, outlier_factor=3.0, outlier_col="merge_score")
    assert spec.outlier_col == "merge_score"
    assert spec.outlier_factor == 3.0


@pytest.mark.unit
def test_build_filter_spec_outlier_off_when_factor_missing_or_nonpositive():
    off = build_filter_spec("S0", None, None, None, None, None, outlier_factor=None)
    assert off.outlier_factor is None
    assert off.outlier_col is None
    zero = build_filter_spec("S0", None, None, None, None, None, outlier_factor=0.0)
    assert zero.outlier_factor is None
    assert zero.outlier_col is None


@pytest.mark.unit
def test_build_filter_spec_outlier_direction_defaults_above():
    spec = build_filter_spec("S0", None, None, None, None, None, outlier_factor=2.0, outlier_direction=None)
    assert spec.outlier_direction == "above"


# ------------------------------------------------ minimum track length (F15)
@pytest.mark.unit
def test_build_filter_spec_min_track_length_set():
    spec = build_filter_spec("S0", None, None, None, None, None, min_track_length=5)
    assert spec.min_track_length == 5


@pytest.mark.unit
def test_build_filter_spec_min_track_length_one_is_no_filter():
    # A minimum of 1 keeps every track, so it is treated as "no filter".
    spec = build_filter_spec("S0", None, None, None, None, None, min_track_length=1)
    assert spec.min_track_length is None


@pytest.mark.unit
def test_build_filter_spec_min_track_length_none_is_no_filter():
    spec = build_filter_spec("S0", None, None, None, None, None, min_track_length=None)
    assert spec.min_track_length is None


# ------------------------------------------------ QC mode (exclude/show-only) (F16)
@pytest.mark.unit
def test_qc_mode_to_invert_show_only_inverts():
    assert qc_mode_to_invert("show_only") is True


@pytest.mark.unit
def test_qc_mode_to_invert_exclude_and_none_do_not_invert():
    assert qc_mode_to_invert("exclude") is False
    assert qc_mode_to_invert(None) is False
    assert qc_mode_to_invert("anything") is False


@pytest.mark.unit
def test_build_filter_spec_qc_invert_threaded():
    excl = build_filter_spec("S0", None, None, None, None, None, outlier_factor=2.0, qc_invert=False)
    assert excl.qc_invert is False
    show = build_filter_spec("S0", None, None, None, None, None, outlier_factor=2.0, qc_invert=True)
    assert show.qc_invert is True


# ------------------------------------------------ outlier export filenames (F16)
@pytest.mark.unit
def test_outlier_export_filenames_embeds_timestamp():
    names = outlier_export_filenames("20260615_120000")
    assert names == {
        "short_tracks": "qc_short_tracks_20260615_120000.csv",
        "outlier_rows": "qc_outlier_rows_20260615_120000.csv",
    }


@pytest.mark.unit
def test_outlier_export_filenames_distinct_per_timestamp():
    a = outlier_export_filenames("t1")
    b = outlier_export_filenames("t2")
    assert a["short_tracks"] != b["short_tracks"]
    assert a["outlier_rows"] != b["outlier_rows"]
    # Both names carry the .csv extension and the timestamp.
    assert all(v.endswith(".csv") for v in a.values())


# ------------------------------------------------ 3D zone bounds (F17)
@pytest.mark.unit
def test_assemble_zone_bounds_full_box():
    bounds = assemble_zone_bounds([0.0, 10.0], [1.0, 2.0], [-5.0, 5.0])
    assert bounds == (0.0, 10.0, 1.0, 2.0, -5.0, 5.0)


@pytest.mark.unit
def test_assemble_zone_bounds_orders_reversed_thumbs():
    # A RangeSlider could hand back [hi, lo]; the helper orders lo <= hi.
    bounds = assemble_zone_bounds([10.0, 0.0], None, None)
    assert bounds[:2] == (0.0, 10.0)
    assert bounds[2:] == (None, None, None, None)


@pytest.mark.unit
def test_assemble_zone_bounds_missing_axes_unbounded():
    bounds = assemble_zone_bounds(None, [1.0, 2.0], [None, 3.0])
    assert bounds == (None, None, 1.0, 2.0, None, None)


# ------------------------------------------------ 3D playback advance (F17)
@pytest.mark.unit
def test_advance_timepoint_steps_forward():
    assert advance_timepoint(3, 0, 10) == 4


@pytest.mark.unit
def test_advance_timepoint_wraps_at_end():
    assert advance_timepoint(10, 0, 10) == 0


@pytest.mark.unit
def test_advance_timepoint_none_starts_at_lo():
    assert advance_timepoint(None, 2, 8) == 2


@pytest.mark.unit
def test_advance_timepoint_below_range_wraps_to_lo():
    # A current below lo (stale value) wraps back to the start.
    assert advance_timepoint(-5, 0, 10) == 0


@pytest.mark.unit
def test_advance_timepoint_inverted_range_collapses_to_lo():
    assert advance_timepoint(0, 5, 2) == 5


# ------------------------------------------------ QC filters via the store (F14-F16)
@pytest.mark.unit
def test_outlier_filter_excludes_high_volume_via_store(tmp_path):
    # Build a store whose volume column matches the gpu_volume_um3 substring so the
    # outlier sentinel resolves; one object is a 10x-median outlier.
    feat = tmp_path / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 0, 0, 0],
            "object_id": [1, 2, 3, 4],
            "gpu_volume_um3_C1": [10.0, 10.0, 10.0, 200.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = tmp_path / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 4,
            "timepoint": [0, 0, 0, 0],
            "object_id": [1, 2, 3, 4],
            "track_id": [100, 200, 300, 400],
            "parent_id": [-1, -1, -1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    store = TrackDataStore(discover_sources(tmp_path))

    vol_col = store.volume_column()
    cols = ["track_id", vol_col]
    # Both QC rules FLAG rows: "exclude" (qc_invert=False, Hide flagged) drops the
    # flagged outlier (track 400) and keeps the rest; "show_only" (qc_invert=True)
    # isolates it, matching export_outlier_rows.
    hidden = build_filter_spec(
        "S0", None, None, None, None, None, outlier_factor=2.5, outlier_direction="above", qc_invert=False
    )
    df_hidden = store.get_table_page(cols, spec=hidden, limit=100)
    assert set(df_hidden["track_id"]) == {100, 200, 300}
    shown = build_filter_spec(
        "S0", None, None, None, None, None, outlier_factor=2.5, outlier_direction="above", qc_invert=True
    )
    df_shown = store.get_table_page(cols, spec=shown, limit=100)
    assert set(df_shown["track_id"]) == {400}


@pytest.mark.unit
def test_min_track_length_filter_via_store(tmp_path):
    # Track 100 has 3 timepoints; track 200 has 1. min_track_length=2 drops 200.
    feat = tmp_path / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * 4,
            "timepoint": [0, 1, 2, 0],
            "object_id": [1, 1, 1, 2],
            "volume": [10.0, 11.0, 12.0, 20.0],
        }
    ).to_parquet(feat / "features.parquet")
    trk = tmp_path / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 4,
            "timepoint": [0, 1, 2, 0],
            "object_id": [1, 1, 1, 2],
            "track_id": [100, 100, 100, 200],
            "parent_id": [-1, -1, -1, -1],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    store = TrackDataStore(discover_sources(tmp_path))

    spec = build_filter_spec("S0", None, None, None, None, None, min_track_length=2)
    df = store.get_table_page(["track_id", "volume"], spec=spec, limit=100)
    assert set(df["track_id"]) == {100}


# ----------------------------------------- F28: scatter3d click -> lineage focus
@pytest.mark.unit
def test_scatter3d_click_to_track_returns_clicked_track():
    click = {"points": [{"customdata": [42, 3], "x": 1.0, "y": 2.0, "z": 3.0}]}
    assert scatter3d_click_to_track(click) == 42


@pytest.mark.unit
def test_scatter3d_click_to_track_none_payload():
    assert scatter3d_click_to_track(None) is None
    assert scatter3d_click_to_track({}) is None
    assert scatter3d_click_to_track({"points": []}) is None


@pytest.mark.unit
def test_scatter3d_click_to_track_point_without_customdata():
    assert scatter3d_click_to_track({"points": [{"x": 1.0}]}) is None


# ----------------------------------------- F26: 3D mode -> centroid fetch kwargs
@pytest.mark.unit
def test_resolve_3d_centroid_mode_trajectory_is_default_path():
    # Trajectory: fetch per-(track, timepoint) rows (trajectory=True), no anim frame.
    assert resolve_3d_centroid_mode("trajectory", None) == (True, None)
    # The playback timepoint is ignored in trajectory mode (the path spans all frames).
    assert resolve_3d_centroid_mode("trajectory", 7) == (True, None)


@pytest.mark.unit
def test_resolve_3d_centroid_mode_time_uses_anim_timepoint():
    assert resolve_3d_centroid_mode("time", 5) == (False, 5)
    # Missing playback frame degrades to the mean view, not an empty single frame.
    assert resolve_3d_centroid_mode("time", None) == (False, None)


@pytest.mark.unit
def test_resolve_3d_centroid_mode_mean_and_unknown_are_markers_only():
    assert resolve_3d_centroid_mode("mean", None) == (False, None)
    assert resolve_3d_centroid_mode("mean", 3) == (False, None)
    assert resolve_3d_centroid_mode("bogus", 3) == (False, None)
    assert resolve_3d_centroid_mode(None, None) == (False, None)


# ----------------------------------------- F32: time-unit X axis + fit units
@pytest.mark.unit
def test_y_unit_for_column_volume_is_um3():
    assert y_unit_for_column("gpu_volume_um3_C1_nuclei_Crop") == "um^3"
    assert y_unit_for_column("GPU_VOLUME_UM3") == "um^3"


@pytest.mark.unit
def test_y_unit_for_column_2d_area_is_um2():
    assert y_unit_for_column("gpu_area_um2_C0_nuclei") == "um^2"


@pytest.mark.unit
def test_y_unit_for_column_non_volume_is_blank():
    assert y_unit_for_column("area") == ""
    assert y_unit_for_column(None) == ""
    assert y_unit_for_column("") == ""


@pytest.mark.unit
def test_chart_interval_min_minutes_returns_interval():
    assert chart_interval_min("minutes", 5.0) == 5.0


@pytest.mark.unit
def test_chart_interval_min_hours_returns_interval():
    # F49: hours also scale from the minutes-per-frame interval, so the magnitude
    # is the SAME as minutes — the unit (min vs h) is carried by x_units_to_chart.
    assert chart_interval_min("hours", 5.0) == 5.0


@pytest.mark.unit
def test_chart_interval_min_frames_returns_none():
    assert chart_interval_min("frames", 5.0) is None


@pytest.mark.unit
def test_chart_interval_min_nonpositive_or_bad_is_none():
    assert chart_interval_min("minutes", 0.0) is None
    assert chart_interval_min("minutes", -3.0) is None
    assert chart_interval_min("minutes", None) is None
    assert chart_interval_min("minutes", "x") is None
    assert chart_interval_min("hours", 0.0) is None
    assert chart_interval_min("hours", None) is None


@pytest.mark.unit
def test_x_units_to_chart_frames_is_dimensionless():
    # F49: frames (the default / any unknown value) => no time scaling, no slope X unit.
    assert x_units_to_chart("frames") == ("frames", None)
    assert x_units_to_chart(None) == ("frames", None)
    assert x_units_to_chart("bogus") == ("frames", None)


@pytest.mark.unit
def test_x_units_to_chart_minutes_maps_unit_and_slope():
    # F49: minutes -> ChartSpec.x_time_unit "minutes" + regression slope X unit "min".
    assert x_units_to_chart("minutes") == ("minutes", "min")


@pytest.mark.unit
def test_x_units_to_chart_hours_maps_unit_and_slope():
    # F49: hours -> ChartSpec.x_time_unit "hours" + regression slope X unit "h"
    # (so a volume-vs-time slope reads um^3/h).
    assert x_units_to_chart("hours") == ("hours", "h")


@pytest.mark.unit
def test_parse_frame_interval_min_parses_positive():
    assert parse_frame_interval_min("2.5") == 2.5
    assert parse_frame_interval_min(3.0) == 3.0


@pytest.mark.unit
def test_parse_frame_interval_min_defaults_to_one():
    assert parse_frame_interval_min("") == 1.0
    assert parse_frame_interval_min(None) == 1.0
    assert parse_frame_interval_min("nope") == 1.0
    assert parse_frame_interval_min("0") == 1.0
    assert parse_frame_interval_min("-2") == 1.0


@pytest.mark.unit
def test_read_frame_interval_min_reads_persisted_param(tmp_path):
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "Parameter": ["frame_interval_min", "other"],
            "Value": ["7.5", "x"],
            "Stage": ["io", "io"],
            "Description": ["", ""],
        }
    ).to_csv(cfg_dir / "processing_parameters.csv", index=False)
    assert read_frame_interval_min(str(tmp_path)) == 7.5


@pytest.mark.unit
def test_read_frame_interval_min_missing_project_defaults_to_one(tmp_path):
    assert read_frame_interval_min(str(tmp_path)) == 1.0
    assert read_frame_interval_min(None) == 1.0


@pytest.mark.unit
def test_build_chart_spec_sets_x_time_interval_min():
    spec = build_chart_spec("line", "timepoint", ["volume"], None, None, x_time_interval_min=5.0)
    assert spec.x_time_interval_min == 5.0


@pytest.mark.unit
def test_build_chart_spec_x_interval_none_or_nonpositive_keeps_default():
    spec = build_chart_spec("line", "timepoint", ["volume"], None, None, x_time_interval_min=None)
    assert spec.x_time_interval_min is None
    spec0 = build_chart_spec("line", "timepoint", ["volume"], None, None, x_time_interval_min=0.0)
    assert spec0.x_time_interval_min is None


@pytest.mark.unit
def test_build_chart_spec_sets_x_time_unit():
    # F49: the X-units choice flows through to ChartSpec.x_time_unit (default frames).
    assert build_chart_spec("line", "timepoint", ["volume"], None, None).x_time_unit == "frames"
    spec = build_chart_spec("line", "timepoint", ["volume"], None, None, x_time_unit="hours")
    assert spec.x_time_unit == "hours"


@pytest.mark.unit
def test_x_units_to_chart_feeds_build_chart_spec_unit():
    # F49: the app threads x_units_to_chart(...)[0] into build_chart_spec's x_time_unit
    # (and chart_interval_min into the interval), so e.g. "hours" yields an hours spec
    # that the trellis path (F53) and line/scatter builders both scale.
    unit, _ = x_units_to_chart("hours")
    spec = build_chart_spec(
        "trellis",
        "timepoint",
        ["volume"],
        None,
        "track_id",
        x_time_interval_min=chart_interval_min("hours", 10.0),
        x_time_unit=unit,
    )
    assert spec.x_time_unit == "hours"
    assert spec.x_time_interval_min == 10.0


# ----------------------------------------- F29: table page-size control
@pytest.mark.unit
def test_parse_table_page_size_parses_positive():
    assert parse_table_page_size("50") == 50
    assert parse_table_page_size(500) == 500
    assert parse_table_page_size(str(TABLE_PAGE_SIZE_ALL)) == TABLE_PAGE_SIZE_ALL


@pytest.mark.unit
def test_parse_table_page_size_defaults_for_bad_value():
    assert parse_table_page_size(None) == TABLE_PAGE_SIZE
    assert parse_table_page_size("") == TABLE_PAGE_SIZE
    assert parse_table_page_size("nope") == TABLE_PAGE_SIZE
    assert parse_table_page_size("0") == TABLE_PAGE_SIZE
    assert parse_table_page_size("-5") == TABLE_PAGE_SIZE


@pytest.mark.unit
def test_table_page_size_default_raised_above_25():
    # F29: the default page size is raised from the old 25 so more rows show.
    assert TABLE_PAGE_SIZE > 25
    assert 25 in TABLE_PAGE_SIZE_OPTIONS


# ----------------------------------------- F30/F45: default view config
@pytest.mark.unit
def test_default_preset_name_is_reserved_sentinel():
    assert DEFAULT_PRESET_NAME == "__default__"


# ----------------------------------------- REVIEW-MED3: full filter state in presets
@pytest.mark.unit
def test_numeric_filters_to_preset_serializes_columns():
    nf = numeric_filters_to_preset([("area", 1.0, 9.0), ("vol", 2.0, 3.0)])
    assert nf == {"area": [1.0, 9.0], "vol": [2.0, 3.0]}


@pytest.mark.unit
def test_numeric_filters_to_preset_skips_malformed_and_dedupes():
    nf = numeric_filters_to_preset([("area", 1.0, 9.0), ("", 0.0, 1.0), ("area", 5.0, 6.0)])
    # Blank column dropped; the later 'area' overwrites the earlier.
    assert nf == {"area": [5.0, 6.0]}


@pytest.mark.unit
def test_numeric_filters_from_preset_round_trips():
    nf = {"area": [1.0, 9.0]}
    assert numeric_filters_from_preset({NUMERIC_FILTERS_KEY: nf}) == nf


@pytest.mark.unit
def test_numeric_filters_from_preset_tolerates_missing_and_bad():
    assert numeric_filters_from_preset({}) == {}
    assert numeric_filters_from_preset(None) == {}
    assert numeric_filters_from_preset({NUMERIC_FILTERS_KEY: {"a": [1.0]}}) == {}
    assert numeric_filters_from_preset({NUMERIC_FILTERS_KEY: "nope"}) == {}


@pytest.mark.unit
def test_preset_control_keys_include_full_filter_state():
    # REVIEW-MED3: cat values + the whole QC block round-trip through a preset.
    for key in ("cat_filter_vals", "outlier_factor", "outlier_direction", "min_track_length", "qc_mode"):
        assert key in PRESET_CONTROL_KEYS


@pytest.mark.unit
def test_serialize_view_config_captures_qc_cat_and_numeric_filters():
    panels = [{"id": "p1", "type": "scatter"}]
    controls = {
        "scene": "S0",
        "cat_filter_vals": ["G1", "S"],
        "outlier_factor": 2.5,
        "outlier_direction": "above",
        "min_track_length": 3,
        "qc_mode": "show_only",
    }
    cfg = serialize_view_config(
        panels, [{"i": "p1", "x": 0, "y": 0, "w": 6, "h": 8}], controls, numeric_filters=[("area", 1.0, 9.0)]
    )
    restored = filters_from_view_config(cfg)
    assert restored["cat_filter_vals"] == ["G1", "S"]
    assert restored["qc_mode"] == "show_only"
    assert restored["outlier_factor"] == 2.5
    assert restored["min_track_length"] == 3
    # A v1 (column, lo, hi) window is saved as a feature filter row.
    row = {"column": "area", "lo": 1.0, "hi": 9.0, "mode": "value", "include_missing": False, "invert": False}
    assert cfg["filters"]["numeric"] == [row]
    # Without the store's column ranges no v1 map is written beside it; with them it is.
    assert numeric_filters_from_view_config(cfg) == {}
    with_map = serialize_view_config(panels, None, controls, [("area", 1.0, 9.0)], column_range=lambda c: (0.0, 9.0))
    assert numeric_filters_from_view_config(with_map) == {"area": [1.0, 9.0]}


@pytest.mark.unit
def test_serialize_view_config_no_numeric_filters_omits_block():
    cfg = serialize_view_config([{"id": "p1", "type": "scatter"}], None, {"scene": "S0"})
    assert NUMERIC_FILTERS_KEY not in cfg["filters"]
    assert numeric_filters_from_view_config(cfg) == {}


# ----------------------------------------- REVIEW-MED4: extra-panel split
@pytest.mark.unit
def test_extra_panels_from_view_config_drops_primaries():
    cfg = {
        "layout": [
            {"i": "panel-chart", "type": "chart"},
            {"i": "panel-lineage", "type": "lineage"},
            {"i": "panel-1", "type": "box"},
            {"i": "panel-2", "type": "violin"},
        ]
    }
    extras = extra_panels_from_view_config(cfg)
    assert [p["id"] for p in extras] == ["panel-1", "panel-2"]
    assert [p["type"] for p in extras] == ["box", "violin"]


@pytest.mark.unit
def test_extra_panels_from_view_config_empty_for_primary_only():
    cfg = {"layout": [{"i": "panel-chart", "type": "chart"}, {"i": "panel-lineage", "type": "lineage"}]}
    assert extra_panels_from_view_config(cfg) == []


# ----------------------------------------- F35: unified grid model
@pytest.mark.unit
def test_default_unified_panels_are_the_two_primaries():
    panels = default_unified_panels()
    assert [p["id"] for p in panels] == list(PRIMARY_PANEL_IDS)
    assert panels[0] == {"id": PRIMARY_CHART_PANEL_ID, "type": "chart"}
    assert panels[1] == {"id": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage"}


@pytest.mark.unit
def test_default_unified_layout_covers_both_primaries_side_by_side():
    layout = default_unified_layout()
    by_id = {item["i"]: item for item in layout}
    assert set(by_id) == set(PRIMARY_PANEL_IDS)
    # Chart on the left, lineage to its right (x offset by the chart's width).
    assert by_id[PRIMARY_CHART_PANEL_ID]["x"] == 0
    assert by_id[PRIMARY_LINEAGE_PANEL_ID]["x"] == by_id[PRIMARY_CHART_PANEL_ID]["w"]
    # The rowHeight fill math (rows * rowHeight ~= card height) assumes every layout
    # spans the full 12 rows; both primaries must reach row 12 (side-by-side, h=12).
    assert max(it["y"] + it["h"] for it in layout) == 12


@pytest.mark.unit
def test_even_tile_layout_three_panels_span_full_rows():
    # The bootstrapped default (3 panels) must also span 12 rows so the grid fills
    # vertically on first load the same as after Even split.
    out = even_tile_layout(["a", "b", "c"], cols=GRID_COLS, total_rows=12)
    assert max(it["y"] + it["h"] for it in out) == 12


@pytest.mark.unit
def test_merge_panels_with_primaries_prepends_primaries_and_keeps_extra_order():
    extras = [{"id": "panel-1", "type": "box"}, {"id": "panel-2", "type": "violin"}]
    merged = merge_panels_with_primaries(extras)
    assert [p["id"] for p in merged] == [
        PRIMARY_CHART_PANEL_ID,
        PRIMARY_LINEAGE_PANEL_ID,
        "panel-1",
        "panel-2",
    ]


@pytest.mark.unit
def test_merge_panels_with_primaries_drops_extra_colliding_with_primary():
    # A stored extra that reuses a primary id must not duplicate the singleton.
    extras = [{"id": PRIMARY_CHART_PANEL_ID, "type": "chart"}, {"id": "panel-1", "type": "box"}]
    merged = merge_panels_with_primaries(extras)
    assert [p["id"] for p in merged] == [PRIMARY_CHART_PANEL_ID, PRIMARY_LINEAGE_PANEL_ID, "panel-1"]


@pytest.mark.unit
def test_merge_panels_with_primaries_none_yields_just_primaries():
    assert merge_panels_with_primaries(None) == default_unified_panels()
    assert merge_panels_with_primaries([]) == default_unified_panels()


# ----------------------------------------- F38: panel maximize/restore
@pytest.mark.unit
def test_toggle_maximized_panel_enters_full_view():
    assert toggle_maximized_panel(None, "panel-1") == "panel-1"


@pytest.mark.unit
def test_toggle_maximized_panel_same_panel_restores():
    assert toggle_maximized_panel("panel-1", "panel-1") is None


@pytest.mark.unit
def test_toggle_maximized_panel_switches_to_other_panel():
    assert toggle_maximized_panel("panel-1", "panel-2") == "panel-2"


@pytest.mark.unit
def test_toggle_maximized_panel_close_button_restores():
    # The close (✕) button passes panel_id=None to always restore.
    assert toggle_maximized_panel("panel-1", None) is None
    # A blank id is treated like the close button.
    assert toggle_maximized_panel("panel-1", "") is None


@pytest.mark.unit
def test_maximize_item_layout_pins_target_and_parks_others():
    layout = [
        {"i": "panel-chart", "x": 0, "y": 0, "w": 7, "h": 9},
        {"i": "panel-lineage", "x": 7, "y": 0, "w": 5, "h": 9},
        {"i": "panel-1", "x": 0, "y": 9, "w": 6, "h": 8},
    ]
    out = maximize_item_layout(layout, "panel-lineage")
    by_id = {item["i"]: item for item in out}
    # Target fills the grid from the origin.
    assert by_id["panel-lineage"] == {"i": "panel-lineage", "x": 0, "y": 0, "w": GRID_COLS, "h": MAXIMIZE_FULL_H}
    # Every other panel is parked at zero height, stacked below the full panel.
    assert by_id["panel-chart"]["h"] == 0
    assert by_id["panel-1"]["h"] == 0
    assert by_id["panel-chart"]["y"] >= MAXIMIZE_FULL_H
    assert by_id["panel-1"]["y"] >= MAXIMIZE_FULL_H


@pytest.mark.unit
def test_maximize_item_layout_none_returns_normalized_layout():
    layout = [{"i": "panel-1", "x": 1, "y": 2, "w": 4, "h": 5}]
    assert maximize_item_layout(layout, None) == [{"i": "panel-1", "x": 1, "y": 2, "w": 4, "h": 5}]


@pytest.mark.unit
def test_maximize_item_layout_unknown_id_returns_layout_unchanged():
    layout = [{"i": "panel-1", "x": 0, "y": 0, "w": 6, "h": 8}]
    # An id not in the layout (e.g. a stale maximize) must not park everything.
    assert maximize_item_layout(layout, "missing") == layout


@pytest.mark.unit
def test_maximize_item_layout_skips_idless_and_coerces_geometry():
    layout = ["not-a-dict", {"x": 0, "y": 0}, {"i": "p1", "x": "0", "y": "0", "w": "6", "h": "8"}]
    out = maximize_item_layout(layout, None)
    assert out == [{"i": "p1", "x": 0, "y": 0, "w": 6, "h": 8}]


# ------------------------------------------------- F64: even_tile_layout (no overlap)
def _assert_no_overlap(tiles):
    """Assert no two tiles' [x,x+w) x [y,y+h) rectangles intersect."""
    for a, b in itertools.combinations(tiles, 2):
        ax0, ax1 = a["x"], a["x"] + a["w"]
        ay0, ay1 = a["y"], a["y"] + a["h"]
        bx0, bx1 = b["x"], b["x"] + b["w"]
        by0, by1 = b["y"], b["y"] + b["h"]
        overlap = ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1
        assert not overlap, f"tiles overlap: {a} vs {b}"


def _rows_cover_cols(tiles, cols):
    """Assert the widths in each row (same y) sum to ``cols``."""
    by_y: dict[int, int] = {}
    for t in tiles:
        by_y[t["y"]] = by_y.get(t["y"], 0) + t["w"]
    for y, total_w in by_y.items():
        assert total_w == cols, f"row y={y} widths sum to {total_w}, expected {cols}"


@pytest.mark.unit
def test_even_tile_layout_single_panel_is_full_width():
    out = even_tile_layout(["p1"], cols=GRID_COLS, total_rows=12)
    assert out == [{"i": "p1", "x": 0, "y": 0, "w": GRID_COLS, "h": 12}]


@pytest.mark.unit
def test_even_tile_layout_two_panels_side_by_side_halves():
    ids = ["a", "b"]
    out = even_tile_layout(ids, cols=GRID_COLS, total_rows=12)
    assert {t["i"] for t in out} == set(ids)
    _assert_no_overlap(out)
    _rows_cover_cols(out, GRID_COLS)
    # Two equal halves, full height.
    assert all(t["w"] == GRID_COLS // 2 for t in out)
    assert all(t["h"] == 12 for t in out)
    assert {t["x"] for t in out} == {0, GRID_COLS // 2}


@pytest.mark.unit
def test_even_tile_layout_four_panels_2x2_quadrants():
    ids = ["a", "b", "c", "d"]
    out = even_tile_layout(ids, cols=GRID_COLS, total_rows=12)
    assert {t["i"] for t in out} == set(ids)
    _assert_no_overlap(out)
    _rows_cover_cols(out, GRID_COLS)
    # Equal quadrants: half width, half height.
    assert all(t["w"] == GRID_COLS // 2 for t in out)
    assert all(t["h"] == 6 for t in out)
    assert {(t["x"], t["y"]) for t in out} == {(0, 0), (6, 0), (0, 6), (6, 6)}


@pytest.mark.unit
def test_even_tile_layout_six_panels_3x2_grid():
    ids = ["a", "b", "c", "d", "e", "f"]
    out = even_tile_layout(ids, cols=GRID_COLS, total_rows=12)
    assert {t["i"] for t in out} == set(ids)
    _assert_no_overlap(out)
    _rows_cover_cols(out, GRID_COLS)
    # 3 columns x 2 rows: third width, half height.
    assert all(t["w"] == GRID_COLS // 3 for t in out)
    assert all(t["h"] == 6 for t in out)
    # Two rows, three columns each.
    assert sorted({t["y"] for t in out}) == [0, 6]
    assert sorted({t["x"] for t in out}) == [0, 4, 8]


@pytest.mark.unit
def test_even_tile_layout_covers_ids_and_no_overlap_for_many_n():
    # Every panel count up to 9 must produce non-overlapping tiles whose per-row
    # widths exhaust the column budget, covering all ids exactly once.
    for n in range(1, 10):
        ids = [f"p{i}" for i in range(n)]
        out = even_tile_layout(ids, cols=GRID_COLS, total_rows=12)
        assert [t["i"] for t in out] == ids
        _assert_no_overlap(out)
        _rows_cover_cols(out, GRID_COLS)


@pytest.mark.unit
def test_even_tile_layout_empty_and_dedup():
    assert even_tile_layout([]) == []
    assert even_tile_layout(None) == []
    # Blank/duplicate ids are dropped so the budget isn't split across phantoms.
    out = even_tile_layout(["a", "a", "", "b"], cols=GRID_COLS, total_rows=12)
    assert [t["i"] for t in out] == ["a", "b"]


# ----------------------------------------------------- F57: panel click -> track
def _panel_graph_ids(*panel_ids):
    return [{"type": "dv-panel-graph", "panel": pid} for pid in panel_ids]


@pytest.mark.unit
def test_panel_click_payload_matches_triggered_panel():
    gids = _panel_graph_ids("panel-1", "panel-2")
    clicks = [None, {"points": [{"customdata": [42]}]}]
    assert panel_click_payload("panel-2", gids, clicks) == {"points": [{"customdata": [42]}]}
    # The other panel's (None) payload is returned for its id.
    assert panel_click_payload("panel-1", gids, clicks) is None


@pytest.mark.unit
def test_panel_click_payload_unmatched_or_missing_trigger_is_none():
    gids = _panel_graph_ids("panel-1")
    clicks = [{"points": [{"customdata": [7]}]}]
    assert panel_click_payload("panel-9", gids, clicks) is None
    assert panel_click_payload(None, gids, clicks) is None
    assert panel_click_payload("panel-1", None, None) is None


@pytest.mark.unit
@pytest.mark.parametrize("chart_kind", ["line", "scatter", "line+markers", "trellis", "scatter3d"])
def test_panel_click_to_track_ids_isolates_clicked_track_for_every_chart_type(chart_kind):
    # F57: a single point click in ANY extra panel chart type carries
    # customdata[0]=track_id (the shared selection contract), so the click maps to
    # exactly that track regardless of which chart kind the panel renders.
    gids = _panel_graph_ids("panel-1", "panel-2")
    # A 2D row is [track, tp, class, y]; a 3D row is [track, tp]; both put track first.
    customdata = [55, 3] if chart_kind == "scatter3d" else [55, 3, "G1", 1.2]
    clicks = [None, {"points": [{"customdata": customdata}]}]
    assert panel_click_to_track_ids("panel-2", gids, clicks) == [55]


@pytest.mark.unit
def test_panel_click_to_track_ids_empty_for_no_click_or_no_customdata():
    gids = _panel_graph_ids("panel-1")
    assert panel_click_to_track_ids("panel-1", gids, [None]) == []
    # A point with no customdata yields no track.
    assert panel_click_to_track_ids("panel-1", gids, [{"points": [{"x": 1}]}]) == []
    # An unmatched / missing trigger yields no track (never blanks every plot).
    assert panel_click_to_track_ids("panel-9", gids, [{"points": [{"customdata": [1]}]}]) == []
    assert panel_click_to_track_ids(None, gids, [{"points": [{"customdata": [1]}]}]) == []


# --------------------------------------------------- F58: lineage free-zoom gating
@pytest.mark.unit
@pytest.mark.parametrize(
    "trigger",
    ["dv-scene", "dv-tracks", "dv-lineage-focus", "dv-lineage-reset", "dv-lineage-view"],
)
def test_lineage_should_fit_true_on_genuine_focus_change(trigger):
    # A focus change (scene, new selection, scatter3d focus, or Reset zoom) re-fits.
    assert lineage_should_fit(trigger) is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "trigger",
    ["dv-store-rev", "dv-panels", "dv-x-units", None],
)
def test_lineage_should_fit_false_on_incidental_rerun(trigger):
    # Incidental reruns (classifier rebuild, grid rebuild, X-units relabel, initial)
    # must NOT re-force ranges, so the user's manual zoom/pan persists (can zoom out).
    assert lineage_should_fit(trigger) is False


@pytest.mark.unit
def test_lineage_should_fit_false_for_pattern_matching_id():
    # A pattern-matching triggered_id (a dict, e.g. an interval/panel control) is not
    # a focus change.
    assert lineage_should_fit({"type": "dv-panel-graph", "panel": "panel-1"}) is False


# ------------------------------------------------- F60: maximize -> fill the window
@pytest.mark.unit
def test_panel_is_maximized_true_only_for_the_maximized_panel():
    assert panel_is_maximized("panel-1", "panel-1") is True
    assert panel_is_maximized("panel-1", "panel-2") is False


@pytest.mark.unit
def test_panel_is_maximized_false_when_nothing_maximized_or_blank():
    assert panel_is_maximized(None, "panel-1") is False
    assert panel_is_maximized("", "panel-1") is False
    assert panel_is_maximized("panel-1", None) is False
    assert panel_is_maximized("panel-1", "") is False


@pytest.mark.unit
def test_panel_is_maximized_coerces_to_string():
    # Ids round-trip through stores as strings, but coerce defensively.
    assert panel_is_maximized(1, "1") is True


# --------------------------------------------------------------------------- #
# F62 — background MP4 export status helpers
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_mp4_status_path_is_per_session_under_exports(tmp_path):
    p = mp4_status_path(str(tmp_path), "sess-A")
    assert p.parent.name == "exports"
    assert p.parent.parent.name == "visualizations"
    assert p.name == ".mp4_status_sess-A.json"
    # A different session never collides with the first.
    assert mp4_status_path(str(tmp_path), "sess-B") != p


@pytest.mark.unit
def test_mp4_status_path_falls_back_without_root_or_session():
    p = mp4_status_path(None, None)
    assert p.name == ".mp4_status_default.json"
    assert p.parent.name == "exports"


@pytest.mark.unit
def test_write_then_read_mp4_status_round_trips(tmp_path):
    p = mp4_status_path(str(tmp_path), "s")
    write_mp4_status(p, {"state": "running", "done": 2, "total": 5})
    assert read_mp4_status(p) == {"state": "running", "done": 2, "total": 5}


@pytest.mark.unit
def test_read_mp4_status_missing_returns_empty(tmp_path):
    assert read_mp4_status(tmp_path / "nope.json") == {}


@pytest.mark.unit
def test_read_mp4_status_corrupt_returns_empty(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert read_mp4_status(bad) == {}


@pytest.mark.unit
def test_format_mp4_status_covers_every_state():
    assert format_mp4_status({"state": "running", "done": 3, "total": 10}) == "Exporting MP4… frame 3/10"
    assert format_mp4_status({"state": "running", "done": 0, "total": 0}) == "Exporting MP4… preparing"
    assert format_mp4_status({"state": "done", "path": "/a/b/track_1_volume.mp4"}) == "Exported track_1_volume.mp4"
    assert format_mp4_status({"state": "error", "error": "boom"}) == "MP4 export failed: boom"
    assert format_mp4_status({}) == ""


@pytest.mark.unit
def test_run_mp4_export_job_writes_done_status_and_path(tmp_path, monkeypatch):
    # The job runner is the daemon-thread target: it must run the export and end
    # in a "done" status carrying the output path (no exception escapes).
    import bfs2.ui.dashboard.export_callbacks as export_mod

    store = _make_store(tmp_path)
    out = tmp_path / "track_100.mp4"
    out.write_bytes(b"x")
    monkeypatch.setattr(export_mod, "_export_track_movie", lambda *a, **k: out)
    status_path = mp4_status_path(str(tmp_path), "s")
    run_mp4_export_job(status_path, store, DashboardConfig(project_root=str(tmp_path)), "S0", 100, "volume", None)
    status = read_mp4_status(status_path)
    assert status["state"] == "done"
    assert status["path"] == str(out)


@pytest.mark.unit
def test_run_mp4_export_job_captures_error_in_status(tmp_path, monkeypatch):
    # A failing export must NOT kill the thread silently — the real message lands
    # in the status file for the poller to surface.
    import bfs2.ui.dashboard.export_callbacks as export_mod

    def _boom(*a, **k):
        raise ValueError("bad raw path")

    monkeypatch.setattr(export_mod, "_export_track_movie", _boom)
    status_path = mp4_status_path(str(tmp_path), "s")
    run_mp4_export_job(
        status_path, _make_store(tmp_path), DashboardConfig(project_root=str(tmp_path)), "S0", 1, "v", None
    )
    status = read_mp4_status(status_path)
    assert status["state"] == "error"
    assert "bad raw path" in status["error"]


@pytest.mark.unit
def test_run_mp4_export_job_forwards_progress_to_status(tmp_path, monkeypatch):
    # The job must wire on_progress through to the export so per-frame progress is
    # streamed to the status file while it runs.
    import bfs2.ui.dashboard.export_callbacks as export_mod

    captured = {}

    def _fake_export(store, cfg, scene, track_id, feature, color_by, on_progress=None, fps=7):
        captured["on_progress"] = on_progress
        captured["fps"] = fps
        on_progress(2, 4)  # simulate a mid-run progress tick
        return tmp_path / "m.mp4"

    monkeypatch.setattr(export_mod, "_export_track_movie", _fake_export)
    status_path = mp4_status_path(str(tmp_path), "s")
    run_mp4_export_job(
        status_path, _make_store(tmp_path), DashboardConfig(project_root=str(tmp_path)), "S0", 7, "v", None
    )
    assert callable(captured["on_progress"])
    # Final status is "done" (the last write wins after the progress tick).
    assert read_mp4_status(status_path)["state"] == "done"


@pytest.mark.unit
def test_emit_heartbeat_noop_without_session(tmp_path):
    """No project_root/session_id => the heartbeat write is skipped entirely (F77)."""
    import bfs2.visualization.ipc as ipc_mod

    with mock.patch.object(ipc_mod, "write_heartbeat") as wh:
        _emit_heartbeat(DashboardConfig(project_root="", session_id=""))
    wh.assert_not_called()


@pytest.mark.unit
def test_emit_heartbeat_tolerates_write_failure(tmp_path, monkeypatch):
    """A failed heartbeat write never propagates out of the callback (F77, no 500)."""
    import bfs2.visualization.ipc as ipc_mod

    def _boom(*args, **kwargs):
        raise PermissionError(32, "file in use by another process")

    monkeypatch.setattr(ipc_mod, "write_heartbeat", _boom)
    # Must NOT raise — a missed heartbeat is harmless and the callback must not 500.
    _emit_heartbeat(DashboardConfig(project_root=str(tmp_path), session_id="s"))


@pytest.mark.unit
def test_x_units_scale_frames_minutes_hours():

    assert x_units_scale("frames", 10.0) == 1.0
    assert x_units_scale("minutes", 10.0) == 10.0  # frame * interval
    assert x_units_scale("hours", 30.0) == 0.5  # frame * interval / 60
    # No real-time interval -> frames (1.0), regardless of unit label.
    assert x_units_scale("minutes", 0.0) == 1.0
    assert x_units_scale("minutes", None) == 1.0


@pytest.mark.unit
def test_selection_frames_aligns_with_selection_xy():

    sel = {
        "points": [
            {"x": 0.0, "y": 10.0, "customdata": [100, 0, "G1", 10.0]},
            {"x": 5.0, "y": 11.0, "customdata": [100, 5, "S", 11.0]},
            {"x": 9.0, "y": 12.0},  # no customdata -> frame None, still kept (has x/y)
        ]
    }
    xs, ys = selection_xy(sel, "volume", "volume")
    frames = _selection_frames(sel)
    assert len(frames) == len(xs) == 3  # 1:1 alignment with selection_xy
    assert frames[0] == 0.0 and frames[1] == 5.0 and frames[2] is None
    assert _selection_frames(None) == []


# --------------------------------------------------------------------------- #
# Lineage-QC export callback (§5.8): the True-IoU toggle + the diagnostics wiring #
# --------------------------------------------------------------------------- #
def _make_store_with_lineage(root: Path, *, with_predictions: bool = True, with_volume: bool = True) -> TrackDataStore:
    """Build a store with a real lineage (a single-child continuation) + centroids.

    Two tracks: 100 (t0..2) and 200 (t3..4), with 200 a SINGLE child of 100 (a
    continuation-relabel link the QC export flags). Carries µm centroid columns
    (so the candidate KD-tree runs) and, by default, a µm³ volume column + a
    classifier-predictions run (toggled off to exercise the noclf / no-volume
    graceful paths). The lineage ``tracking_data.json`` is written beside the
    LUT, in the run folder the Data Viewer joins and resolves the lineage from.
    """
    import json

    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    cols: dict[str, list] = {
        "scene_id": ["S0"] * 5,
        "timepoint": [0, 1, 2, 3, 4],
        "object_id": [1, 1, 1, 2, 2],
        "centroid_x_um": [0.0, 1.0, 2.0, 3.0, 4.0],
        "centroid_y_um": [0.0] * 5,
        "centroid_z_um": [0.0] * 5,
    }
    if with_volume:
        cols["gpu_volume_um3"] = [10.0, 11.0, 40.0, 5.0, 6.0]
    else:
        cols["area"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    pd.DataFrame(cols).to_parquet(feat / "features.parquet")

    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * 5,
            "timepoint": [0, 1, 2, 3, 4],
            "object_id": [1, 1, 1, 2, 2],
            "track_id": [100, 100, 100, 200, 200],
            "parent_id": [-1, -1, -1, 100, 100],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)

    if with_predictions:
        cls = root / "classifier_predictions" / "m1"
        cls.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "scene_id": ["S0"] * 5,
                "timepoint": [0, 1, 2, 3, 4],
                "object_id": [1, 1, 1, 2, 2],
                "predicted_class": ["G1", "S", "M", "G1", "S"],
                "confidence": [0.9, 0.8, 0.7, 0.6, 0.95],
            }
        ).to_csv(cls / "predictions.csv", index=False)

    scene_dir = trk
    tracks = {
        "100": [
            {"timepoint": 0, "centroid": [0, 0, 0]},
            {"timepoint": 1, "centroid": [1, 0, 0]},
            {"timepoint": 2, "centroid": [2, 0, 0]},
        ],
        "200": [
            {"timepoint": 3, "centroid": [3, 0, 0], "parent_id": 100},
            {"timepoint": 4, "centroid": [4, 0, 0]},
        ],
    }
    (scene_dir / "tracking_data.json").write_text(json.dumps({"tracks": tracks}))

    return TrackDataStore(discover_sources(root))


def _scene_state(scene):
    """A ``dv-filter-state`` payload for ``scene`` (the lineage callbacks read the scene from it, C5)."""
    from bfs2.ui.dashboard.filter_state import FilterState

    return FilterState.from_controls(scene=scene).to_store()


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_export_lineage_qc_asks_for_one_scene_under_all_scenes(tmp_path):
    # Regression (C5): the export read the raw picker, so "All scenes" ran the report
    # for a scene called "__all__"; the filter state resolves it to no scene.
    from bfs2.ui.dashboard.modes import ALL_SCENES

    store = _make_store_with_lineage(tmp_path)
    _app, cb = _lineage_qc_callback(store, tmp_path)
    msg, loading = cb(1, _scene_state(ALL_SCENES), False)
    assert msg.startswith("Pick one scene") and loading is False
    assert not (tmp_path / "lineage_qc").exists()


def _lineage_qc_export_callback():
    """Return the server export callback's inner closure from the global registry.

    The export callback drives TWO outputs (the status text + the button's loading
    spinner), so Dash keys it by the combined output spec
    (``..dv-lineage-qc-status.children...dv-lineage-qc-export-btn.loading..``) rather
    than the plain ``dv-lineage-qc-status.children``. The instant-feedback clientside
    callback writes the SAME two props with ``allow_duplicate=True`` and gets an
    ``@<hash>`` suffix. Match the server callback: the status-text key WITHOUT that
    suffix. ``__wrapped__`` is the inner closure (callable outside a Dash request).
    """
    from dash._callback import GLOBAL_CALLBACK_MAP

    key = next(k for k in GLOBAL_CALLBACK_MAP if "dv-lineage-qc-status.children" in k and "@" not in k)
    return GLOBAL_CALLBACK_MAP[key]["callback"].__wrapped__


def _lineage_qc_callback(store, project_root):
    """Build the app for ``store`` and return its (freshly re-bound) export callback.

    The dashboard registers its callbacks via the module-level ``@callback`` (the
    global Dash registry), and each ``build_dash_app`` re-binds the closure for a
    given output id to its own ``store``/``cfg`` — so grabbing the callback right
    after the build under test yields that build's callback.
    """
    app = build_dash_app(store, DashboardConfig(project_root=str(project_root), session_id="s"))
    return app, _lineage_qc_export_callback()


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_has_true_iou_toggle(tmp_path):
    # §5.8: a True-IoU dmc.Switch sits beside the Export QC button (off by default).
    # The lineage panel body lives in the unified grid's ``items`` prop, so use the
    # items-descending finder (_find_deep), not the plain children walker.
    store = _make_store_with_lineage(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    toggle = _find_deep(app.layout, "dv-lineage-qc-trueiou")
    assert toggle is not None
    assert toggle.checked is False
    # And the Export QC button it sits beside is still present.
    assert _find_deep(app.layout, "dv-lineage-qc-export-btn") is not None


def _make_store_with_two_founder_trees(root: Path) -> TrackDataStore:
    """Founder 1 -> 2, 3 -> 4, 5 (daughters of 2) plus an unrelated founder 9 -> 10, 11.

    One object per track per timepoint (object id = track id), written as the
    features table, the track map and the ``tracking_data.json`` lineage the Data
    Viewer resolves beside that track map (one tracking run folder).
    """
    import json

    spans = {1: (0, 1), 2: (2, 3), 3: (2, 3), 4: (4, 5), 5: (4, 5), 9: (0, 1), 10: (2, 5), 11: (2, 5)}
    parents = {2: 1, 3: 1, 4: 2, 5: 2, 10: 9, 11: 9}
    rows = [(tp, tid) for tid, (t0, t1) in spans.items() for tp in range(t0, t1 + 1)]
    feat = root / "features"
    feat.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["S0"] * len(rows),
            "timepoint": [tp for tp, _ in rows],
            "object_id": [tid for _, tid in rows],
            "volume": [float(tid) for _, tid in rows],
        }
    ).to_parquet(feat / "features.parquet")
    trk = root / "tracked" / "Position_S0"
    trk.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "scene_id": ["Position_S0"] * len(rows),
            "timepoint": [tp for tp, _ in rows],
            "object_id": [tid for _, tid in rows],
            "track_id": [tid for _, tid in rows],
            "parent_id": [parents.get(tid, -1) for _, tid in rows],
        }
    ).to_csv(trk / "object_id_to_track_id.csv", index=False)
    scene_dir = trk
    tracks = {
        str(tid): [
            {"timepoint": tp, "centroid": [0, 0, 0], **({"parent_id": parents[tid]} if tid in parents else {})}
            for tp in range(t0, t1 + 1)
        ]
        for tid, (t0, t1) in spans.items()
    }
    (scene_dir / "tracking_data.json").write_text(json.dumps({"tracks": tracks}))
    return TrackDataStore(discover_sources(root))


def _registered_callback(*output_parts: str):
    """The inner closure of the registered callback whose output key holds every part."""
    from dash._callback import GLOBAL_CALLBACK_MAP

    key = next(k for k in GLOBAL_CALLBACK_MAP if all(part in k for part in output_parts))
    return GLOBAL_CALLBACK_MAP[key]["callback"].__wrapped__


def _call_with_trigger(fn, prop_id: str, **kwargs):
    """Call a callback closure with ``ctx.triggered`` set to ``prop_id`` (outside a request)."""
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    token = context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop_id, "value": None}]))
    try:
        return fn(**kwargs)
    finally:
        context_value.reset(token)


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_has_lineage_view_mode_control(tmp_path):
    # The lineage header carries the Parent -> daughters / Full tree switch, defaulting
    # to parent -> daughters so the existing behaviour is unchanged.
    import dash_mantine_components as dmc

    store = _make_store_with_lineage(tmp_path)
    app = build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    control = _find_deep(app.layout, "dv-lineage-view")
    assert isinstance(control, dmc.SegmentedControl)
    assert control.value == LINEAGE_VIEW_PARENT_DAUGHTERS
    assert [(o["label"], o["value"]) for o in control.data] == [
        ("Parent → daughters", LINEAGE_VIEW_PARENT_DAUGHTERS),
        ("Full tree", LINEAGE_VIEW_FULL_TREE),
    ]
    assert "data" not in _find_component(app.layout, "dv-lineage-clicked").to_plotly_json()["props"]


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_lineage_select_callback_full_tree_and_mode_switch(tmp_path):
    store = _make_store_with_two_founder_trees(tmp_path)
    build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    select = _registered_callback("dv-tracks.value", "dv-lineage-clicked.data")
    click = {"points": [{"customdata": [4]}]}
    base = {"selected": None, "_clear": 0, "filter_data": _scene_state("Position_S0")}

    # Default mode: the leaf's parent + itself (no daughters), exactly as before.
    tracks, last = _call_with_trigger(
        select,
        "dv-lineage.clickData",
        click=click,
        mode=LINEAGE_VIEW_PARENT_DAUGHTERS,
        last_click=None,
        tracks=[],
        **base,
    )
    assert tracks == ["2", "4"]
    assert last == {"seeds": [4], "tracks": ["2", "4"]}

    # Switching to Full tree regroups the SAME clicked leaf into its founder's tree
    # (never the unrelated 9 -> 10, 11 tree).
    tracks, last = _call_with_trigger(
        select,
        "dv-lineage-view.value",
        click=click,
        mode=LINEAGE_VIEW_FULL_TREE,
        last_click=last,
        tracks=tracks,
        **base,
    )
    assert tracks == ["1", "2", "3", "4", "5"]
    assert last["seeds"] == [4]

    # A click in Full tree mode on the other tree's leaf selects that tree only.
    tracks, last = _call_with_trigger(
        select,
        "dv-lineage.clickData",
        click={"points": [{"customdata": [11]}]},
        mode=LINEAGE_VIEW_FULL_TREE,
        last_click=last,
        tracks=tracks,
        **base,
    )
    assert tracks == ["9", "10", "11"]

    # Clear releases the selection and forgets the clicked track.
    assert _call_with_trigger(
        select,
        "dv-lineage-clear.n_clicks",
        click=click,
        mode=LINEAGE_VIEW_FULL_TREE,
        last_click=last,
        tracks=tracks,
        **base,
    ) == ([], None)


def _lineage_figure_overlay_and_nodes(fig):
    widths = [t.line.width for t in fig.data if t.mode == "lines"]
    node = next(t for t in fig.data if getattr(t, "customdata", None) is not None)
    return widths, sorted(int(row[0]) for row in node.customdata)


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_lineage_figure_callbacks_follow_the_view_mode(tmp_path):
    # The primary lineage AND an extra lineage panel highlight the clicked leaf's
    # ancestry in Full tree mode (the 5-px path overlay) and not otherwise.
    store = _make_store_with_two_founder_trees(tmp_path)
    build_dash_app(store, DashboardConfig(project_root=str(tmp_path), session_id="s"))
    tree = ["1", "2", "3", "4", "5"]
    last = {"seeds": [4], "tracks": tree}

    update_lineage = _registered_callback("dv-lineage.figure")
    filter_data = FilterState.from_controls(scene="Position_S0", tracks=tree).to_store()
    common = {
        "filter_data": filter_data,
        "focus_track": None,
        "_reset": 0,
        "_store_rev": None,
        "x_units": "frames",
        "interval_min": None,
        "last_click": last,
        "rendered": None,
    }
    fig, _key = _call_with_trigger(update_lineage, "dv-lineage-view.value", mode=LINEAGE_VIEW_FULL_TREE, **common)
    widths, nodes = _lineage_figure_overlay_and_nodes(fig)
    assert 5 in widths
    assert nodes == [1, 2, 3, 4, 5, 9, 10, 11]  # a small forest is still drawn whole
    full_uirev = fig.layout.uirevision
    fig, _key = _call_with_trigger(
        update_lineage, "dv-lineage-view.value", mode=LINEAGE_VIEW_PARENT_DAUGHTERS, **common
    )
    assert 5 not in _lineage_figure_overlay_and_nodes(fig)[0]
    # Same selection, different mode: Plotly keeps a stale zoom unless uirevision changes.
    assert fig.layout.uirevision != full_uirev

    render_extra = _registered_callback('"type":"dv-panel-graph"', ".figure")
    shared = {
        "x": "timepoint",
        "y": ["volume"],
        "max_tracks": 50,
        "marker_size": 6,
        "x_units": "frames",
        "show_unselected": False,
        "unselected_opacity": 0.3,
    }
    extra_kwargs = {
        "panel": {"id": "panel-1", "type": "lineage"},
        "_graph_id": None,
        "rendered": None,
        "lineage_click": last,
        "primary_classifier": None,
    }

    def panel_in(view):
        # The panel's input store: the filter state and the shared display state.
        return {"kind": "graph", "filter": filter_data, "shared": {**shared, "lineage_view": view}}

    extra, _key, _report = render_extra(panel_in=panel_in(LINEAGE_VIEW_FULL_TREE), **extra_kwargs)
    widths, nodes = _lineage_figure_overlay_and_nodes(extra)
    assert 5 in widths  # a lineage panel renders the dendrogram, in the shared mode
    assert nodes == [1, 2, 3, 4, 5, 9, 10, 11]
    extra, _key, _report = render_extra(panel_in=panel_in(LINEAGE_VIEW_PARENT_DAUGHTERS), **extra_kwargs)
    assert 5 not in _lineage_figure_overlay_and_nodes(extra)[0]


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_export_lineage_qc_writes_diagnostics_svg_and_provenance(tmp_path):
    # §5.8: the export wires the per-instance diagnostics + a labeled SVG + the
    # classifier/reproducibility provenance into the report and writes every path.
    import json

    store = _make_store_with_lineage(tmp_path)
    assert store.volume_column() == "gpu_volume_um3"  # exercises the volume_col-truthy branch
    _app, cb = _lineage_qc_callback(store, tmp_path)

    msg, loading = cb(1, _scene_state("Position_S0"), False)  # toggle off -> proxy IoU
    assert msg.startswith("Wrote ")
    assert loading is False  # button spinner (set clientside on click) is cleared

    out = tmp_path / "lineage_qc"
    suffixes = {p.suffix for p in out.glob("lineage_qc_*")}
    assert {".json", ".md", ".csv", ".svg"} <= suffixes
    assert any(p.name.endswith("_instances.csv") for p in out.glob("*"))
    # The status text lists EVERY written path (incl. svg + instances csv).
    assert ".svg" in msg and "_instances.csv" in msg

    report = json.loads(next(out.glob("*.json")).read_text())
    assert report["tracking_config"] is not None
    assert len(report["instance_diagnostics"]) == 5  # one per (track, timepoint)
    assert report["provenance"]["classifier"]["predictions_name"] == "classifier_predictions/m1"
    assert set(report["provenance"]["reproducibility"]) == {"git", "config_hash", "bfs2_version"}
    # The single-child 100->200 link is a continuation-relabel failure mode.
    assert "continuation_relabel" in report["failure_mode_summary"]
    # All IoUs are proxy (toggle off, no dump) and the labeled tree SVG is non-empty.
    assert {d["iou_source"] for d in report["instance_diagnostics"]} == {"proxy"}
    assert next(out.glob("*.svg")).read_text().startswith("<svg")


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_export_lineage_qc_noclf_when_no_predictions(tmp_path):
    # §5.8: with no classifier predictions the export still produces a valid report
    # whose filename carries the `noclf` token (graceful no-predictions behavior).
    import json

    store = _make_store_with_lineage(tmp_path, with_predictions=False)
    _app, cb = _lineage_qc_callback(store, tmp_path)

    msg, _ = cb(1, _scene_state("Position_S0"), False)
    assert msg.startswith("Wrote ")
    json_path = next((tmp_path / "lineage_qc").glob("*.json"))
    assert "_noclf_" in json_path.name
    report = json.loads(json_path.read_text())
    assert report["provenance"]["classifier"]["predictions_name"] is None
    # Diagnostics still computed (just without predicted_class / confidence).
    assert len(report["instance_diagnostics"]) == 5


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_export_lineage_qc_graceful_without_volume_column(tmp_path):
    # §5.8: with no µm³ volume column the volume_col guard skips the first/last/
    # conservation queries, but the export still succeeds with empty violations.
    import json

    store = _make_store_with_lineage(tmp_path, with_volume=False)
    assert store.volume_column() is None  # exercises the volume_col-falsy branch
    _app, cb = _lineage_qc_callback(store, tmp_path)

    msg, _ = cb(1, _scene_state("Position_S0"), False)
    assert msg.startswith("Wrote ")
    report = json.loads(next((tmp_path / "lineage_qc").glob("*.json")).read_text())
    assert report["conservation_violations"] == []
    assert len(report["instance_diagnostics"]) == 5


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_export_lineage_qc_no_project_root(tmp_path):
    # §5.8: with no open project the callback returns a prompt, writing nothing.
    store = _make_store_with_lineage(tmp_path)
    build_dash_app(store, DashboardConfig(project_root="", session_id="s"))
    cb = _lineage_qc_export_callback()
    assert cb(1, _scene_state("Position_S0"), False) == ("Open a project first.", False)


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_export_lineage_qc_true_iou_toggle_falls_back_to_proxy(tmp_path):
    # §5.8: flipping the True-IoU toggle on builds the mask-IoU factory; with no
    # *_tracked.tif masks on disk it returns None per instance, so the export still
    # succeeds via the proxy IoU (the toggle never breaks the export).
    import json

    store = _make_store_with_lineage(tmp_path)
    _app, cb = _lineage_qc_callback(store, tmp_path)

    msg, _ = cb(1, _scene_state("Position_S0"), True)  # toggle ON
    assert msg.startswith("Wrote ")
    report = json.loads(next((tmp_path / "lineage_qc").glob("*.json")).read_text())
    assert {d["iou_source"] for d in report["instance_diagnostics"]} == {"proxy"}


# --- Debug-mode toggle / verbose logging helpers -----------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "value,expected",
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("False", False),
        ("no", False),
        ("off", False),
        ("  off  ", False),
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("on", True),
    ],
)
def test_debug_env_enabled_parses_truthiness(value, expected):
    """debug_env_enabled treats unset/falsey spellings as False, everything else True."""
    assert debug_env_enabled(value) is expected


@pytest.mark.unit
def test_set_dv_verbose_on_off_toggles_flag_and_level():
    """set_dv_verbose flips dv_verbose() and the root logger level (DEBUG/INFO)."""
    root = logging.getLogger()
    saved = root.level
    try:
        set_dv_verbose(True)
        assert dv_verbose() is True
        assert root.level == logging.DEBUG

        set_dv_verbose(False)
        assert dv_verbose() is False
        assert root.level == logging.INFO
    finally:
        set_dv_verbose(False)
        root.setLevel(saved)


@pytest.mark.unit
def test_set_dv_verbose_keeps_werkzeug_quiet():
    """Verbose mode must NOT un-silence the werkzeug per-request access log."""
    try:
        set_dv_verbose(True)
        assert logging.getLogger("werkzeug").level == logging.ERROR
    finally:
        set_dv_verbose(False)


@pytest.mark.unit
def test_dv_verbose_reads_env_seed():
    """The module verbose flag is seeded from BFS_DV_DEBUG at import time.

    Imported in a fresh subprocess so the seed is evaluated against the env we
    set (reloading the heavy app module in-process would break sibling tests
    that hold references to its objects).
    """
    import os
    import subprocess
    import sys

    code = "import bfs2.ui.dashboard.context as a; print(a.dv_verbose())"
    env = {**os.environ, "BFS_DV_DEBUG": "1"}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "True"

    env_off = {**os.environ, "BFS_DV_DEBUG": "0"}
    out_off = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env_off, check=True)
    assert out_off.stdout.strip() == "False"


# --- launch.py debug wiring (pure helpers) -----------------------------------


@pytest.mark.unit
def test_parse_args_debug_flag_defaults_false_and_sets_true():
    base = ["--project-root", "/tmp/p", "--session-id", "s"]
    assert parse_args(base).debug is False
    assert parse_args([*base, "--debug"]).debug is True


@pytest.mark.unit
def test_resolve_debug_from_arg_or_env():
    args_on = parse_args(["--project-root", "/tmp/p", "--session-id", "s", "--debug"])
    args_off = parse_args(["--project-root", "/tmp/p", "--session-id", "s"])
    assert resolve_debug(args_on, env={}) is True
    assert resolve_debug(args_off, env={}) is False
    assert resolve_debug(args_off, env={"BFS_DV_DEBUG": "1"}) is True
    assert resolve_debug(args_off, env={"BFS_DV_DEBUG": "0"}) is False


@pytest.mark.unit
def test_resolve_log_dir_under_project_root():
    cfg = DashboardConfig(project_root="/tmp/proj", session_id="s")
    assert resolve_log_dir(cfg) == Path("/tmp/proj") / "logs"


@pytest.mark.unit
def test_debug_sentinel_path_under_project_root():
    assert debug_sentinel_path("/tmp/proj") == Path("/tmp/proj") / ".dv_debug"


@pytest.fixture
def react_versions(monkeypatch):
    """Stub Dash's React selector so no test changes the process-wide bundle."""
    renderer = pytest.importorskip("dash._dash_renderer")
    calls: list[str] = []
    monkeypatch.delenv("REACT_VERSION", raising=False)
    monkeypatch.setattr(renderer, "_available_react_versions", {"18.3.1", "19.0.1", "19.2.4", "18.2.0"})
    monkeypatch.setattr(renderer, "_set_react_version", calls.append)
    return renderer, calls


@pytest.mark.unit
def test_select_react_for_dmc_dmc2_keeps_dash_default(react_versions):
    _, calls = react_versions
    assert select_react_for_dmc("2.8.1") is None
    assert calls == []


@pytest.mark.unit
def test_select_react_for_dmc_dmc3_switches_to_newest_react19(react_versions):
    _, calls = react_versions
    assert select_react_for_dmc("3.0.0") == "19.2.4"
    assert calls == ["19.2.4"]


@pytest.mark.unit
def test_select_react_for_dmc_respects_react_version_env(react_versions, monkeypatch):
    _, calls = react_versions
    monkeypatch.setenv("REACT_VERSION", "19.2.4")
    assert select_react_for_dmc("3.0.0") is None
    assert calls == []


@pytest.mark.unit
def test_select_react_for_dmc_dash_without_react19_raises(react_versions, monkeypatch):
    renderer, _ = react_versions
    monkeypatch.setattr(renderer, "_available_react_versions", {"18.3.1", "18.2.0"})
    with pytest.raises(RuntimeError, match="needs React 19"):
        select_react_for_dmc("3.0.0")


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_DASH, reason="dash/dmc/ag-grid not installed (analytics extra)")
def test_build_dash_app_selects_react19_for_dmc3(tmp_path, react_versions, monkeypatch):
    import dash_mantine_components as dmc

    _, calls = react_versions
    monkeypatch.setattr(dmc, "__version__", "3.0.0")
    build_dash_app(_make_untracked_store(tmp_path), DashboardConfig(project_root=str(tmp_path), session_id="s"))
    assert calls == ["19.2.4"]
