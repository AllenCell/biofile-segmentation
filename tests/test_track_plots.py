"""Unit tests for Data Viewer Plotly builders (bfs2.analytics.track_plots)."""

from __future__ import annotations

from math import ceil

import pandas as pd
import plotly.graph_objects as go
import pytest

from bfs2.analytics.track_plots import (
    CHART_TYPES,
    ChartSpec,
    add_fit_overlay,
    bin_series,
    build_figure,
    build_scatter3d,
    compute_bin_edges,
    figure_to_html,
    pick_default_y,
    selection_to_track_ids,
    short_axis_label,
)


def _ts_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "track_id": [100, 100, 200, 200],
            "timepoint": [0, 1, 0, 1],
            "volume": [10.0, 11.0, 20.0, 21.0],
            "predicted_class": ["G1", "S", "G1", "M"],
        }
    )


def _proportions_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x": [0, 0, 1, 1],
            "category": ["G1", "S", "G1", "M"],
            "count": [1, 1, 1, 1],
            "fraction": [0.5, 0.5, 0.5, 0.5],
        }
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "chart_type", ["scatter", "line", "line+markers", "trellis", "histogram", "box", "violin", "bar"]
)
def test_build_figure_returns_figure(chart_type):
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", color_by="predicted_class")
    fig = build_figure(_ts_df(), spec)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1


@pytest.mark.unit
def test_build_stacked_area():
    spec = ChartSpec(chart_type="stacked_area", x="timepoint", color_by="predicted_class")
    fig = build_figure(_proportions_df(), spec)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1


@pytest.mark.unit
def test_all_chart_types_dispatch():
    for ct in CHART_TYPES:
        df = _proportions_df() if ct == "stacked_area" else _ts_df()
        fig = build_figure(df, ChartSpec(chart_type=ct, y="volume", color_by="predicted_class"))
        assert isinstance(fig, go.Figure)


@pytest.mark.unit
def test_scatter_carries_track_customdata():
    fig = build_figure(_ts_df(), ChartSpec(chart_type="scatter", y="volume"))
    has_customdata = any(getattr(tr, "customdata", None) is not None for tr in fig.data)
    assert has_customdata


@pytest.mark.unit
def test_line_trace_per_track_grouping():
    # Color by class but group lines by track -> with 2 classes we get >=1 traces.
    fig = build_figure(_ts_df(), ChartSpec(chart_type="line", y="volume", color_by="predicted_class"))
    assert len(fig.data) >= 1


@pytest.mark.unit
def test_stable_color_map_applied():
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    fig = build_figure(
        _ts_df(), ChartSpec(chart_type="scatter", y="volume", color_by="predicted_class", color_map=cmap)
    )
    # Class is conveyed by per-point marker color (a list) drawn from the stable
    # map. Legend-proxy traces carry a scalar string color, so restrict to the
    # per-point data traces (list-typed marker.color).
    colors = {c for tr in fig.data if isinstance(tr.marker.color, (list, tuple)) for c in tr.marker.color}
    assert colors.issubset(set(cmap.values()))


@pytest.mark.unit
def test_trellis_caps_facets():
    df = pd.DataFrame(
        {
            "track_id": [i for i in range(30) for _ in range(2)],
            "timepoint": [0, 1] * 30,
            "volume": [float(i) for i in range(60)],
        }
    )
    fig = build_figure(df, ChartSpec(chart_type="trellis", y="volume", max_facets=5))
    assert isinstance(fig, go.Figure)


@pytest.mark.unit
def test_unknown_chart_type_raises():
    with pytest.raises(ValueError, match="Unknown chart_type"):
        build_figure(_ts_df(), ChartSpec(chart_type="pie", y="volume"))


@pytest.mark.unit
def test_empty_df_returns_placeholder():
    fig = build_figure(
        pd.DataFrame(columns=["track_id", "timepoint", "volume"]), ChartSpec(chart_type="line", y="volume")
    )
    assert isinstance(fig, go.Figure)


@pytest.mark.unit
def test_figure_to_html_nonempty():
    html = figure_to_html(build_figure(_ts_df(), ChartSpec(chart_type="line", y="volume")))
    assert "plotly" in html.lower()
    assert len(html) > 100


@pytest.mark.unit
def test_selection_to_track_ids_parses_points():
    payload = {"points": [{"customdata": [100]}, {"customdata": [200]}, {"customdata": [100]}]}
    assert selection_to_track_ids(payload) == [100, 200]


@pytest.mark.unit
def test_selection_to_track_ids_handles_empty():
    assert selection_to_track_ids(None) == []
    assert selection_to_track_ids({"points": []}) == []
    assert selection_to_track_ids({"points": [{"x": 1}]}) == []


# --- Multi-feature support -------------------------------------------------


@pytest.mark.unit
def test_multi_y_line_yields_more_than_one_trace():
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", y_extra=("intensity",))
    df = _ts_df().assign(intensity=[1.0, 2.0, 3.0, 4.0])
    fig = build_figure(df, spec)
    assert len(fig.data) > 1


@pytest.mark.unit
def test_multi_y_scatter_yields_more_than_one_trace():
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", y_extra=("intensity",))
    df = _ts_df().assign(intensity=[1.0, 2.0, 3.0, 4.0])
    fig = build_figure(df, spec)
    # One trace per Y feature.
    assert len(fig.data) == 2


@pytest.mark.unit
def test_dual_axis_adds_secondary_y_axis():
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", y_extra=("intensity",), dual_axis=True)
    df = _ts_df().assign(intensity=[1.0, 2.0, 3.0, 4.0])
    fig = build_figure(df, spec)
    assert fig.layout.yaxis2 is not None
    assert fig.layout.yaxis2.overlaying == "y"
    assert fig.layout.yaxis2.side == "right"
    # The second feature's trace lives on the secondary axis.
    assert any(getattr(tr, "yaxis", None) == "y2" for tr in fig.data)


@pytest.mark.unit
def test_single_y_line_unchanged_one_trace_per_track():
    # Two tracks, single Y, no color -> one continuous trace per track.
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    assert len(fig.data) == 2


@pytest.mark.unit
def test_single_y_scatter_unchanged_single_trace():
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    assert len(fig.data) == 1


@pytest.mark.unit
def test_empty_df_returns_themed_empty_figure():
    df = pd.DataFrame(columns=["track_id", "timepoint", "volume"])
    fig = build_figure(df, ChartSpec(chart_type="line", y="volume", y_extra=("intensity",)))
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 0
    assert fig.layout.template.layout.paper_bgcolor is not None
    assert fig.layout.paper_bgcolor == "#0f1117"


# --- Class-change line regression ------------------------------------------


def _class_change_df() -> pd.DataFrame:
    """A single track whose class changes mid-track over 4 timepoints."""
    return pd.DataFrame(
        {
            "track_id": [7, 7, 7, 7],
            "timepoint": [0, 1, 2, 3],
            "volume": [10.0, 11.0, 12.0, 13.0],
            "predicted_class": ["G1", "G1", "S", "S"],
        }
    )


@pytest.mark.unit
def test_class_change_single_track_one_continuous_trace():
    # A track that changes class must NOT shatter into multiple line traces.
    cmap = {"G1": "#ff0000", "S": "#00ff00"}
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_class_change_df(), spec)
    line_traces = [tr for tr in fig.data if "lines" in (tr.mode or "")]
    # Exactly one path for the one track (no disconnected jumping segments).
    assert len(line_traces) == 1


@pytest.mark.unit
def test_class_change_line_x_is_monotonic_non_decreasing():
    # Each line trace's x must be ordered (never connect points out of timepoint order).
    cmap = {"G1": "#ff0000", "S": "#00ff00"}
    spec = ChartSpec(chart_type="line+markers", x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    # Deliberately shuffle rows so a naive builder would connect out of order.
    df = _class_change_df().iloc[[2, 0, 3, 1]].reset_index(drop=True)
    fig = build_figure(df, spec)
    for tr in fig.data:
        xs = list(tr.x)
        assert xs == sorted(xs), f"trace x not monotonic non-decreasing: {xs}"


def _two_tracks_both_change_class_df() -> pd.DataFrame:
    """Two tracks that BOTH change class mid-track over 4 timepoints each."""
    return pd.DataFrame(
        {
            "track_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "timepoint": [0, 1, 2, 3, 0, 1, 2, 3],
            "volume": [10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0],
            "predicted_class": ["G1", "G1", "S", "S", "G1", "S", "S", "M"],
        }
    )


@pytest.mark.unit
def test_line_two_tracks_both_change_class_one_trace_each():
    # BUG 2 regression: two tracks, both change class mid-track. Even with color_by
    # set, each track is ONE continuous trace (no class-splitting) -> 2 line traces.
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_two_tracks_both_change_class_df(), spec)
    line_traces = [tr for tr in fig.data if "lines" in (tr.mode or "")]
    assert len(line_traces) == 2
    # Each trace's x is monotonic non-decreasing (never connect out of timepoint order).
    for tr in line_traces:
        xs = list(tr.x)
        assert xs == sorted(xs), f"trace x not monotonic non-decreasing: {xs}"


# --- Trellis per-track line regression -------------------------------------


@pytest.mark.unit
def test_trellis_class_change_single_track_one_line_trace():
    # A track that changes class must NOT shatter into one line per class in its facet.
    cmap = {"G1": "#ff0000", "S": "#00ff00"}
    spec = ChartSpec(chart_type="trellis", x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_class_change_df(), spec)
    line_traces = [tr for tr in fig.data if "lines" in (tr.mode or "")]
    assert len(line_traces) == 1


@pytest.mark.unit
def test_trellis_facet_x_is_monotonic_non_decreasing():
    # Each facet trace's x must be ordered even when rows arrive shuffled.
    cmap = {"G1": "#ff0000", "S": "#00ff00"}
    spec = ChartSpec(chart_type="trellis", x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    df = _class_change_df().iloc[[3, 1, 2, 0]].reset_index(drop=True)
    fig = build_figure(df, spec)
    for tr in fig.data:
        xs = list(tr.x)
        assert xs == sorted(xs), f"trace x not monotonic non-decreasing: {xs}"


@pytest.mark.unit
def test_trellis_caps_at_max_facets():
    # 30 tracks but max_facets=5 -> at most 5 facet groups' worth of traces.
    df = pd.DataFrame(
        {
            "track_id": [i for i in range(30) for _ in range(2)],
            "timepoint": [0, 1] * 30,
            "volume": [float(i) for i in range(60)],
        }
    )
    fig = build_figure(df, ChartSpec(chart_type="trellis", y="volume", max_facets=5))
    # One trace per kept track (faceting by track_col), capped at 5.
    assert len(fig.data) == 5


@pytest.mark.unit
def test_trellis_carries_track_customdata():
    fig = build_figure(_ts_df(), ChartSpec(chart_type="trellis", y="volume"))
    has_customdata = any(getattr(tr, "customdata", None) is not None for tr in fig.data)
    assert has_customdata


@pytest.mark.unit
def test_trellis_nullable_facet_drops_no_non_nan_rows():
    # Faceting by a NULLABLE column (predicted_class is NULL for objects with no
    # prediction via LEFT JOIN). NaN facet values must NOT silently drop rows nor
    # allocate an empty NaN facet trace.
    df = pd.DataFrame(
        {
            "track_id": [1, 1, 2, 2, 3, 3],
            "timepoint": [0, 1, 0, 1, 0, 1],
            "volume": [10.0, 11.0, 20.0, 21.0, 30.0, 31.0],
            # Track 3 has no prediction -> NULL/NaN class (the LEFT-JOIN case).
            "predicted_class": ["G1", "G1", "S", "S", None, None],
        }
    )
    spec = ChartSpec(chart_type="trellis", x="timepoint", y="volume", facet_by="predicted_class")
    fig = build_figure(df, spec)

    # No empty NaN facet trace: every trace carries at least one point.
    assert all(len(tr.x) > 0 for tr in fig.data)
    # No subplot title references a NaN facet.
    titles = [a.text for a in fig.layout.annotations if a.text]
    assert not any("nan" in (t or "").lower() for t in titles)
    # The two non-NaN facets (G1, S) together plot all 4 of their input rows;
    # the 2 NaN-class rows are excluded (no facet matches them), losing zero
    # NON-NaN rows.
    non_nan_rows = int(df["predicted_class"].notna().sum())
    plotted = sum(len(tr.x) for tr in fig.data)
    assert plotted == non_nan_rows == 4


@pytest.mark.unit
def test_class_change_conveyed_via_marker_color():
    # Class is conveyed by per-point marker color, not by splitting the path.
    cmap = {"G1": "#ff0000", "S": "#00ff00"}
    spec = ChartSpec(chart_type="line+markers", x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_class_change_df(), spec)
    # Per-point colors live on the data traces (list-typed marker.color); legend
    # proxies carry a scalar string color and are excluded here.
    colors = [c for tr in fig.data if isinstance(tr.marker.color, (list, tuple)) for c in tr.marker.color]
    assert set(colors) == {"#ff0000", "#00ff00"}


@pytest.mark.unit
def test_empty_y_returns_select_message():
    # Removing every Y chip (y="") must not crash with KeyError '' — show a hint.
    fig = build_figure(_ts_df(), ChartSpec(chart_type="line", x="timepoint", y=""))
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 0
    assert any("Select a Y feature" in (a.text or "") for a in fig.layout.annotations)


@pytest.mark.unit
def test_multi_y_line_one_legend_entry_per_feature():
    # 2 tracks x 2 features = 4 traces, but only one legend entry per feature.
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", y_extra=("intensity",))
    df = _ts_df().assign(intensity=[1.0, 2.0, 3.0, 4.0])
    fig = build_figure(df, spec)
    shown = [tr for tr in fig.data if getattr(tr, "showlegend", False)]
    assert len(shown) == 2
    assert {tr.name for tr in shown} == {"volume", "intensity"}


@pytest.mark.unit
def test_plain_line_class_color_enables_markers():
    # "color by class" must be visible on a plain line chart (markers turned on).
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_ts_df(), spec)
    assert all("markers" in (tr.mode or "") for tr in fig.data)


# --- FIX 1: class color legend proxies -------------------------------------


def _legend_proxies(fig):
    """Legend-proxy traces: marker-only, showlegend True, scalar-string color."""
    return [tr for tr in fig.data if getattr(tr, "showlegend", False) and isinstance(tr.marker.color, str)]


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["line", "line+markers", "scatter", "trellis"])
def test_class_colored_adds_one_legend_entry_per_class(chart_type):
    # Per-point marker color emits no native legend; one proxy per present class.
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_ts_df(), spec)
    proxies = _legend_proxies(fig)
    assert all(tr.showlegend for tr in proxies)
    # Classes present in _ts_df: G1, S, M (all three).
    assert {tr.name for tr in proxies} == {"G1", "S", "M"}
    # Proxy marker colors come straight from the stable map.
    assert {tr.marker.color for tr in proxies} == set(cmap.values())


@pytest.mark.unit
def test_class_legend_only_classes_present():
    # A class absent from the data gets no proxy even if it's in the color map.
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff", "G2": "#abcdef"}
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_ts_df(), spec)
    assert {tr.name for tr in _legend_proxies(fig)} == {"G1", "S", "M"}


@pytest.mark.unit
def test_class_legend_title_is_class_column():
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.legend.title.text == "predicted_class"


@pytest.mark.unit
def test_class_colored_data_traces_keep_per_point_colors():
    # Legend proxies must not replace per-point coloring on the data traces.
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type="line+markers", x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_ts_df(), spec)
    data_colors = [c for tr in fig.data if isinstance(tr.marker.color, (list, tuple)) for c in tr.marker.color]
    assert set(data_colors).issubset(set(cmap.values()))
    assert len(data_colors) == 4  # one color per data point


@pytest.mark.unit
def test_multi_y_mode_adds_no_class_proxies():
    # Multi-Y feature mode keeps the feature legend; no class proxies are added.
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(
        chart_type="line",
        x="timepoint",
        y="volume",
        y_extra=("intensity",),
        color_by="predicted_class",
        color_map=cmap,
    )
    df = _ts_df().assign(intensity=[1.0, 2.0, 3.0, 4.0])
    fig = build_figure(df, spec)
    # No scalar-string-color proxy traces; legend labels features instead.
    assert _legend_proxies(fig) == []
    shown = [tr for tr in fig.data if getattr(tr, "showlegend", False)]
    assert {tr.name for tr in shown} == {"volume", "intensity"}


@pytest.mark.unit
def test_no_color_map_adds_no_proxies():
    # color_by set but no color_map -> no per-point coloring, no proxies.
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", color_by="predicted_class")
    fig = build_figure(_ts_df(), spec)
    assert _legend_proxies(fig) == []


# --- FIX 2: adjustable marker size -----------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["scatter", "line", "line+markers", "trellis"])
def test_marker_size_flows_to_data_traces(chart_type):
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", marker_size=14)
    fig = build_figure(_ts_df(), spec)
    data = [tr for tr in fig.data if getattr(tr, "customdata", None) is not None]
    assert data, "expected at least one data trace"
    assert all(tr.marker.size == 14 for tr in data)


@pytest.mark.unit
def test_marker_size_default_is_six():
    fig = build_figure(_ts_df(), ChartSpec(chart_type="scatter", x="timepoint", y="volume"))
    assert all(tr.marker.size == 6 for tr in fig.data)


@pytest.mark.unit
def test_legend_proxy_marker_size_is_fixed():
    # Proxy markers keep their own visible size regardless of spec.marker_size.
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(
        chart_type="scatter",
        x="timepoint",
        y="volume",
        color_by="predicted_class",
        color_map=cmap,
        marker_size=2,
    )
    fig = build_figure(_ts_df(), spec)
    assert all(tr.marker.size == 10 for tr in _legend_proxies(fig))


# --- FIX 3: rich customdata + hovertemplate --------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["scatter", "line", "line+markers", "trellis"])
def test_customdata_rows_carry_track_time_class_y(chart_type):
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_ts_df(), spec)
    data = [tr for tr in fig.data if getattr(tr, "customdata", None) is not None]
    assert data
    for tr in data:
        for row in tr.customdata:
            assert len(row) == 4  # [track_id, timepoint, class, y]
    # Track 100 at t=0: G1, volume 10.0 must appear as a customdata row.
    rows = [tuple(r) for tr in data for r in tr.customdata]
    assert (100, 0, "G1", 10.0) in rows


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["scatter", "line", "trellis"])
def test_customdata_carries_scene_and_object(chart_type):
    # P1-13: a frame with object ids puts each point's scene and object id after the Y
    # value, so a box/lasso maps back to (scene, timepoint, object_id) keys.
    from bfs2.analytics.track_plots import CUSTOMDATA_OBJECT_SLOT, CUSTOMDATA_SCENE_SLOT

    df = _ts_df().assign(scene_key=["S0", "S0", "S1", "S1"], object_id=[1, 2, 3, 4])
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", color_by="predicted_class")
    fig = build_figure(df, spec)
    rows = [tuple(r) for tr in fig.data if tr.customdata is not None for r in tr.customdata]
    assert (CUSTOMDATA_SCENE_SLOT, CUSTOMDATA_OBJECT_SLOT) == (4, 5)
    assert (200, 1, "M", 21.0, "S1", 4) in rows and all(len(r) == 6 for r in rows)
    # Without a scene column the slot is None (the dashboard fills in the view's scene).
    fig = build_figure(df.drop(columns="scene_key"), spec)
    rows = [tuple(r) for tr in fig.data if tr.customdata is not None for r in tr.customdata]
    assert (100, 0, "G1", 10.0, None, 1) in rows
    # A comparison's frame carries dataset_id: the slot names the project's scene.
    fig = build_figure(df.assign(dataset_id=["L3", "L3", "L25", "L25"]), spec)
    rows = [tuple(r) for tr in fig.data if tr.customdata is not None for r in tr.customdata]
    assert (200, 1, "M", 21.0, "L25::S1", 4) in rows


@pytest.mark.unit
def test_point_scenes_is_composite_only_with_a_dataset_column():
    from bfs2.analytics.track_plots import point_scenes

    df = pd.DataFrame({"scene_key": ["S0", None, "S2"], "dataset_id": ["L3", "L3", None]}, dtype=object)
    assert point_scenes(df) == ["L3::S0", None, "S2"]
    assert point_scenes(df.drop(columns="dataset_id")) == ["S0", None, "S2"]
    assert point_scenes(df.drop(columns="scene_key")) == [None, None, None]
    # A missing value of a pandas string column stays missing (NaN), never "L3::nan".
    composite = point_scenes(pd.DataFrame({"scene_key": ["S0", None], "dataset_id": ["L3", "L3"]}))
    assert composite[0] == "L3::S0" and pd.isna(composite[1])


@pytest.mark.unit
def test_scatter3d_object_rows_carry_their_key_for_a_napari_double_click():
    # Per-object centroids (untracked data, no track_id) had no customdata, so a 3-D
    # double-click could not focus napari on the object's label.
    from bfs2.analytics.track_plots import CUSTOMDATA_OBJECT_SLOT, CUSTOMDATA_SCENE_SLOT

    df = pd.DataFrame(
        {
            "scene_key": ["S0", "S1"],
            "object_id": [11, 12],
            "timepoint": [0, 0],
            "centroid_x": [1.0, 2.0],
            "centroid_y": [3.0, 4.0],
            "centroid_z": [5.0, 6.0],
            "dataset_id": ["L3", "L25"],
        }
    )
    fig = build_scatter3d(df, ChartSpec(chart_type="scatter3d"))
    (trace,) = [tr for tr in fig.data if tr.customdata is not None]
    rows = [list(r) for r in trace.customdata]
    assert [(r[CUSTOMDATA_SCENE_SLOT], r[1], r[CUSTOMDATA_OBJECT_SLOT]) for r in rows] == [
        ("L3::S0", 0, 11),
        ("L25::S1", 0, 12),
    ]
    assert rows[0][0] is None and trace.hovertemplate.startswith("Object %{customdata[5]}")
    # A tracked frame keeps [track_id, timepoint] and the track hovertemplate.
    tracked = build_scatter3d(_centroids_df(), ChartSpec(chart_type="scatter3d"))
    assert all(len(r) == 1 for tr in tracked.data if tr.customdata is not None for r in tr.customdata)


@pytest.mark.unit
def test_customdata_track_id_at_index_zero_for_selection():
    # selection_to_track_ids reads customdata[0] -> must be the track id.
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", color_by="predicted_class")
    fig = build_figure(_ts_df(), spec)
    tr = next(t for t in fig.data if getattr(t, "customdata", None) is not None)
    points = [{"customdata": list(row)} for row in tr.customdata]
    assert selection_to_track_ids({"points": points}) == [100, 200]


@pytest.mark.unit
def test_customdata_class_none_when_no_color_by():
    # No color_by column -> class slot is None but track/time/y still present.
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    tr = next(t for t in fig.data if getattr(t, "customdata", None) is not None)
    for row in tr.customdata:
        assert len(row) == 4
        assert row[2] is None  # class slot
    assert {row[0] for row in tr.customdata} == {100, 200}


@pytest.mark.unit
def test_data_traces_set_hovertemplate():
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", color_by="predicted_class")
    fig = build_figure(_ts_df(), spec)
    data = [tr for tr in fig.data if getattr(tr, "customdata", None) is not None]
    assert data
    assert all("customdata[0]" in (tr.hovertemplate or "") for tr in data)


def _nan_class_df() -> pd.DataFrame:
    # One object has a NULL predicted_class (the predictions LEFT-JOIN case).
    return pd.DataFrame(
        {
            "track_id": [100, 100, 200, 200],
            "timepoint": [0, 1, 0, 1],
            "volume": [10.0, 11.0, 20.0, 21.0],
            "predicted_class": ["G1", None, "G1", "M"],
        }
    )


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["scatter", "line", "line+markers", "trellis"])
def test_class_color_with_nan_does_not_crash_and_has_no_none_colors(chart_type):
    # H1: an unmapped/NaN class value must not put None into a marker color list
    # (Plotly rejects None and the whole chart errors).
    cmap = {"G1": "#ff0000", "M": "#00ff00"}  # deliberately omits the NaN/None class
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_nan_class_df(), spec)  # must not raise
    for tr in fig.data:
        color = getattr(getattr(tr, "marker", None), "color", None)
        if isinstance(color, (list, tuple)):
            assert all(c is not None for c in color)


@pytest.mark.unit
def test_color_by_arbitrary_categorical_does_not_crash():
    # H2: coloring by a categorical whose values aren't in the (predicted_class)
    # color map must still render (fallback color), not raise.
    df = _ts_df().assign(phase=["a", "b", "a", "c"])
    cmap = {"G1": "#ff0000"}  # a predicted_class map, wrong column on purpose
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", color_by="phase", color_map=cmap)
    fig = build_figure(df, spec)
    assert isinstance(fig, go.Figure)


@pytest.mark.unit
def test_customdata_timepoint_slot_is_timepoint_not_x():
    # M1: with a non-timepoint X axis, the customdata timepoint slot must still be
    # the real timepoint column, not the X value.
    spec = ChartSpec(chart_type="scatter", x="volume", y="volume")
    fig = build_figure(_ts_df(), spec)
    tr = next(t for t in fig.data if getattr(t, "customdata", None) is not None)
    times = sorted(row[1] for row in tr.customdata)
    assert times == [0, 0, 1, 1]  # timepoints, not volume values


# --- F9: trellis must connect lines only within the SAME track -------------


def _two_tracks_one_class_facet_df() -> pd.DataFrame:
    """Two tracks that share ONE class, so they land in the SAME facet when
    faceting by predicted_class. Rows are interleaved across tracks so a naive
    builder would draw one zig-zag line connecting points of BOTH tracks."""
    return pd.DataFrame(
        {
            "track_id": [1, 2, 1, 2, 1, 2],
            "timepoint": [0, 0, 1, 1, 2, 2],
            "volume": [10.0, 20.0, 11.0, 21.0, 12.0, 22.0],
            "predicted_class": ["G1", "G1", "G1", "G1", "G1", "G1"],
        }
    )


@pytest.mark.unit
def test_trellis_facet_by_class_one_line_per_track_no_cross_track():
    # F9 regression: faceting by predicted_class puts 2 tracks in one class facet.
    # Each track must be ONE continuous x-sorted line; NO line connects across
    # different tracks (no cross-track segment).
    spec = ChartSpec(chart_type="trellis", x="timepoint", y="volume", facet_by="predicted_class")
    fig = build_figure(_two_tracks_one_class_facet_df(), spec)
    line_traces = [tr for tr in fig.data if "lines" in (tr.mode or "")]
    # One line per track within the single G1 facet -> exactly 2 traces.
    assert len(line_traces) == 2
    # Each trace is one single track's points (a track's volumes never mix with
    # the other track's), and x is monotonic non-decreasing (no out-of-order /
    # cross-track segment).
    track1_vols = {10.0, 11.0, 12.0}
    track2_vols = {20.0, 21.0, 22.0}
    for tr in line_traces:
        xs = list(tr.x)
        assert xs == sorted(xs), f"trace x not monotonic non-decreasing: {xs}"
        ys = set(tr.y)
        assert ys == track1_vols or ys == track2_vols, f"cross-track mixing: {ys}"


@pytest.mark.unit
def test_trellis_facet_by_class_with_color_still_per_track():
    # Same as above but with class coloring active (markers on); still 2 traces.
    cmap = {"G1": "#ff0000"}
    spec = ChartSpec(
        chart_type="trellis",
        x="timepoint",
        y="volume",
        facet_by="predicted_class",
        color_by="predicted_class",
        color_map=cmap,
    )
    fig = build_figure(_two_tracks_one_class_facet_df(), spec)
    line_traces = [tr for tr in fig.data if "lines" in (tr.mode or "")]
    assert len(line_traces) == 2


# --- F4: pick_default_y ----------------------------------------------------


@pytest.mark.unit
def test_pick_default_y_prefers_gpu_volume_um3_substring():
    cols = ["timepoint", "mean_intensity", "gpu_volume_um3_C1_nuclei_FixedOffsetCorrected_Denoised_Crop", "area"]
    assert pick_default_y(cols) == "gpu_volume_um3_C1_nuclei_FixedOffsetCorrected_Denoised_Crop"


@pytest.mark.unit
def test_pick_default_y_case_insensitive():
    cols = ["area", "GPU_Volume_UM3_something"]
    assert pick_default_y(cols) == "GPU_Volume_UM3_something"


@pytest.mark.unit
def test_pick_default_y_falls_back_to_first_numeric():
    cols = ["area", "mean_intensity"]
    assert pick_default_y(cols) == "area"


@pytest.mark.unit
def test_pick_default_y_empty_returns_empty_string():
    assert pick_default_y([]) == ""
    assert pick_default_y(None) == ""


# --- F6: build_scatter3d ---------------------------------------------------


def _centroids_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "track_id": [1, 2, 3],
            "centroid_x": [0.0, 1.0, 2.0],
            "centroid_y": [0.0, 1.0, 2.0],
            "centroid_z": [0.0, 1.0, 2.0],
            "predicted_class": ["G1", "S", "M"],
        }
    )


def _unselected_df(n: int = 5) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "track_id": list(range(100, 100 + n)),
            "centroid_x": [float(i) for i in range(n)],
            "centroid_y": [float(i) for i in range(n)],
            "centroid_z": [float(i) for i in range(n)],
        }
    )


@pytest.mark.unit
def test_scatter3d_unselected_overlay_present_and_behind():
    import plotly.graph_objects as pgo

    spec = ChartSpec(chart_type="scatter3d", unselected_df=_unselected_df(), unselected_opacity=0.25)
    fig = build_scatter3d(_centroids_df(), spec)
    grey = [tr for tr in fig.data if isinstance(tr, pgo.Scatter3d) and tr.name == "unselected"]
    assert len(grey) == 1
    g = grey[0]
    assert g.marker.color == "lightgrey"
    assert abs(float(g.opacity) - 0.25) < 1e-9
    assert g.customdata is None  # non-selectable: a grey dot never maps to a track
    assert g.showlegend is False
    # Drawn FIRST so it renders behind the colored selection trace.
    assert fig.data[0].name == "unselected"


@pytest.mark.unit
def test_scatter3d_no_overlay_when_unselected_df_none():
    import plotly.graph_objects as pgo

    fig = build_scatter3d(_centroids_df(), ChartSpec(chart_type="scatter3d"))
    assert not any(isinstance(tr, pgo.Scatter3d) and tr.name == "unselected" for tr in fig.data)


@pytest.mark.unit
def test_scatter3d_overlay_downsamples_to_cap():
    from bfs2.analytics.track_plots import _MAX_UNSELECTED_3D_POINTS

    big = _unselected_df(_MAX_UNSELECTED_3D_POINTS * 3)
    spec = ChartSpec(chart_type="scatter3d", unselected_df=big)
    fig = build_scatter3d(_centroids_df(), spec)
    grey = next(tr for tr in fig.data if tr.name == "unselected")
    assert len(grey.x) <= _MAX_UNSELECTED_3D_POINTS


@pytest.mark.unit
def test_scatter3d_track_id_legend_suppressed_above_cap():
    import plotly.graph_objects as pgo

    from bfs2.analytics.track_plots import _MAX_TRACK_LEGEND

    n = _MAX_TRACK_LEGEND + 5
    df = pd.DataFrame(
        {
            "track_id": list(range(n)),
            "centroid_x": [float(i) for i in range(n)],
            "centroid_y": [float(i) for i in range(n)],
            "centroid_z": [float(i) for i in range(n)],
        }
    )
    cmap = {str(i): "#123456" for i in range(n)}
    spec = ChartSpec(chart_type="scatter3d", color_by="track_id", color_map=cmap)
    fig = build_scatter3d(df, spec)
    # No per-track legend proxy traces (zero-data Scatter3d markers) above the cap.
    proxies = [
        tr for tr in fig.data if isinstance(tr, pgo.Scatter3d) and tr.customdata is None and tr.name != "unselected"
    ]
    assert proxies == []


@pytest.mark.unit
def test_chartspec_unselected_overlay_defaults():
    spec = ChartSpec()
    assert spec.unselected_df is None
    assert spec.unselected_opacity == 0.3


@pytest.mark.unit
def test_build_scatter3d_one_scatter3d_trace_with_track_customdata():
    import plotly.graph_objects as pgo

    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type="scatter3d", color_by="predicted_class", color_map=cmap)
    fig = build_scatter3d(_centroids_df(), spec)
    assert isinstance(fig, go.Figure)
    # Data traces carry customdata; the per-class 3D legend proxies do not.
    data_traces = [tr for tr in fig.data if isinstance(tr, pgo.Scatter3d) and tr.customdata is not None]
    assert len(data_traces) == 1
    tr = data_traces[0]
    # customdata[0] is the track id so clicks map to tracks.
    track_ids = {int(row[0]) for row in tr.customdata}
    assert track_ids == {1, 2, 3}
    # Class legend is 3D (Scatter3d proxies), never a 2D Scatter that would add a
    # cartesian axis overlapping the scene.
    assert not any(type(tr).__name__ == "Scatter" for tr in fig.data)


@pytest.mark.unit
def test_build_scatter3d_via_dispatch_in_chart_types():
    assert "scatter3d" in CHART_TYPES
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type="scatter3d", color_by="predicted_class", color_map=cmap)
    fig = build_figure(_centroids_df(), spec)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) >= 1


@pytest.mark.unit
def test_build_scatter3d_no_class_column_does_not_crash():
    # The real centroid query returns track_id + centroid x/y/z only (no
    # predicted_class). Coloring by predicted_class (the build-time default) must
    # NOT raise KeyError — the class legend is simply skipped.
    df = pd.DataFrame(
        {
            "track_id": [1, 2, 3],
            "centroid_x": [0.0, 1.0, 2.0],
            "centroid_y": [0.0, 1.0, 2.0],
            "centroid_z": [0.0, 1.0, 2.0],
        }
    )
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type="scatter3d", color_by="predicted_class", color_map=cmap)
    fig = build_figure(df, spec)  # must not raise
    assert isinstance(fig, go.Figure)


@pytest.mark.unit
def test_build_scatter3d_per_point_class_colors():
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type="scatter3d", color_by="predicted_class", color_map=cmap)
    fig = build_scatter3d(_centroids_df(), spec)
    data = [tr for tr in fig.data if isinstance(tr.marker.color, (list, tuple))]
    assert data
    colors = {c for tr in data for c in tr.marker.color}
    assert colors.issubset(set(cmap.values()))
    assert all(c is not None for c in colors)


@pytest.mark.unit
def test_build_scatter3d_missing_centroids_returns_placeholder():
    spec = ChartSpec(chart_type="scatter3d")
    fig = build_scatter3d(_ts_df(), spec)  # no centroid_z column
    assert isinstance(fig, go.Figure)
    assert any("centroid" in (a.text or "").lower() for a in fig.layout.annotations)


# --- F17: time-aware 3D playback (per-timepoint object centroids) ----------


def _timed_centroids_df() -> pd.DataFrame:
    """Per-OBJECT 3D centroids over time: 2 tracks across timepoints 0 and 1.

    Each (track_id, timepoint) is one object. The at-timepoint pathway must plot
    only the rows for the requested timepoint (one marker per object at time t).
    """
    return pd.DataFrame(
        {
            "track_id": [1, 2, 1, 2],
            "timepoint": [0, 0, 1, 1],
            "centroid_x": [0.0, 1.0, 0.5, 1.5],
            "centroid_y": [0.0, 1.0, 0.5, 1.5],
            "centroid_z": [0.0, 1.0, 0.5, 1.5],
            "predicted_class": ["G1", "S", "S", "M"],
        }
    )


@pytest.mark.unit
def test_build_scatter3d_at_timepoint_plots_only_that_timepoint():
    import plotly.graph_objects as pgo

    # anim_timepoint=1 -> only the 2 objects alive at t=1 (one marker each).
    spec = ChartSpec(chart_type="scatter3d", anim_timepoint=1)
    fig = build_scatter3d(_timed_centroids_df(), spec)
    data_traces = [tr for tr in fig.data if isinstance(tr, pgo.Scatter3d)]
    assert len(data_traces) == 1
    tr = data_traces[0]
    assert len(tr.x) == 2  # exactly the t=1 objects, not all 4 rows
    # customdata[0] is the track id (selection contract preserved).
    track_ids = {int(row[0]) for row in tr.customdata}
    assert track_ids == {1, 2}
    # The plotted coordinates are the t=1 centroids (0.5 / 1.5), not t=0 (0.0 / 1.0).
    assert set(tr.x) == {0.5, 1.5}


@pytest.mark.unit
def test_build_scatter3d_at_timepoint_zero_distinct_from_other_timepoint():
    import plotly.graph_objects as pgo

    spec = ChartSpec(chart_type="scatter3d", anim_timepoint=0)
    fig = build_scatter3d(_timed_centroids_df(), spec)
    tr = next(tr for tr in fig.data if isinstance(tr, pgo.Scatter3d))
    assert len(tr.x) == 2
    # t=0 centroids are 0.0 / 1.0 (different from the t=1 coordinates).
    assert set(tr.x) == {0.0, 1.0}


@pytest.mark.unit
def test_build_scatter3d_default_mean_mode_unchanged_plots_all_rows():
    import plotly.graph_objects as pgo

    # Default (anim_timepoint=None): the frame is plotted as-is. The per-track
    # MEAN centroids df (one row per track) yields one marker per track.
    spec = ChartSpec(chart_type="scatter3d")
    assert spec.anim_timepoint is None
    fig = build_scatter3d(_centroids_df(), spec)
    tr = next(tr for tr in fig.data if isinstance(tr, pgo.Scatter3d))
    assert len(tr.x) == 3  # all 3 per-track-mean rows, unaggregated by the plotter
    assert {int(row[0]) for row in tr.customdata} == {1, 2, 3}


@pytest.mark.unit
def test_build_scatter3d_anim_timepoint_ignored_without_timepoint_column():
    import plotly.graph_objects as pgo

    # A per-track-mean frame has no timepoint column; anim_timepoint must be a
    # no-op (still plots every row) rather than dropping everything.
    spec = ChartSpec(chart_type="scatter3d", anim_timepoint=5)
    fig = build_scatter3d(_centroids_df(), spec)  # _centroids_df has no timepoint col
    tr = next(tr for tr in fig.data if isinstance(tr, pgo.Scatter3d))
    assert len(tr.x) == 3


@pytest.mark.unit
def test_build_scatter3d_at_timepoint_keeps_class_colors():
    spec = ChartSpec(
        chart_type="scatter3d",
        anim_timepoint=1,
        color_by="predicted_class",
        color_map={"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"},
    )
    fig = build_scatter3d(_timed_centroids_df(), spec)
    data = [tr for tr in fig.data if isinstance(tr.marker.color, (list, tuple))]
    assert data
    # t=1 classes are S and M.
    colors = {c for tr in data for c in tr.marker.color}
    assert colors == {"#00ff00", "#0000ff"}


# --- F10: add_fit_overlay --------------------------------------------------


@pytest.mark.unit
def test_add_fit_overlay_adds_exactly_one_trace():
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    before = len(fig.data)
    add_fit_overlay(fig, x=[0, 1], y_fit=[10.0, 11.0], label="linear fit R2=0.98")
    assert len(fig.data) == before + 1
    overlay = fig.data[-1]
    assert overlay.name == "linear fit R2=0.98"
    assert "lines" in (overlay.mode or "")


@pytest.mark.unit
def test_add_fit_overlay_does_not_disturb_customdata():
    # The overlay must not carry customdata (so it never perturbs selection).
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", color_by="predicted_class")
    fig = build_figure(_ts_df(), spec)
    data_before = [tr for tr in fig.data if getattr(tr, "customdata", None) is not None]
    add_fit_overlay(fig, x=[0, 1], y_fit=[10.0, 11.0], label="exp fit R2=0.9")
    data_after = [tr for tr in fig.data if getattr(tr, "customdata", None) is not None]
    # No customdata trace was added or altered.
    assert len(data_after) == len(data_before)
    assert fig.data[-1].customdata is None


# --- F13: trellis fixed-size panels in a configurable grid -----------------


def _n_track_trellis_df(n_tracks: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "track_id": [i for i in range(n_tracks) for _ in range(2)],
            "timepoint": [0, 1] * n_tracks,
            "volume": [float(i) for i in range(2 * n_tracks)],
        }
    )


@pytest.mark.unit
def test_trellis_fixed_grid_height_and_columns():
    # N facets, fixed cols=C -> figure height == ceil(N/C)*panel_height; the grid
    # uses exactly C columns regardless of N (panels never compress).
    n, cols, panel_h = 14, 6, 220
    df = _n_track_trellis_df(n)
    spec = ChartSpec(chart_type="trellis", y="volume", max_facets=n, trellis_cols=cols, panel_height=panel_h)
    fig = build_figure(df, spec)
    rows = ceil(n / cols)
    assert fig.layout.height == rows * panel_h
    # The subplot grid uses exactly `cols` columns: count distinct subplot column
    # anchors via the xaxis domain left-edges (one cluster per column).
    layout = fig.layout.to_plotly_json()
    left_edges = set()
    for key, val in layout.items():
        if key.startswith("xaxis") and isinstance(val, dict) and "domain" in val:
            left_edges.add(round(val["domain"][0], 4))
    assert len(left_edges) == cols


@pytest.mark.unit
def test_trellis_panel_height_default_and_extra_rows_extend_down():
    # Default cols=6, panel_height=220. With more facets than one row, height grows.
    df = _n_track_trellis_df(8)
    spec = ChartSpec(chart_type="trellis", y="volume", max_facets=8)
    fig = build_figure(df, spec)
    assert spec.trellis_cols == 6
    assert spec.panel_height == 220
    # 8 facets / 6 cols -> 2 rows -> height = 2 * 220.
    assert fig.layout.height == 2 * 220


@pytest.mark.unit
def test_trellis_still_caps_at_max_facets_with_fixed_grid():
    # The max_facets cap is preserved under the fixed-grid layout.
    df = _n_track_trellis_df(30)
    spec = ChartSpec(chart_type="trellis", y="volume", max_facets=5, trellis_cols=6)
    fig = build_figure(df, spec)
    line_traces = [tr for tr in fig.data if "lines" in (tr.mode or "")]
    assert len(line_traces) == 5
    # 5 facets / 6 cols -> 1 row -> a single-row trellis fills the panel height
    # (autosize), symmetric with the adaptive-cols width fill (F52). The grid is
    # still capped at trellis_cols columns (the point of this test).
    assert fig.layout.height is None
    assert fig.layout.autosize is True


# --- F26: scatter3d per-track trajectory lines -----------------------------


@pytest.mark.unit
def test_scatter3d_per_timepoint_one_lines_markers_trace_per_track():
    # Per-timepoint mode (timepoint col, no anim restriction): each track gets ONE
    # continuous lines+markers Scatter3d trace; two tracks -> two traces.
    import plotly.graph_objects as pgo

    spec = ChartSpec(chart_type="scatter3d")
    fig = build_scatter3d(_timed_centroids_df(), spec)
    traces = [tr for tr in fig.data if isinstance(tr, pgo.Scatter3d)]
    assert len(traces) == 2
    assert all("lines" in (tr.mode or "") and "markers" in (tr.mode or "") for tr in traces)
    # Each trace is exactly one track (no cross-track line): its customdata track
    # ids are all identical, and the two traces cover distinct tracks.
    per_trace_tracks = [{int(row[0]) for row in tr.customdata} for tr in traces]
    assert all(len(s) == 1 for s in per_trace_tracks)
    assert {next(iter(s)) for s in per_trace_tracks} == {1, 2}


@pytest.mark.unit
def test_scatter3d_trajectory_points_ordered_by_timepoint():
    # The trajectory of each track must be ordered by timepoint even when rows
    # arrive shuffled (a line never connects points out of timepoint order).
    import plotly.graph_objects as pgo

    df = _timed_centroids_df().iloc[[3, 0, 2, 1]].reset_index(drop=True)
    spec = ChartSpec(chart_type="scatter3d")
    fig = build_scatter3d(df, spec)
    for tr in (t for t in fig.data if isinstance(t, pgo.Scatter3d)):
        times = [row[1] for row in tr.customdata]
        assert times == sorted(times), f"trajectory not ordered by timepoint: {times}"


@pytest.mark.unit
def test_scatter3d_no_line_connects_across_tracks():
    # Within any single trajectory trace, all coordinates belong to ONE track
    # (track 1: x in {0.0, 0.5}; track 2: x in {1.0, 1.5}); no trace mixes both.
    import plotly.graph_objects as pgo

    spec = ChartSpec(chart_type="scatter3d")
    fig = build_scatter3d(_timed_centroids_df(), spec)
    track1_x = {0.0, 0.5}
    track2_x = {1.0, 1.5}
    for tr in (t for t in fig.data if isinstance(t, pgo.Scatter3d)):
        xs = set(tr.x)
        assert xs.issubset(track1_x) or xs.issubset(track2_x), f"cross-track line: {xs}"


@pytest.mark.unit
def test_scatter3d_mean_mode_markers_only_no_line():
    # Mean mode (one row per track, no timepoint col): a single markers-only trace,
    # no spurious line (a single point per track has no path).
    import plotly.graph_objects as pgo

    spec = ChartSpec(chart_type="scatter3d")
    fig = build_scatter3d(_centroids_df(), spec)
    traces = [tr for tr in fig.data if isinstance(tr, pgo.Scatter3d)]
    assert len(traces) == 1
    assert traces[0].mode == "markers"
    assert "lines" not in (traces[0].mode or "")


@pytest.mark.unit
def test_scatter3d_at_timepoint_playback_markers_only():
    # At-timepoint playback (anim_timepoint set): one point per track at t, so
    # markers only — no trajectory line.
    import plotly.graph_objects as pgo

    spec = ChartSpec(chart_type="scatter3d", anim_timepoint=1)
    fig = build_scatter3d(_timed_centroids_df(), spec)
    traces = [tr for tr in fig.data if isinstance(tr, pgo.Scatter3d)]
    assert len(traces) == 1
    assert traces[0].mode == "markers"


# --- F27: scatter3d hovertemplate never renders t=null ---------------------


@pytest.mark.unit
def test_scatter3d_mean_mode_hovertemplate_has_no_timepoint_slot():
    # Mean-mode centroid rows carry no timepoint, so the 3D hovertemplate must NOT
    # reference an (absent) timepoint customdata slot -> no literal "t=null".
    import plotly.graph_objects as pgo

    spec = ChartSpec(chart_type="scatter3d")
    fig = build_scatter3d(_centroids_df(), spec)
    tr = next(t for t in fig.data if isinstance(t, pgo.Scatter3d))
    ht = tr.hovertemplate or ""
    assert "Track %{customdata[0]}" in ht
    # No unconditional timepoint reference when no timepoint is present.
    assert "customdata[1]" not in ht
    assert "t=" not in ht
    # x/y/z are always shown.
    assert "%{x}" in ht and "%{y}" in ht and "%{z}" in ht
    # Mean-mode customdata is [track_id] only (no timepoint slot to render null).
    assert all(len(row) == 1 for row in tr.customdata)


@pytest.mark.unit
def test_scatter3d_per_timepoint_hovertemplate_shows_timepoint():
    # When a real timepoint is present, the 3D hover shows the timepoint line.
    import plotly.graph_objects as pgo

    spec = ChartSpec(chart_type="scatter3d")
    fig = build_scatter3d(_timed_centroids_df(), spec)
    tr = next(t for t in fig.data if isinstance(t, pgo.Scatter3d))
    ht = tr.hovertemplate or ""
    assert "t=%{customdata[1]}" in ht
    assert "Track %{customdata[0]}" in ht
    # customdata rows carry [track_id, timepoint].
    assert all(len(row) == 2 for row in tr.customdata)


@pytest.mark.unit
def test_scatter3d_playback_hovertemplate_shows_timepoint():
    # At-timepoint playback still has a timepoint column -> show the timepoint line.
    import plotly.graph_objects as pgo

    spec = ChartSpec(chart_type="scatter3d", anim_timepoint=1)
    fig = build_scatter3d(_timed_centroids_df(), spec)
    tr = next(t for t in fig.data if isinstance(t, pgo.Scatter3d))
    assert "t=%{customdata[1]}" in (tr.hovertemplate or "")


@pytest.mark.unit
def test_scatter3d_trajectory_preserves_track_id_at_customdata_zero():
    # customdata[0] stays the track id so clicks/lasso map back to tracks (F26/F27).
    spec = ChartSpec(chart_type="scatter3d")
    fig = build_scatter3d(_timed_centroids_df(), spec)
    points = [{"customdata": list(row)} for tr in fig.data for row in (tr.customdata or [])]
    assert selection_to_track_ids({"points": points}) == [1, 2]


# --- F34: in-figure fit annotation -----------------------------------------


def _linear_fit_dict() -> dict:
    return {
        "model": "linear",
        "coeffs": {"slope": 1.5, "intercept": 9.0},
        "equation": "y = 1.5 * x + 9",
        "r2": 0.987,
        "rmse": 0.1,
        "n": 4,
    }


def _exp_fit_dict() -> dict:
    return {
        "model": "exponential",
        "coeffs": {"a": 10.0, "b": 0.1},
        "equation": "y = 10 * exp(0.1 * x)",
        "r2": 0.95,
        "rmse": 0.2,
        "n": 4,
    }


@pytest.mark.unit
def test_add_fit_overlay_adds_trace_and_stats_annotation():
    # F34: passing the fit dict adds the fit line trace AND an in-figure annotation
    # carrying the R2/equation text.
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    traces_before = len(fig.data)
    anns_before = len(fig.layout.annotations)
    add_fit_overlay(fig, x=[0, 1], y_fit=[9.0, 10.5], label="linear fit", fit=_linear_fit_dict())
    assert len(fig.data) == traces_before + 1  # the dashed fit line
    assert len(fig.layout.annotations) == anns_before + 1  # the stats box
    ann_text = fig.layout.annotations[-1].text
    assert "R²=0.987" in ann_text
    assert "y = 1.5 * x + 9" in ann_text


@pytest.mark.unit
def test_add_fit_overlay_annotation_includes_unit_on_slope():
    # F34: a physical unit string is appended to the rate coefficient (slope).
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    add_fit_overlay(fig, x=[0, 1], y_fit=[9.0, 10.5], label="linear fit", fit=_linear_fit_dict(), unit="µm³/min")
    assert "µm³/min" in fig.layout.annotations[-1].text


@pytest.mark.unit
def test_add_fit_overlay_stacks_two_fit_annotations():
    # F34: linear AND exponential can show together, stacked (no overlap) -> two
    # annotations at different y positions.
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    add_fit_overlay(fig, x=[0, 1], y_fit=[9.0, 10.5], label="linear fit", fit=_linear_fit_dict())
    add_fit_overlay(fig, x=[0, 1], y_fit=[10.0, 11.0], label="exp fit", fit=_exp_fit_dict())
    fit_anns = [a for a in fig.layout.annotations if getattr(a, "name", None) == "fit-stats"]
    assert len(fit_anns) == 2
    ys = [a.y for a in fit_anns]
    assert ys[0] > ys[1], "second fit annotation must stack BELOW the first"


@pytest.mark.unit
def test_add_fit_overlay_no_fit_dict_adds_no_annotation():
    # Back-compat: without a fit dict, only the line trace is added (no annotation).
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    anns_before = len(fig.layout.annotations)
    add_fit_overlay(fig, x=[0, 1], y_fit=[10.0, 11.0], label="linear fit")
    assert len(fig.layout.annotations) == anns_before


@pytest.mark.unit
def test_add_fit_overlay_error_fit_adds_no_annotation():
    # A degenerate/error fit dict must not produce an annotation.
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    anns_before = len(fig.layout.annotations)
    add_fit_overlay(fig, x=[], y_fit=[], label="linear fit", fit={"model": "linear", "error": "no points"})
    assert len(fig.layout.annotations) == anns_before


# --- F32: time-unit X axis (minutes) ---------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["line", "line+markers", "scatter"])
def test_x_time_interval_scales_x_and_labels_axis(chart_type):
    # F32: timepoint X with an interval plots X = timepoint * interval and labels
    # the axis "Time (min)".
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", x_time_interval_min=5.0)
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.xaxis.title.text == "Time (min)"
    data = [tr for tr in fig.data if getattr(tr, "customdata", None) is not None]
    assert data
    # timepoints are 0 and 1 -> minutes are 0 and 5.
    plotted_x = {float(v) for tr in data for v in tr.x}
    assert plotted_x == {0.0, 5.0}


@pytest.mark.unit
def test_x_time_interval_keeps_customdata_timepoint_as_frame_index():
    # The hover/selection timepoint slot stays the integer FRAME index even when
    # the axis is plotted in minutes (selection logic must be unit-agnostic).
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", x_time_interval_min=5.0)
    fig = build_figure(_ts_df(), spec)
    tr = next(t for t in fig.data if getattr(t, "customdata", None) is not None)
    frames = sorted(row[1] for row in tr.customdata)
    assert frames == [0, 0, 1, 1]  # frame indices, not minutes


@pytest.mark.unit
def test_x_no_interval_keeps_frames_and_column_label():
    # Without an interval, X is the raw frame index and the axis keeps the column
    # name (no minutes scaling).
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.xaxis.title.text == "timepoint"
    plotted_x = {float(v) for tr in fig.data for v in tr.x}
    assert plotted_x == {0.0, 1.0}


@pytest.mark.unit
def test_x_time_interval_ignored_for_non_timepoint_x():
    # Minutes scaling applies ONLY to a timepoint X axis; a feature X (e.g. volume)
    # is never scaled even if an interval is set.
    spec = ChartSpec(chart_type="scatter", x="volume", y="volume", x_time_interval_min=5.0)
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.xaxis.title.text == "volume"
    plotted_x = {float(v) for tr in fig.data for v in tr.x}
    assert plotted_x == {10.0, 11.0, 20.0, 21.0}  # unscaled volumes


@pytest.mark.unit
def test_x_label_override_wins_over_minutes_label():
    # An explicit x_label override takes precedence over the "Time (min)" default.
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", x_time_interval_min=5.0, x_label="Elapsed (min)")
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.xaxis.title.text == "Elapsed (min)"


@pytest.mark.unit
def test_trellis_x_time_interval_scales_and_labels():
    # F32 for the trellis builder: facet X axes scale to minutes and are labelled.
    spec = ChartSpec(chart_type="trellis", x="timepoint", y="volume", x_time_interval_min=2.0)
    fig = build_figure(_ts_df(), spec)
    # Every facet's shared X axis carries the "Time (min)" title.
    layout = fig.layout.to_plotly_json()
    titles = [
        v.get("title", {}).get("text") for k, v in layout.items() if k.startswith("xaxis") and isinstance(v, dict)
    ]
    assert any(t == "Time (min)" for t in titles)
    # timepoints 0/1 -> minutes 0/2.
    plotted_x = {float(v) for tr in fig.data for v in tr.x}
    assert plotted_x == {0.0, 2.0}


# --- F42: dual Y-axis splits every 2nd-feature trace onto y2 ----------------


def _two_tracks_two_features_df() -> pd.DataFrame:
    """Two tracks, each over two timepoints, carrying two Y features.

    The per-track LINE builder splits each feature into one trace PER TRACK, so a
    dual-axis chart must move BOTH of the second feature's per-track traces onto
    the secondary y-axis, not just one.
    """
    return pd.DataFrame(
        {
            "track_id": [1, 1, 2, 2],
            "timepoint": [0, 1, 0, 1],
            "volume": [10.0, 11.0, 20.0, 21.0],
            "intensity": [1.0, 2.0, 3.0, 4.0],
        }
    )


@pytest.mark.unit
def test_dual_axis_line_all_second_feature_traces_on_y2():
    # F42: 2 tracks x 2 Y features, dual_axis=True. The second feature is split
    # per track, so EVERY second-feature trace must land on the secondary axis.
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", y_extra=("intensity",), dual_axis=True)
    fig = build_figure(_two_tracks_two_features_df(), spec)
    # The line builder draws one trace per (feature, track) = 4 traces total.
    second = [tr for tr in fig.data if getattr(tr, "name", None) == "intensity"]
    primary = [tr for tr in fig.data if getattr(tr, "name", None) == "volume"]
    assert len(second) == 2  # one intensity trace per track (the split case)
    assert len(primary) == 2
    # EVERY second-feature trace is on the secondary axis (not just the first).
    assert all(tr.yaxis == "y2" for tr in second)
    # The primary feature stays on the default y-axis (yaxis is None / "y").
    assert all(tr.yaxis in (None, "y", "y1") for tr in primary)
    # The secondary axis is configured: overlaying the primary, on the right.
    assert fig.layout.yaxis2 is not None
    assert fig.layout.yaxis2.overlaying == "y"
    assert fig.layout.yaxis2.side == "right"


@pytest.mark.unit
def test_dual_axis_scatter_second_feature_on_y2():
    # F42 for the scatter builder (one trace per feature, no per-track split).
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", y_extra=("intensity",), dual_axis=True)
    fig = build_figure(_two_tracks_two_features_df(), spec)
    second = [tr for tr in fig.data if getattr(tr, "name", None) == "intensity"]
    assert second and all(tr.yaxis == "y2" for tr in second)
    assert fig.layout.yaxis2.overlaying == "y"
    assert fig.layout.yaxis2.side == "right"


@pytest.mark.unit
def test_dual_axis_inactive_without_flag_or_with_single_y():
    # No secondary axis when dual_axis is off or only one Y feature is plotted:
    # yaxis2 is never created, and no trace is moved off the primary axis.
    df = _two_tracks_two_features_df()
    off = build_figure(df, ChartSpec(chart_type="line", y="volume", y_extra=("intensity",), dual_axis=False))
    assert "yaxis2" not in off.layout.to_plotly_json()
    assert all(getattr(tr, "yaxis", None) in (None, "y", "y1") for tr in off.data)
    single = build_figure(df, ChartSpec(chart_type="line", y="volume", dual_axis=True))
    assert "yaxis2" not in single.layout.to_plotly_json()


# --- F43: short_axis_label keeps long Y/X titles inside the plot window -----


_LONG_FEATURE = "gpu_volume_um3_C1_nuclei_FixedOffsetCorrected_Denoised_Crop"


@pytest.mark.unit
def test_short_axis_label_shortens_long_name_with_ellipsis():
    out = short_axis_label(_LONG_FEATURE)
    assert len(out) <= 28
    assert out.endswith("…")
    # The meaningful HEAD of the name is preserved.
    assert out.startswith("gpu_volume_um3")


@pytest.mark.unit
def test_short_axis_label_leaves_short_name_unchanged():
    assert short_axis_label("volume") == "volume"
    assert short_axis_label("timepoint") == "timepoint"


@pytest.mark.unit
def test_short_axis_label_respects_custom_max_len():
    out = short_axis_label(_LONG_FEATURE, max_len=10)
    assert len(out) <= 10
    assert out.endswith("…")


@pytest.mark.unit
def test_short_axis_label_boundary_exact_length_unchanged():
    name = "x" * 28
    assert short_axis_label(name) == name  # exactly max_len -> unchanged


@pytest.mark.unit
def test_long_y_axis_title_is_shortened_and_automargin_set():
    # F43: a long Y feature name must be shortened on the axis title (so it fits)
    # and the Y axis must use automargin so the title is not clipped.
    df = _ts_df().rename(columns={"volume": _LONG_FEATURE})
    spec = ChartSpec(chart_type="line", x="timepoint", y=_LONG_FEATURE)
    fig = build_figure(df, spec)
    title = fig.layout.yaxis.title.text
    assert title != _LONG_FEATURE  # shortened, not the full overflowing name
    assert len(title) <= 28
    assert fig.layout.yaxis.automargin is True


@pytest.mark.unit
def test_dual_axis_long_feature_titles_shortened_on_both_axes():
    # F43 + F42: both the primary and secondary axis titles are shortened.
    df = _two_tracks_two_features_df().rename(columns={"volume": _LONG_FEATURE, "intensity": _LONG_FEATURE + "_B"})
    spec = ChartSpec(chart_type="line", x="timepoint", y=_LONG_FEATURE, y_extra=(_LONG_FEATURE + "_B",), dual_axis=True)
    fig = build_figure(df, spec)
    assert len(fig.layout.yaxis.title.text) <= 28
    assert len(fig.layout.yaxis2.title.text) <= 28
    assert fig.layout.yaxis.automargin is True
    assert fig.layout.yaxis2.automargin is True


# --- F44: X-axis title always rendered and not clipped ----------------------


@pytest.mark.unit
def test_x_axis_title_non_empty_for_normal_line_chart():
    # F44: the X-axis title must render (non-empty) for a normal line chart.
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume")
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.xaxis.title.text
    assert fig.layout.xaxis.title.text == "timepoint"


@pytest.mark.unit
def test_x_axis_automargin_and_bottom_margin_prevent_clipping():
    # F44: automargin on X + a sufficient bottom margin keep the X title visible.
    fig = build_figure(_ts_df(), ChartSpec(chart_type="line", x="timepoint", y="volume"))
    assert fig.layout.xaxis.automargin is True
    assert fig.layout.margin.b >= 56


@pytest.mark.unit
def test_long_x_axis_title_is_shortened():
    # F44: a long X feature name is shortened too (so the X title fits/renders).
    df = _ts_df().rename(columns={"timepoint": _LONG_FEATURE})
    spec = ChartSpec(chart_type="scatter", x=_LONG_FEATURE, y="volume")
    fig = build_figure(df, spec)
    title = fig.layout.xaxis.title.text
    assert title and len(title) <= 28
    assert title != _LONG_FEATURE


# --- F49: X units Frames / Minutes / Hours ----------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["line", "line+markers", "scatter"])
def test_x_time_unit_minutes_scales_and_labels(chart_type):
    # F49: x_time_unit="minutes" with an interval plots X = timepoint * interval
    # and labels the axis "Time (min)".
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", x_time_interval_min=5.0, x_time_unit="minutes")
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.xaxis.title.text == "Time (min)"
    data = [tr for tr in fig.data if getattr(tr, "customdata", None) is not None]
    assert data
    # timepoints 0 and 1 -> minutes 0 and 5.
    plotted_x = {float(v) for tr in data for v in tr.x}
    assert plotted_x == {0.0, 5.0}


@pytest.mark.unit
@pytest.mark.parametrize("chart_type", ["line", "line+markers", "scatter"])
def test_x_time_unit_hours_scales_and_labels(chart_type):
    # F49: x_time_unit="hours" plots X = timepoint * interval / 60 and labels the
    # axis "Time (h)".
    spec = ChartSpec(chart_type=chart_type, x="timepoint", y="volume", x_time_interval_min=30.0, x_time_unit="hours")
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.xaxis.title.text == "Time (h)"
    data = [tr for tr in fig.data if getattr(tr, "customdata", None) is not None]
    assert data
    # timepoints 0 and 1, interval 30 min -> hours 0.0 and 0.5.
    plotted_x = {float(v) for tr in data for v in tr.x}
    assert plotted_x == {0.0, 0.5}


@pytest.mark.unit
def test_x_time_unit_frames_unchanged():
    # F49: x_time_unit="frames" (even were an interval present) keeps the raw frame
    # index and the column label — no time scaling.
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume", x_time_unit="frames")
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.xaxis.title.text == "timepoint"
    plotted_x = {float(v) for tr in fig.data for v in tr.x}
    assert plotted_x == {0.0, 1.0}


@pytest.mark.unit
def test_x_time_unit_default_is_frames_without_interval():
    # Back-compat: no x_time_unit and no interval -> frames (raw index + label).
    spec = ChartSpec(chart_type="line", x="timepoint", y="volume")
    assert spec.x_time_unit == "frames"
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.xaxis.title.text == "timepoint"
    plotted_x = {float(v) for tr in fig.data for v in tr.x}
    assert plotted_x == {0.0, 1.0}


@pytest.mark.unit
def test_x_time_unit_hours_keeps_customdata_frame_index():
    # The hover/selection timepoint slot stays the integer FRAME index regardless
    # of the chosen unit (selection logic must be unit-agnostic).
    spec = ChartSpec(chart_type="scatter", x="timepoint", y="volume", x_time_interval_min=30.0, x_time_unit="hours")
    fig = build_figure(_ts_df(), spec)
    tr = next(t for t in fig.data if getattr(t, "customdata", None) is not None)
    frames = sorted(row[1] for row in tr.customdata)
    assert frames == [0, 0, 1, 1]  # frame indices, not hours


@pytest.mark.unit
def test_x_time_unit_hours_ignored_for_non_timepoint_x():
    # Time scaling applies ONLY to a timepoint X axis; a feature X (e.g. volume) is
    # never scaled even with an interval + unit set.
    spec = ChartSpec(chart_type="scatter", x="volume", y="volume", x_time_interval_min=30.0, x_time_unit="hours")
    fig = build_figure(_ts_df(), spec)
    assert fig.layout.xaxis.title.text == "volume"
    plotted_x = {float(v) for tr in fig.data for v in tr.x}
    assert plotted_x == {10.0, 11.0, 20.0, 21.0}


# --- F52: trellis adaptive columns fit the window when few facets -----------


@pytest.mark.unit
def test_trellis_one_facet_uses_one_column():
    # F52: a single facet fills the width with one column (not the full trellis_cols
    # wide grid), so the lone panel is large.
    df = _n_track_trellis_df(1)
    spec = ChartSpec(chart_type="trellis", y="volume", max_facets=10, trellis_cols=6)
    fig = build_figure(df, spec)
    layout = fig.layout.to_plotly_json()
    left_edges = {
        round(v["domain"][0], 4)
        for k, v in layout.items()
        if k.startswith("xaxis") and isinstance(v, dict) and "domain" in v
    }
    assert len(left_edges) == 1  # exactly one column
    # 1 facet / 1 col -> 1 row -> the lone facet fills the panel height (autosize),
    # not a fixed 220px band (single-track Y-fill).
    assert fig.layout.height is None
    assert fig.layout.autosize is True


@pytest.mark.unit
def test_trellis_two_facets_use_two_columns():
    # F52: two facets use two columns (not trellis_cols), filling the width.
    df = _n_track_trellis_df(2)
    spec = ChartSpec(chart_type="trellis", y="volume", max_facets=10, trellis_cols=6)
    fig = build_figure(df, spec)
    layout = fig.layout.to_plotly_json()
    left_edges = {
        round(v["domain"][0], 4)
        for k, v in layout.items()
        if k.startswith("xaxis") and isinstance(v, dict) and "domain" in v
    }
    assert len(left_edges) == 2  # exactly two columns
    # 2 facets / 2 cols -> 1 row -> a single-row trellis fills the panel height.
    assert fig.layout.height is None
    assert fig.layout.autosize is True


@pytest.mark.unit
def test_trellis_more_than_trellis_cols_facets_still_caps_at_trellis_cols():
    # F52: above trellis_cols facets the column count caps at trellis_cols and extra
    # facets extend the figure downward (height grows by row count).
    n, cols, panel_h = 9, 4, 220
    df = _n_track_trellis_df(n)
    spec = ChartSpec(chart_type="trellis", y="volume", max_facets=n, trellis_cols=cols, panel_height=panel_h)
    fig = build_figure(df, spec)
    layout = fig.layout.to_plotly_json()
    left_edges = {
        round(v["domain"][0], 4)
        for k, v in layout.items()
        if k.startswith("xaxis") and isinstance(v, dict) and "domain" in v
    }
    assert len(left_edges) == cols  # capped at trellis_cols, not n
    assert fig.layout.height == ceil(n / cols) * panel_h


# --- F53: trellis X axis honors the selected time units ---------------------


@pytest.mark.unit
def test_trellis_x_time_unit_minutes_scales_and_labels():
    # F53: x_time_unit="minutes" with an interval scales the trellis X to minutes
    # and labels every facet's shared X axis "Time (min)".
    spec = ChartSpec(chart_type="trellis", x="timepoint", y="volume", x_time_interval_min=2.0, x_time_unit="minutes")
    fig = build_figure(_ts_df(), spec)
    layout = fig.layout.to_plotly_json()
    titles = [
        v.get("title", {}).get("text") for k, v in layout.items() if k.startswith("xaxis") and isinstance(v, dict)
    ]
    assert any(t == "Time (min)" for t in titles)
    # timepoints 0/1 -> minutes 0/2.
    plotted_x = {float(v) for tr in fig.data for v in tr.x}
    assert plotted_x == {0.0, 2.0}


@pytest.mark.unit
def test_trellis_x_time_unit_hours_scales_and_labels():
    # F53: hours unit scales the trellis X (interval / 60) and labels "Time (h)".
    spec = ChartSpec(chart_type="trellis", x="timepoint", y="volume", x_time_interval_min=30.0, x_time_unit="hours")
    fig = build_figure(_ts_df(), spec)
    layout = fig.layout.to_plotly_json()
    titles = [
        v.get("title", {}).get("text") for k, v in layout.items() if k.startswith("xaxis") and isinstance(v, dict)
    ]
    assert any(t == "Time (h)" for t in titles)
    plotted_x = {float(v) for tr in fig.data for v in tr.x}
    assert plotted_x == {0.0, 0.5}


# --- F56: trellis pans on left-click-drag -----------------------------------


@pytest.mark.unit
def test_trellis_dragmode_is_pan():
    # F56: the trellis figure pans on left-drag (box/lasso remain on the modebar).
    fig = build_figure(_ts_df(), ChartSpec(chart_type="trellis", x="timepoint", y="volume"))
    assert fig.layout.dragmode == "pan"


@pytest.mark.unit
def test_non_trellis_selectable_keeps_select_dragmode():
    # The pan override is trellis-only: 2D selectable charts keep box/lasso select.
    fig = build_figure(_ts_df(), ChartSpec(chart_type="scatter", x="timepoint", y="volume"))
    assert fig.layout.dragmode == "select"


# --- F57: trellis & scatter3d stay clickable for selection ------------------


@pytest.mark.unit
def test_trellis_trace_carries_track_id_at_customdata_zero_and_clickmode_event():
    # F57: every trellis subplot trace carries customdata[0]=track_id (so a click
    # resolves to a track via selection_to_track_ids) AND the layout clickmode
    # includes "event" so a single click still emits clickData while pan is the
    # default dragmode (F56).
    fig = build_figure(_ts_df(), ChartSpec(chart_type="trellis", x="timepoint", y="volume"))
    data = [tr for tr in fig.data if getattr(tr, "customdata", None) is not None]
    assert data
    # customdata[0] is the track id on every data trace.
    points = [{"customdata": list(row)} for tr in data for row in tr.customdata]
    assert selection_to_track_ids({"points": points}) == [100, 200]
    # The pan dragmode does not swallow the click: clickmode includes "event".
    assert "event" in (fig.layout.clickmode or "")
    # Pan default is preserved (F56).
    assert fig.layout.dragmode == "pan"


@pytest.mark.unit
def test_scatter3d_trace_carries_track_id_and_clickmode_event():
    # F57: the scatter3d traces carry customdata[0]=track_id (Plotly 3D has no
    # box/lasso, so a click is the only selection path) and clickmode includes
    # "event" so a single click emits clickData.
    import plotly.graph_objects as pgo

    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    spec = ChartSpec(chart_type="scatter3d", color_by="predicted_class", color_map=cmap)
    fig = build_scatter3d(_centroids_df(), spec)
    data = [tr for tr in fig.data if isinstance(tr, pgo.Scatter3d) and tr.customdata is not None]
    assert data
    points = [{"customdata": list(row)} for tr in data for row in tr.customdata]
    assert selection_to_track_ids({"points": points}) == [1, 2, 3]
    assert "event" in (fig.layout.clickmode or "")


# --- F60: trellis fills the window when maximized ---------------------------


@pytest.mark.unit
def test_trellis_fill_height_drops_fixed_pixel_height():
    # F60: fill_height=True (a maximized panel) autosizes the figure to 100% of
    # its container — no fixed rows*panel_height — so a maximized 1-facet trellis
    # fills the window.
    df = _n_track_trellis_df(1)
    spec = ChartSpec(chart_type="trellis", y="volume", max_facets=10, trellis_cols=6, fill_height=True)
    fig = build_figure(df, spec)
    assert fig.layout.height is None
    assert fig.layout.autosize is True


@pytest.mark.unit
def test_trellis_fill_height_false_keeps_fixed_grid_height():
    # F60: the default (fill_height=False) keeps the fixed rows*panel_height grid.
    df = _n_track_trellis_df(8)
    spec = ChartSpec(chart_type="trellis", y="volume", max_facets=8, trellis_cols=6, panel_height=220)
    assert spec.fill_height is False
    fig = build_figure(df, spec)
    # 8 facets / 6 cols -> 2 rows -> fixed height 2 * 220.
    assert fig.layout.height == 2 * 220


@pytest.mark.unit
def test_trellis_single_row_fills_height_not_fixed_band():
    # Bug fix: filtering a trellis to a single track (1 facet -> 1 row) made X fill
    # the panel width (adaptive cols, F52) but Y stayed a fixed 220px band at the
    # top. A single-row grid now autosizes so it fills the panel HEIGHT too, even
    # when not maximized (fill_height=False). Multi-row grids keep the fixed
    # rows*panel_height so extra facets extend downward for the right-pane scroll.
    one = build_figure(_n_track_trellis_df(1), ChartSpec(chart_type="trellis", y="volume"))
    assert one.layout.height is None
    assert one.layout.autosize is True
    multi = build_figure(_n_track_trellis_df(8), ChartSpec(chart_type="trellis", y="volume", max_facets=8))
    assert multi.layout.height == 2 * 220  # 8/6 -> 2 rows -> fixed, scrolls downward


# --- F61: X-axis title is not clipped in small panels -----------------------


@pytest.mark.unit
def test_line_figure_has_xaxis_automargin_and_visible_x_title():
    # F61: automargin on the X axis keeps the X title visible in small panels, and
    # the X title text is non-empty/visible; the bottom margin stays modest so it
    # does not eat short grid panels.
    fig = build_figure(_ts_df(), ChartSpec(chart_type="line", x="timepoint", y="volume"))
    assert fig.layout.xaxis.automargin is True
    assert fig.layout.xaxis.title.text == "timepoint"
    # Modest bottom margin (rely on automargin to grow only when needed).
    assert fig.layout.margin.b == 56


# --- F68: axis binning ------------------------------------------------------


@pytest.mark.unit
def test_chartspec_bin_defaults_are_none():
    # New panels open UNBINNED: both axis bin specs default to mode "none".
    spec = ChartSpec()
    assert spec.x_bin == {"mode": "none"}
    assert spec.y_bin == {"mode": "none"}


@pytest.mark.unit
def test_compute_bin_edges_percentile_gives_value_bins_with_equal_counts():
    # 100 evenly-spaced values, 4 percentile bins -> 5 edges, ~25 values per bin.
    values = list(range(100))
    edges = compute_bin_edges(values, "percentile", 4)
    assert len(edges) == 5  # value + 1 edges
    assert edges == sorted(edges)  # monotonic
    counts = [0, 0, 0, 0]
    for v in values:
        idx = next((i for i in range(4) if v < edges[i + 1]), 3)
        counts[idx] += 1
    # Equal-count bins: each holds ~ len/value, within a small slack.
    assert all(abs(c - 25) <= 2 for c in counts), counts


@pytest.mark.unit
def test_compute_bin_edges_absolute_gives_fixed_width_edges():
    # Values 0..10, width 2 -> edges at 0,2,4,6,8,10(,12) with constant spacing.
    edges = compute_bin_edges([0.0, 2.5, 5.0, 7.5, 10.0], "absolute", 2.0)
    assert len(edges) >= 2
    diffs = [round(edges[i + 1] - edges[i], 6) for i in range(len(edges) - 1)]
    assert all(d == 2.0 for d in diffs), diffs
    assert edges[0] == 0.0
    # The closing edge captures the maximum value (max <= last edge).
    assert edges[-1] >= 10.0


@pytest.mark.unit
def test_compute_bin_edges_percentile_collapses_tied_quantiles():
    # A heavily skewed column (mostly one value) ties quantile edges; duplicate
    # edges collapse so every surviving bin is non-empty (monotonic, unique).
    values = [0.0] * 20 + [1.0, 2.0]
    edges = compute_bin_edges(values, "percentile", 10)
    assert edges == sorted(set(edges))  # unique + monotonic
    assert len(edges) >= 2


@pytest.mark.unit
def test_bin_series_assigns_each_value_to_a_bin():
    edges = [0.0, 5.0, 10.0]
    labels = bin_series([1.0, 6.0, 0.0, 10.0], edges)
    assert len(labels) == 4
    # 1.0 and 0.0 fall in the first bin; 6.0 in the second; 10.0 (max) in the last.
    assert labels[0] == labels[2]  # both first bin
    assert labels[1] != labels[0]  # second bin
    assert labels[3] == labels[1]  # max -> last (rightmost-inclusive) bin
    # Every assigned label is one of the interval labels.
    assert {labels[0], labels[1]} == {"0-5", "5-10"}


@pytest.mark.unit
def test_bin_series_out_of_range_and_nonfinite_map_to_none():
    edges = [0.0, 5.0, 10.0]
    labels = bin_series([-1.0, 11.0, float("nan"), "x", None], edges)
    assert labels == [None, None, None, None, None]


@pytest.mark.unit
def test_compute_bin_edges_degenerate_returns_empty():
    # <2 points, constant values, non-positive value, unknown mode -> [] (no raise).
    assert compute_bin_edges([1.0], "percentile", 4) == []
    assert compute_bin_edges([], "absolute", 2.0) == []
    assert compute_bin_edges([5.0, 5.0, 5.0], "percentile", 4) == []  # zero range
    assert compute_bin_edges([0.0, 10.0], "absolute", 0.0) == []  # width <= 0
    assert compute_bin_edges([0.0, 10.0], "percentile", 0) == []  # n_bins < 1
    assert compute_bin_edges([0.0, 10.0], "bogus", 4) == []  # unknown mode


def _binnable_df() -> pd.DataFrame:
    # 4 tracks across a wider volume range so percentile X-binning has >1 bin.
    return pd.DataFrame(
        {
            "track_id": [1, 1, 2, 2, 3, 3, 4, 4],
            "timepoint": [0, 1, 0, 1, 0, 1, 0, 1],
            "volume": [10.0, 12.0, 20.0, 22.0, 30.0, 32.0, 40.0, 42.0],
            "intensity": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        }
    )


@pytest.mark.unit
def test_build_figure_x_bin_percentile_produces_box_per_bin():
    # F68: a percentile-binned X renders an aggregated box of Y per X-bin.
    spec = ChartSpec(
        chart_type="scatter",
        x="volume",
        y="intensity",
        x_bin={"mode": "percentile", "value": 4},
    )
    fig = build_figure(_binnable_df(), spec)
    assert isinstance(fig, go.Figure)
    box_traces = [tr for tr in fig.data if isinstance(tr, go.Box)]
    assert box_traces, "expected a box trace per X-bin"
    # 4 percentile bins over 8 distinct X values -> 4 boxes (one categorical x-bin).
    x_bins = {x for tr in box_traces for x in (tr.x if tr.x is not None else [])}
    assert len(x_bins) == 4


@pytest.mark.unit
def test_build_figure_x_bin_absolute_produces_box():
    # F68: an absolute-width binned X also renders a box-per-bin aggregation.
    spec = ChartSpec(
        chart_type="line",
        x="volume",
        y="intensity",
        x_bin={"mode": "absolute", "value": 10.0},
    )
    fig = build_figure(_binnable_df(), spec)
    assert any(isinstance(tr, go.Box) for tr in fig.data)


@pytest.mark.unit
def test_build_figure_y_bin_percentile_produces_histogram():
    # F68: binning only the Y axis renders a histogram of Y over its bins.
    spec = ChartSpec(
        chart_type="scatter",
        x="timepoint",
        y="volume",
        y_bin={"mode": "percentile", "value": 4},
    )
    fig = build_figure(_binnable_df(), spec)
    assert any(isinstance(tr, go.Histogram) for tr in fig.data)


@pytest.mark.unit
def test_build_figure_bin_mode_none_is_unchanged():
    # F68: mode "none" (the default) renders exactly the unbinned chart -> no box.
    spec_default = ChartSpec(chart_type="scatter", x="timepoint", y="volume")
    fig_default = build_figure(_ts_df(), spec_default)
    spec_none = ChartSpec(
        chart_type="scatter",
        x="timepoint",
        y="volume",
        x_bin={"mode": "none"},
        y_bin={"mode": "none"},
    )
    fig_none = build_figure(_ts_df(), spec_none)
    # No aggregation: identical trace types/counts to the plain scatter.
    assert [type(tr).__name__ for tr in fig_none.data] == [type(tr).__name__ for tr in fig_default.data]
    assert not any(isinstance(tr, go.Box) for tr in fig_none.data)


@pytest.mark.unit
def test_build_figure_x_takes_precedence_when_both_axes_binned():
    # F68: when BOTH axes are binned, X wins -> a box-of-Y-per-X-bin (not a Y hist).
    spec = ChartSpec(
        chart_type="scatter",
        x="volume",
        y="intensity",
        x_bin={"mode": "percentile", "value": 4},
        y_bin={"mode": "percentile", "value": 4},
    )
    fig = build_figure(_binnable_df(), spec)
    assert any(isinstance(tr, go.Box) for tr in fig.data)
    assert not any(isinstance(tr, go.Histogram) for tr in fig.data)


@pytest.mark.unit
def test_build_figure_degenerate_bin_falls_back_to_unbinned():
    # F68: a constant binned axis (zero range) yields no usable edges -> fall back
    # to the plain chart without raising (no box trace).
    df = _ts_df().assign(constant=[5.0, 5.0, 5.0, 5.0])
    spec = ChartSpec(
        chart_type="scatter",
        x="constant",
        y="volume",
        x_bin={"mode": "percentile", "value": 4},
    )
    fig = build_figure(df, spec)  # must not raise
    assert isinstance(fig, go.Figure)
    assert not any(isinstance(tr, go.Box) for tr in fig.data)
    # Falls back to the unbinned scatter (a single Scatter data trace).
    assert any(isinstance(tr, go.Scatter) for tr in fig.data)


@pytest.mark.unit
def test_build_figure_bin_nonpositive_width_falls_back():
    # F68: an absolute bin width <= 0 is degenerate -> unbinned fallback, no raise.
    spec = ChartSpec(
        chart_type="scatter",
        x="volume",
        y="intensity",
        x_bin={"mode": "absolute", "value": 0.0},
    )
    fig = build_figure(_binnable_df(), spec)
    assert not any(isinstance(tr, go.Box) for tr in fig.data)


@pytest.mark.unit
def test_build_figure_x_bin_color_by_class_does_not_crash():
    # F68 + color: a binned X box grouped by class must render (no raise).
    cmap = {"G1": "#ff0000", "S": "#00ff00", "M": "#0000ff"}
    df = _binnable_df().assign(predicted_class=["G1", "S", "G1", "M", "S", "M", "G1", "S"])
    spec = ChartSpec(
        chart_type="scatter",
        x="volume",
        y="intensity",
        color_by="predicted_class",
        color_map=cmap,
        x_bin={"mode": "percentile", "value": 2},
    )
    fig = build_figure(df, spec)
    assert any(isinstance(tr, go.Box) for tr in fig.data)


@pytest.mark.unit
def test_pick_default_y_takes_the_2d_area_when_there_is_no_volume():
    assert pick_default_y(["timepoint", "gpu_int_mean_C0", "gpu_area_um2_C0_nuclei"]) == "gpu_area_um2_C0_nuclei"


@pytest.mark.unit
def test_pick_default_y_prefers_a_volume_over_an_area_listed_before_it():
    assert pick_default_y(["gpu_area_um2_C0", "gpu_volume_um3_C0"]) == "gpu_volume_um3_C0"
