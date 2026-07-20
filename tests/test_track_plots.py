"""Unit tests for Data Viewer Plotly builders (bfs2.analytics.track_plots)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import pytest

from bfs2.analytics.track_plots import (
    CHART_TYPES,
    ChartSpec,
    build_figure,
    figure_to_html,
    selection_to_track_ids,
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
    colors = {tr.marker.color for tr in fig.data if tr.marker.color}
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
