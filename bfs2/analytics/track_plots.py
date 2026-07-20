"""
Pure Plotly figure builders for the interactive Data Viewer.

A single :func:`build_figure` dispatcher turns a DataFrame + :class:`ChartSpec`
into a Plotly figure, supporting every chart type the Data Viewer offers
(scatter, line, line+markers, trellis small-multiples, histogram, box, violin,
bar, and the 100%-stacked class-proportion area plot).

Every builder keeps ``customdata=[track_id]`` on its traces where a per-point
track mapping exists, so clicks/lasso selections in Dash map back to track ids
via :func:`selection_to_track_ids`.

All functions here are pure (no Dash/server state) so they unit-test directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, sqrt

__all__ = [
    "CHART_TYPES",
    "ChartSpec",
    "build_figure",
    "figure_to_html",
    "selection_to_track_ids",
]

# Chart types exposed in the UI dropdown.
CHART_TYPES = (
    "scatter",
    "line",
    "line+markers",
    "trellis",
    "histogram",
    "box",
    "violin",
    "bar",
    "stacked_area",
)

# Chart types where each point maps to a track (selection -> napari works).
_SELECTABLE_TYPES = {"scatter", "line", "line+markers", "trellis"}


@dataclass
class ChartSpec:
    """Declarative description of a chart to render.

    Attributes
    ----------
    chart_type : str
        One of :data:`CHART_TYPES`.
    x, y : str
        Column names for the X axis (default ``timepoint``) and Y/feature.
    color_by : str | None
        Categorical column for color grouping (e.g. ``predicted_class``).
    facet_by : str | None
        Column to facet on for the ``trellis`` type (defaults to ``track_col``).
    track_col : str
        Column carried as ``customdata`` for selection mapping.
    nbins : int
        Histogram bin count.
    barmode : str
        Bar/histogram mode (``group``/``stack``/``overlay``).
    max_facets : int
        Cap on trellis facets (extra groups are dropped).
    color_map : dict
        Stable category->color mapping for consistent colors across reruns.
    """

    chart_type: str = "line"
    x: str = "timepoint"
    y: str = "volume"
    color_by: str | None = None
    facet_by: str | None = None
    track_col: str = "track_id"
    nbins: int = 30
    barmode: str = "group"
    max_facets: int = 20
    color_map: dict[str, str] = field(default_factory=dict)


def _normalize_color_by(color_by: str | None) -> str | None:
    if color_by in (None, "", "(none)", "None"):
        return None
    return color_by


def _custom_data(df, track_col: str) -> list[str] | None:
    """Return the custom_data spec if the track column is present."""
    return [track_col] if track_col in getattr(df, "columns", []) else None


def _empty_figure(message: str):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font={"size": 14})
    fig.update_layout(xaxis={"visible": False}, yaxis={"visible": False})
    return fig


def _color_kwargs(spec: ChartSpec, color_by: str | None) -> dict:
    if not color_by:
        return {}
    kwargs: dict = {"color": color_by}
    if spec.color_map:
        kwargs["color_discrete_map"] = spec.color_map
    return kwargs


def _build_scatter(df, spec: ChartSpec, markers: bool = True):
    import plotly.express as px

    color_by = _normalize_color_by(spec.color_by)
    fig = px.scatter(
        df,
        x=spec.x,
        y=spec.y,
        custom_data=_custom_data(df, spec.track_col),
        **_color_kwargs(spec, color_by),
    )
    return fig


def _build_line(df, spec: ChartSpec, markers: bool = False):
    import plotly.express as px

    color_by = _normalize_color_by(spec.color_by)
    line_group = spec.track_col if spec.track_col in df.columns else None
    fig = px.line(
        df,
        x=spec.x,
        y=spec.y,
        line_group=line_group,
        markers=markers,
        custom_data=_custom_data(df, spec.track_col),
        **_color_kwargs(spec, color_by),
    )
    return fig


def _build_trellis(df, spec: ChartSpec):
    import plotly.express as px

    facet = spec.facet_by or spec.track_col
    if facet not in df.columns:
        facet = spec.track_col
    color_by = _normalize_color_by(spec.color_by)

    # Cap the number of facets to keep the figure responsive.
    if facet in df.columns:
        groups = list(dict.fromkeys(df[facet].tolist()))
        if len(groups) > spec.max_facets:
            keep = set(groups[: spec.max_facets])
            df = df[df[facet].isin(keep)]
            groups = groups[: spec.max_facets]
        wrap = max(1, ceil(sqrt(max(1, len(groups)))))
    else:
        wrap = 1

    fig = px.line(
        df,
        x=spec.x,
        y=spec.y,
        facet_col=facet if facet in df.columns else None,
        facet_col_wrap=wrap,
        custom_data=_custom_data(df, spec.track_col),
        **_color_kwargs(spec, color_by),
    )
    return fig


def _build_histogram(df, spec: ChartSpec):
    import plotly.express as px

    color_by = _normalize_color_by(spec.color_by)
    fig = px.histogram(
        df,
        x=spec.y,
        nbins=spec.nbins,
        barmode=spec.barmode,
        **_color_kwargs(spec, color_by),
    )
    return fig


def _build_box(df, spec: ChartSpec):
    import plotly.express as px

    color_by = _normalize_color_by(spec.color_by)
    fig = px.box(df, x=color_by, y=spec.y, **_color_kwargs(spec, color_by))
    return fig


def _build_violin(df, spec: ChartSpec):
    import plotly.express as px

    color_by = _normalize_color_by(spec.color_by)
    fig = px.violin(df, x=color_by, y=spec.y, box=True, **_color_kwargs(spec, color_by))
    return fig


def _build_bar(df, spec: ChartSpec):
    import plotly.express as px

    color_by = _normalize_color_by(spec.color_by)
    group = color_by or (spec.track_col if spec.track_col in df.columns else spec.x)
    # Aggregate to a mean per group so bars are meaningful.
    if group in df.columns and spec.y in df.columns:
        agg = df.groupby(group, as_index=False)[spec.y].mean()
    else:
        agg = df
    fig = px.bar(agg, x=group, y=spec.y, barmode=spec.barmode, **_color_kwargs(spec, color_by))
    return fig


def _build_stacked_area(df, spec: ChartSpec):
    """Build a 100%-stacked area plot from a class-proportions frame.

    Expects columns ``x``, ``category``, ``fraction`` (as produced by
    :meth:`TrackDataStore.get_class_proportions`).
    """
    import plotly.express as px

    color_map = spec.color_map or None
    fig = px.area(
        df,
        x="x",
        y="fraction",
        color="category",
        color_discrete_map=color_map,
        groupnorm="fraction",
    )
    fig.update_layout(yaxis={"tickformat": ".0%", "title": "fraction"}, xaxis={"title": spec.x})
    return fig


_DISPATCH = {
    "scatter": lambda df, spec: _build_scatter(df, spec),
    "line": lambda df, spec: _build_line(df, spec, markers=False),
    "line+markers": lambda df, spec: _build_line(df, spec, markers=True),
    "trellis": _build_trellis,
    "histogram": _build_histogram,
    "box": _build_box,
    "violin": _build_violin,
    "bar": _build_bar,
    "stacked_area": _build_stacked_area,
}


def build_figure(df, spec: ChartSpec):
    """Build a Plotly figure for ``spec`` from ``df``.

    Returns an informative empty figure when ``df`` is empty. Raises
    ``ValueError`` for an unknown ``chart_type``.
    """
    if spec.chart_type not in _DISPATCH:
        raise ValueError(f"Unknown chart_type '{spec.chart_type}'. Valid types: {', '.join(CHART_TYPES)}.")
    if df is None or len(df) == 0:
        return _empty_figure("No data for the current selection.")
    fig = _DISPATCH[spec.chart_type](df, spec)
    fig.update_layout(margin={"l": 50, "r": 20, "t": 40, "b": 40}, legend_title_text=spec.color_by or "")
    if spec.chart_type in _SELECTABLE_TYPES:
        fig.update_layout(dragmode="select")
    return fig


def figure_to_html(fig) -> str:
    """Render a figure to a standalone interactive HTML document (CDN Plotly)."""
    return fig.to_html(include_plotlyjs="cdn", full_html=True)


def selection_to_track_ids(selected_data: dict | None) -> list[int]:
    """Extract track ids from a Dash ``selectedData``/``clickData`` payload.

    Parses ``points[].customdata[0]`` (where builders place the track id),
    returning a sorted, de-duplicated list. Robust to missing/None payloads.
    """
    if not selected_data:
        return []
    points = selected_data.get("points") or []
    ids: set[int] = set()
    for pt in points:
        cd = pt.get("customdata") if isinstance(pt, dict) else None
        if not cd:
            continue
        value = cd[0] if isinstance(cd, (list, tuple)) else cd
        try:
            ids.add(int(value))
        except (TypeError, ValueError):
            continue
    return sorted(ids)
