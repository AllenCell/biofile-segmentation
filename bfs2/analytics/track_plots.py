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

from dataclasses import dataclass, field, replace
from math import ceil

__all__ = [
    "CHART_TYPES",
    "ChartSpec",
    "add_fit_overlay",
    "bin_series",
    "build_figure",
    "build_scatter3d",
    "compute_bin_edges",
    "figure_to_html",
    "pick_default_y",
    "selection_to_track_ids",
    "short_axis_label",
]

# Chart types exposed in the UI dropdown.
CHART_TYPES = (
    "scatter",
    "line",
    "line+markers",
    "trellis",
    "scatter3d",
    "histogram",
    "box",
    "violin",
    "bar",
    "stacked_area",
)

# Chart types where each point maps to a track (selection -> napari works).
_SELECTABLE_TYPES = {"scatter", "line", "line+markers", "trellis", "scatter3d"}
# Chart types that draw one path per track (see build_figure's untracked fallback).
_PER_TRACK_TYPES = ("line", "line+markers", "trellis")

# Cap on per-track trajectory traces drawn in the 3D scatter (F26). One Scatter3d
# trace per track, so an unbounded count would hang the browser on large datasets;
# an explicit track selection narrows the frame below this.
_MAX_3D_TRAJECTORY_TRACKS = 150

# Cap on the grey unselected-centroids overlay points (one trace, downsampled) so
# the context layer can't balloon the figure on a dense scene.
_MAX_UNSELECTED_3D_POINTS = 4000

# When coloring by track_id, suppress the per-track legend above this many tracks
# (one proxy trace per track would otherwise flood the legend).
_MAX_TRACK_LEGEND = 12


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
    trellis_cols : int
        Fixed number of columns in the trellis grid. Panels keep a constant
        size; extra facets extend the figure DOWNWARD (the right-pane scroll
        reveals them) rather than being compressed to fit.
    panel_height : int
        Per-panel height in pixels for the trellis grid. The figure height is
        ``ceil(n_facets / trellis_cols) * panel_height`` so panels never shrink.
    color_map : dict
        Stable category->color mapping for consistent colors across reruns.
    y_extra : tuple[str, ...]
        Additional feature columns to overlay alongside :attr:`y` (one extra
        trace each) on the line/scatter builders. Empty (default) = single Y.
    dual_axis : bool
        When exactly two total Y columns are plotted (``y`` plus one in
        ``y_extra``), place the second on a secondary right-side y-axis.
    marker_size : int
        Marker diameter (px) for line/scatter/trellis data-trace markers.
    anim_timepoint : int | None
        When set (F17 time playback) AND the 3D-scatter input frame carries a
        ``timepoint`` column, :func:`build_scatter3d` plots one marker per OBJECT
        at that timepoint instead of the per-track mean centroid, so the app can
        step/play through time. ``None`` (default) keeps the per-track-mean mode.
    x_time_interval_min : float | None
        Minutes-per-frame for the timelapse (F32). When set AND :attr:`x` is
        ``"timepoint"``, the line/scatter/trellis builders scale X by this
        interval (and :attr:`x_time_unit`) instead of the raw frame index.
        ``None`` (default) keeps frames. The hover/selection ``customdata``
        timepoint slot stays the integer FRAME index regardless (so
        selection/click logic is unaffected by the unit).
    x_time_unit : str
        Time unit for the ``timepoint`` X axis (F49): one of ``"frames"``
        (default), ``"minutes"``, ``"hours"``. With an interval set and
        :attr:`x` ``"timepoint"``: ``"minutes"`` plots
        ``timepoint * x_time_interval_min`` ("Time (min)"); ``"hours"`` plots
        ``timepoint * x_time_interval_min / 60`` ("Time (h)"); ``"frames"``
        leaves the frame index unchanged. The unit only takes effect when an
        interval is supplied; ``"frames"`` (or no interval) keeps frames.
    x_label : str | None
        Optional X-axis title override. When ``None`` the builders use
        :attr:`x` (or "Time (min)" when minutes scaling is active).
    fill_height : bool
        When ``True`` (F60), height-bearing builders (the trellis) omit the
        fixed ``rows * panel_height`` and instead autosize to 100% of the
        containing element, so a maximized panel (e.g. a 1-facet trellis
        filtered to one track) fills the window instead of staying small.
        ``False`` (default) keeps the fixed-per-panel grid height.
    x_bin, y_bin : dict
        Per-axis binning spec (F68): ``{"mode": "none"|"percentile"|"absolute",
        "value": <n bins | width>}``. ``"none"`` (default ``{"mode": "none"}``)
        leaves that axis continuous/unchanged. ``"percentile"`` cuts the axis
        into ``value`` equal-count quantile bins; ``"absolute"`` cuts it into
        fixed-``value``-width bins (:func:`compute_bin_edges`). When the X axis is
        binned, :func:`build_figure` renders an aggregated **box of Y per X-bin**
        (one box per bin); when only the Y axis is binned it renders a **histogram
        of Y** over its bins. X takes precedence if both are binned. Degenerate
        input (constant values, <2 points, ``value <= 0``) falls back to the
        unbinned chart without raising.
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
    trellis_cols: int = 6
    panel_height: int = 220
    color_map: dict[str, str] = field(default_factory=dict)
    y_extra: tuple[str, ...] = ()
    dual_axis: bool = False
    marker_size: int = 6
    anim_timepoint: int | None = None
    x_time_interval_min: float | None = None
    x_time_unit: str = "frames"
    x_label: str | None = None
    fill_height: bool = False
    x_bin: dict = field(default_factory=lambda: {"mode": "none"})
    y_bin: dict = field(default_factory=lambda: {"mode": "none"})
    # Optional grey "context" overlay (scatter3d): a DataFrame of the UNSELECTED
    # tracks' centroids, drawn behind the colored selection at this opacity.
    unselected_df: object | None = None
    unselected_opacity: float = 0.3


def _normalize_color_by(color_by: str | None) -> str | None:
    if color_by in (None, "", "(none)", "None"):
        return None
    return color_by


def _custom_data(df, track_col: str) -> list[str] | None:
    """Return the custom_data spec if the track column is present."""
    return [track_col] if track_col in getattr(df, "columns", []) else None


def _track_ids_all_null(df, spec: ChartSpec) -> bool:
    """True when ``df`` has a track column but no row carries a track id (untracked objects)."""
    return spec.track_col in getattr(df, "columns", []) and bool(df[spec.track_col].isna().all())


def _customdata_rows(df, spec: ChartSpec, ycol: str):
    """Build a per-point 2D customdata array of rows for hover/selection.

    Each row is ``[track_id, timepoint, predicted_class, primary_y_value]``.
    ``track_id`` is always at index 0 (so :func:`selection_to_track_ids` keeps
    working); any column that is absent is filled with ``None`` so the row shape
    stays constant. Returns ``None`` when the track column is absent (no
    selection mapping is possible).
    """
    cols = getattr(df, "columns", [])
    if spec.track_col not in cols:
        return None
    tids = df[spec.track_col].tolist()
    # The hover/menu "timepoint" slot must always be the real timepoint, even
    # when the X axis is a different feature (e.g. volume).
    if "timepoint" in cols:
        times = df["timepoint"].tolist()
    elif spec.x in cols:
        times = df[spec.x].tolist()
    else:
        times = [None] * len(tids)
    color_by = _normalize_color_by(spec.color_by)
    if color_by and color_by in cols:
        classes = df[color_by].tolist()
    else:
        classes = [None] * len(tids)
    yvals = df[ycol].tolist() if ycol in cols else [None] * len(tids)
    return [list(row) for row in zip(tids, times, classes, yvals, strict=False)]


# hovertemplate referencing the per-point customdata row built above.
_HOVERTEMPLATE = (
    "Track %{customdata[0]}<br>t=%{customdata[1]}<br>class=%{customdata[2]}<br>%{yaxis.title.text}=%{y}<extra></extra>"
)


def _effective_time_unit(spec: ChartSpec) -> str:
    """Resolve the active time unit for the ``timepoint`` X axis (F49).

    Returns ``"frames"``, ``"minutes"``, or ``"hours"``. Time scaling applies
    ONLY to a ``timepoint`` X axis with an interval set; without an interval (or
    on a non-timepoint X axis) the unit is always ``"frames"`` so the raw column
    is plotted. With an interval set, ``"minutes"``/``"hours"`` scale and label
    accordingly, while ``"frames"`` keeps the raw frame index.

    Back-compat (F32): the dataclass default ``x_time_unit="frames"`` is treated
    as minutes when an interval is present, preserving the original
    interval-only-means-minutes behavior; pass ``"hours"`` for hours.
    """
    if spec.x != "timepoint" or not spec.x_time_interval_min:
        return "frames"
    if spec.x_time_unit == "hours":
        return "hours"
    if spec.x_time_unit == "minutes":
        return "minutes"
    # Default ("frames") with an interval present == legacy F32 minutes scaling.
    return "minutes"


def _x_in_minutes(spec: ChartSpec) -> bool:
    """True when the X axis should be plotted in minutes (F32/F49)."""
    return _effective_time_unit(spec) == "minutes"


def _x_series(df, spec: ChartSpec):
    """Return the X series to plot for ``spec`` (F32/F49 time scaling applied).

    On a ``timepoint`` X axis with an interval, the frame index is scaled by the
    effective time unit (:func:`_effective_time_unit`): minutes multiply by
    ``spec.x_time_interval_min``; hours additionally divide by 60. Otherwise the
    raw ``spec.x`` column is returned unchanged.
    """
    series = df[spec.x]
    unit = _effective_time_unit(spec)
    if unit == "minutes":
        return series * float(spec.x_time_interval_min)
    if unit == "hours":
        return series * float(spec.x_time_interval_min) / 60.0
    return series


def short_axis_label(name: str, max_len: int = 28) -> str:
    """Shorten a long column name to a readable axis title (F43/F44).

    Long feature names (e.g.
    ``gpu_volume_um3_C1_nuclei_FixedOffsetCorrected_Denoised_Crop``) overflow and
    clip the axis. This keeps the meaningful HEAD of the name and appends an
    ellipsis so the title fits the plot window; the full name still lives in the
    hover/customdata, so no detail is lost. Names at or under ``max_len`` (and
    empty/non-string inputs) are returned unchanged.
    """
    text = str(name)
    if max_len <= 1 or len(text) <= max_len:
        return text
    # Reserve one character for the ellipsis so the result never exceeds max_len.
    return text[: max_len - 1] + "…"


def _x_axis_title(spec: ChartSpec) -> str:
    """X-axis title for ``spec`` (explicit override > time-unit label > column)."""
    if spec.x_label:
        return short_axis_label(spec.x_label)
    unit = _effective_time_unit(spec)
    if unit == "minutes":
        return "Time (min)"
    if unit == "hours":
        return "Time (h)"
    return short_axis_label(spec.x)


def add_class_legend(fig, color_map: dict[str, str], classes) -> None:
    """Add one invisible legend-proxy marker trace per class value (in place).

    Because class is conveyed via per-point marker color (a color *list*), Plotly
    emits no legend entries. These zero-data ``go.Scatter`` proxies supply a
    stable class->color legend without affecting the plotted data. Classes are
    drawn in ``color_map`` insertion order (restricted to those present).
    """
    import plotly.graph_objects as go

    present = {str(c) for c in classes}
    for cls, color in color_map.items():
        key = str(cls)
        if key not in present:
            continue
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"color": color, "size": 10},
                name=key,
                showlegend=True,
                legendgroup=key,
                hoverinfo="skip",
            )
        )


def _y_columns(df, spec: ChartSpec) -> list[str]:
    """Ordered, de-duplicated Y columns present in ``df`` (primary first)."""
    cols = [spec.y, *spec.y_extra]
    seen: set[str] = set()
    out: list[str] = []
    for c in cols:
        if c and c not in seen and c in getattr(df, "columns", []):
            seen.add(c)
            out.append(c)
    return out


# Dark theme applied to every figure so the dashboard reads as one polished UI.
_PAPER_BG = "#0f1117"
_PLOT_BG = "#161a23"
_GRID = "#2a2f3a"
_FONT = "#e6e8ee"


def _apply_theme(fig):
    """Apply the shared dark theme + sensible spacing to any figure (in place)."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=_PAPER_BG,
        plot_bgcolor=_PLOT_BG,
        font={"color": _FONT, "family": "Inter, system-ui, sans-serif", "size": 13},
        # A modest bottom margin (F61) leaves room for the X-axis title without
        # eating short grid panels; automargin (below) expands it further when a
        # long/rotated label actually needs it, including in small multi-panel
        # views where a large fixed margin would otherwise crowd out the plot.
        margin={"l": 56, "r": 24, "t": 48, "b": 56},
        hoverlabel={"bgcolor": "#1f2530", "font_size": 12},
        legend={"bgcolor": "rgba(0,0,0,0)"},
    )
    # 3D (scene) figures have no 2D cartesian axes — calling update_xaxes/yaxes
    # would CREATE empty xaxis/yaxis that overlap the scene domain, so skip them
    # for any figure carrying a Scatter3d trace.
    import plotly.graph_objects as go

    if not any(isinstance(tr, go.Scatter3d) for tr in fig.data):
        # automargin (F43/F44): the axis area grows to fit its title so a long Y
        # label (left) or the X title (bottom) is never clipped/overflowed.
        fig.update_xaxes(gridcolor=_GRID, zerolinecolor=_GRID, automargin=True)
        fig.update_yaxes(gridcolor=_GRID, zerolinecolor=_GRID, automargin=True)
    return fig


def _empty_figure(message: str):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, font={"size": 15, "color": _FONT})
    fig.update_layout(xaxis={"visible": False}, yaxis={"visible": False})
    return _apply_theme(fig)


def _color_kwargs(spec: ChartSpec, color_by: str | None) -> dict:
    if not color_by:
        return {}
    kwargs: dict = {"color": color_by}
    if spec.color_map:
        kwargs["color_discrete_map"] = spec.color_map
    return kwargs


# Fallback marker color for category values not present in the color map (e.g. a
# NULL/NaN predicted_class from the predictions LEFT JOIN). Never emit ``None``
# into a Plotly marker color list — Plotly rejects it and the whole chart errors.
_UNMAPPED_MARKER_COLOR = "#9aa0a8"


def _marker_colors(df, color_by: str | None, color_map: dict[str, str]):
    """Return a per-point color list (mapped via ``color_map``) or ``None``.

    Values missing from ``color_map`` map to :data:`_UNMAPPED_MARKER_COLOR`
    rather than ``None`` so a partially-mapped column (or NaN class) cannot make
    Plotly raise on an invalid marker color.
    """
    if not color_by or color_by not in getattr(df, "columns", []):
        return None
    if not color_map:
        return None
    return [color_map.get(str(v), _UNMAPPED_MARKER_COLOR) for v in df[color_by].tolist()]


def _maybe_dual_axis(fig, spec: ChartSpec, y_cols: list[str]) -> None:
    """Place the second feature's trace(s) on a secondary right-side axis (F42).

    Activates only when exactly two total Y columns are plotted (``y`` plus one
    in ``y_extra``) and ``dual_axis`` is set. The second feature may be SPLIT into
    one trace per track in the per-track line builder, so EVERY trace named for
    the second feature is moved to ``yaxis="y2"`` (not just the first), and a
    secondary axis is configured overlaying the primary on the right. Axis titles
    use :func:`short_axis_label` (F43) and ``automargin`` so a long feature name
    on either side fits the plot window.
    """
    if spec.dual_axis and len(y_cols) == 2:
        for tr in fig.data:
            if getattr(tr, "name", None) == y_cols[1]:
                tr.update(yaxis="y2")
        fig.update_layout(
            yaxis={"title": short_axis_label(y_cols[0]), "automargin": True},
            yaxis2={
                "title": short_axis_label(y_cols[1]),
                "overlaying": "y",
                "side": "right",
                "showgrid": False,
                "automargin": True,
            },
        )


def _build_scatter(df, spec: ChartSpec, markers: bool = True):
    import plotly.graph_objects as go

    color_by = _normalize_color_by(spec.color_by)
    y_cols = _y_columns(df, spec) or [spec.y]
    colors = _marker_colors(df, color_by, spec.color_map)
    class_colored = bool(color_by and spec.color_map)

    fig = go.Figure()
    multi = len(y_cols) > 1
    for ycol in y_cols:
        marker = {"size": spec.marker_size}
        # In multi-Y mode each feature is its own trace with a default color the
        # feature legend labels; class-coloring the points there would make the
        # legend swatch disagree with the marker colors. Class-color only single-Y.
        if colors is not None and not multi:
            marker["color"] = colors
        customdata = _customdata_rows(df, spec, ycol)
        fig.add_trace(
            go.Scatter(
                x=_x_series(df, spec),
                y=df[ycol],
                mode="markers",
                name=ycol,
                marker=marker,
                customdata=customdata,
                hovertemplate=_HOVERTEMPLATE if customdata is not None else None,
                showlegend=multi,
            )
        )
    fig.update_layout(xaxis={"title": _x_axis_title(spec)}, yaxis={"title": short_axis_label(y_cols[0])})
    _maybe_dual_axis(fig, spec, y_cols)
    if class_colored and not multi:
        add_class_legend(fig, spec.color_map, df[color_by].tolist())
    return fig


def _build_line(df, spec: ChartSpec, markers: bool = False):
    """Build a per-track line plot.

    Each *track* is rendered as one continuous path ordered by ``x`` so that a
    track which changes class over time never produces disconnected, out-of-order
    "jumping" segments. Class is conveyed via per-point marker color (when a
    ``color_map`` is supplied) instead of by splitting a track's path across
    color traces. Extra Y features (``y_extra``) add one path per track each.
    """
    import plotly.graph_objects as go

    color_by = _normalize_color_by(spec.color_by)
    y_cols = _y_columns(df, spec) or [spec.y]
    mode = "lines+markers" if markers else "lines"
    has_track = spec.track_col in df.columns
    # Class is conveyed via per-point marker color, which is invisible in pure
    # "lines" mode — enable markers when a class color map is active so "color by
    # class" actually shows on a plain line chart.
    class_colored = bool(color_by and spec.color_map)
    if class_colored and mode == "lines":
        mode = "lines+markers"

    # One continuous, x-ordered path per track keeps lines from connecting
    # points out of timepoint order (the class-change zigzag bug).
    if has_track:
        groups = [(tid, g.sort_values(spec.x)) for tid, g in df.groupby(spec.track_col, sort=False)]
    else:
        groups = [(None, df.sort_values(spec.x))]

    fig = go.Figure()
    multi_y = len(y_cols) > 1
    # In multi-Y mode label by feature, but show only ONE legend entry per feature
    # (not one per feature x track), so the legend stays readable.
    legend_shown: set[str] = set()
    for ycol in y_cols:
        for tid, g in groups:
            colors = _marker_colors(g, color_by, spec.color_map)
            customdata = _customdata_rows(g, spec, ycol) if has_track else None
            marker = {"size": spec.marker_size}
            # Class-color points only in single-Y mode; in multi-Y the feature
            # legend labels each trace's own color (see _build_scatter note).
            if colors is not None and not multi_y:
                marker["color"] = colors
            name = ycol if multi_y else (f"{spec.track_col} {tid}" if tid is not None else ycol)
            show = multi_y and ycol not in legend_shown
            fig.add_trace(
                go.Scatter(
                    x=_x_series(g, spec),
                    y=g[ycol],
                    mode=mode,
                    name=name,
                    marker=marker,
                    customdata=customdata,
                    hovertemplate=_HOVERTEMPLATE if customdata is not None else None,
                    showlegend=show,
                    legendgroup=ycol,
                )
            )
            if show:
                legend_shown.add(ycol)
    fig.update_layout(xaxis={"title": _x_axis_title(spec)}, yaxis={"title": short_axis_label(y_cols[0])})
    _maybe_dual_axis(fig, spec, y_cols)
    # When class is the color (single-Y class coloring), add legend proxies so the
    # per-point marker colors are labeled. Skip in multi-Y mode (feature legend wins).
    if class_colored and not multi_y:
        add_class_legend(fig, spec.color_map, df[color_by].tolist())
    return fig


def _build_trellis(df, spec: ChartSpec):
    """Build a faceted small-multiples line plot, one subplot per facet group.

    Mirrors :func:`_build_line`: within each facet, every *track* is drawn as one
    continuous path ordered by ``x`` so a track that changes class over time never
    splits into multiple disconnected/zigzag line traces. Class is conveyed via
    per-point marker color (when a ``color_map`` is supplied), not by splitting the
    path across color traces. Facets are capped at ``spec.max_facets`` and wrapped
    into a grid like the previous ``facet_col_wrap`` layout.
    """
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    facet = spec.facet_by or spec.track_col
    if facet not in df.columns:
        facet = spec.track_col
    color_by = _normalize_color_by(spec.color_by)
    has_track = spec.track_col in df.columns
    has_facet = facet in df.columns
    # Per-point marker color (class) is invisible in pure "lines" mode; enable
    # markers when a class color map is active, exactly like _build_line.
    mode = "lines+markers" if bool(color_by and spec.color_map) else "lines"

    if has_facet:
        # Drop NaN/None facet values entirely: a NULLABLE facet column (e.g.
        # predicted_class is NULL for objects with no prediction via LEFT JOIN)
        # would otherwise allocate a wasted empty NaN facet, and `df[facet] == NaN`
        # never matches (NaN != NaN) so every NULL-class row would be silently
        # dropped from the plot. Excluding NaN from the facet list keeps all
        # non-NaN rows and never allocates an empty NaN subplot.
        facet_values = [v for v in dict.fromkeys(df[facet].tolist()) if not pd.isna(v)]
        if len(facet_values) > spec.max_facets:
            facet_values = facet_values[: spec.max_facets]
        df = df[df[facet].isin(set(facet_values))]
    else:
        facet_values = [None]

    n = len(facet_values)
    # Adaptive column count (F52): cap at spec.trellis_cols but never use more
    # columns than facets, so filtering to 1-2 tracks fills the window (1 facet ->
    # 1 column, 2 facets -> 2 columns) instead of leaving tiny panels in a wide
    # fixed grid. Above trellis_cols facets it still caps at trellis_cols and
    # extends the figure DOWNWARD (the right-pane vertical scroll reveals the
    # extra rows); the per-panel height stays constant so panels never compress.
    cols = max(1, min(spec.trellis_cols, n))
    rows = max(1, ceil(n / cols))
    titles = [f"{facet}={v}" for v in facet_values] if has_facet else None
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles)

    for idx, fval in enumerate(facet_values):
        row = idx // cols + 1
        col = idx % cols + 1
        sub = df[df[facet] == fval] if has_facet else df
        # F9: within EACH facet, group strictly by track_id and draw ONE
        # continuous x-sorted line per track. Faceting by a non-track column
        # (e.g. predicted_class) puts many tracks in one facet; grouping by
        # track here guarantees a line never connects points across DIFFERENT
        # tracks. (Faceting by track_id is the default and stays one line/facet.)
        if has_track:
            groups = [(tid, g.sort_values(spec.x)) for tid, g in sub.groupby(spec.track_col, sort=False)]
        else:
            groups = [(None, sub.sort_values(spec.x))]
        for tid, g in groups:
            colors = _marker_colors(g, color_by, spec.color_map)
            customdata = _customdata_rows(g, spec, spec.y) if has_track else None
            marker = {"size": spec.marker_size}
            if colors is not None:
                marker["color"] = colors
            fig.add_trace(
                go.Scatter(
                    x=_x_series(g, spec),
                    y=g[spec.y],
                    mode=mode,
                    name=f"{spec.track_col} {tid}" if tid is not None else spec.y,
                    marker=marker,
                    customdata=customdata,
                    hovertemplate=_HOVERTEMPLATE if customdata is not None else None,
                    showlegend=False,
                ),
                row=row,
                col=col,
            )
    # F32/F49/F53: label every facet's shared X axis honoring the selected time
    # unit (minutes/hours when scaling is active) — exactly like the line/scatter
    # builders, since the traces above already use _x_series for their x values.
    fig.update_xaxes(title_text=_x_axis_title(spec))
    # Class coloring uses per-point marker colors with no native legend; add proxies.
    if bool(color_by and spec.color_map):
        add_class_legend(fig, spec.color_map, df[color_by].tolist())
    # F13: fixed per-panel height. The figure height grows with the row count so
    # each panel keeps a constant size (panels never compress); extra rows extend
    # the figure downward for the right-pane scroll to reveal.
    # F60: when fill_height is set (a maximized panel) drop the fixed pixel height
    # and let the figure autosize to 100% of its container, so a maximized
    # 1-facet trellis fills the window instead of keeping the small fixed height.
    # Also fill when the grid collapses to a single row (e.g. a single-track
    # filter, rows == 1): with adaptive cols the lone facet already spans the full
    # width, so autosizing makes it fill the panel HEIGHT too instead of sitting
    # as a short fixed band. Multi-row grids keep the fixed height so extra facets
    # extend downward for the right-pane scroll (the F13 contract above).
    # F56: left-click-drag PANS the trellis (translate up/down/left/right),
    # complementing scroll-zoom; box/lasso stay reachable via the modebar.
    # F57: clickmode "event+select" keeps a single click emitting clickData (so a
    # click in a trellis subplot maps back to a track via selection_to_track_ids)
    # even though left-drag pans — without it the pan dragmode swallows the click.
    if spec.fill_height or rows <= 1:
        fig.update_layout(autosize=True, height=None, dragmode="pan", clickmode="event+select")
    else:
        fig.update_layout(height=rows * spec.panel_height, dragmode="pan", clickmode="event+select")
    return fig


def build_scatter3d(df, spec: ChartSpec):
    """Build a 3D spatial scatter of track centroids (Plotly ``Scatter3d``).

    X/Y/Z are taken from the centroid columns ``centroid_x``/``centroid_y``/
    ``centroid_z`` when present (as produced by
    :meth:`TrackDataStore.get_track_centroids_3d`), otherwise falling back to
    ``spec.x``/``spec.y`` plus the first remaining centroid-like column for Z.
    Class is conveyed per-point via ``spec.color_map`` (no ``None`` colors), and
    ``customdata[0]`` is the track id so clicks map back to tracks via
    :func:`selection_to_track_ids`.

    Three modes:

    - **Per-track mean (default)**: ``spec.anim_timepoint is None`` and the frame
      has no ``timepoint`` column. One marker per row — typically the per-track
      mean centroid produced by the data layer. A single point per track has no
      path, so this is a markers-only trace (no spurious line).
    - **Per-timepoint trajectories (F26)**: ``spec.anim_timepoint is None`` AND the
      frame carries a ``timepoint`` column (one row per object per timepoint). The
      centroids of the SAME track are connected into one continuous
      ``lines+markers`` ``Scatter3d`` trace per track, ordered by timepoint, so the
      track's spatial path is visible. Lines never connect points across different
      tracks (each track is its own trace).
    - **At-timepoint playback (F17)**: ``spec.anim_timepoint`` is set AND the frame
      has a ``timepoint`` column. The frame is restricted to that timepoint, so
      each OBJECT alive at time ``t`` gets one marker (markers-only — a single
      timepoint is one point per track, no path to draw).

    Hover (F27): the 3D trace gets its OWN hovertemplate (NOT the shared 2D
    ``_HOVERTEMPLATE``) so it never renders ``t=null`` in mean mode. ``customdata``
    is ``[track_id, timepoint]`` when a timepoint exists and ``[track_id]`` in mean
    mode; the timepoint line is only shown when present. ``customdata[0]`` is always
    the track id so clicks map back to tracks via :func:`selection_to_track_ids`.
    """
    import plotly.graph_objects as go

    cols = list(getattr(df, "columns", []))
    color_by = _normalize_color_by(spec.color_by)

    # F17 time playback: when a timepoint is requested and the frame carries a
    # per-object timepoint column, restrict to that timepoint so each object
    # alive at time t gets one marker (instead of the per-track mean centroid).
    if spec.anim_timepoint is not None and "timepoint" in cols:
        df = df[df["timepoint"] == spec.anim_timepoint]
        cols = list(getattr(df, "columns", []))

    def _pick(axis: str, fallback: str | None) -> str | None:
        name = f"centroid_{axis}"
        if name in cols:
            return name
        if fallback and fallback in cols:
            return fallback
        return None

    xcol = _pick("x", spec.x)
    ycol = _pick("y", spec.y)
    # Z prefers centroid_z, else the first centroid-like column not already used.
    zcol = "centroid_z" if "centroid_z" in cols else None
    if zcol is None:
        # taken_cols, not `used`: the context-track budget below counts points
        # into an int named `used`, and one name cannot be both.
        taken_cols = {xcol, ycol}
        zcol = next((c for c in cols if "centroid" in c.lower() and c not in taken_cols), None)
    if not xcol or not ycol or not zcol:
        return _empty_figure("Need 3D centroid columns (x/y/z) for the spatial scatter.")

    # F26: draw one continuous trajectory per track (lines+markers, ordered by
    # timepoint) ONLY when the frame spans multiple timepoints — i.e. per-timepoint
    # mode with a timepoint column and no single-timepoint restriction. In mean
    # mode or at-timepoint playback each track is a single point, so a line is
    # meaningless: fall back to one markers-only trace.
    trajectory_mode = "timepoint" in cols and spec.anim_timepoint is None and spec.track_col in cols

    fig = go.Figure()
    # Grey context overlay (drawn FIRST so it sits behind the colored selection):
    # the unselected tracks' centroids as one downsampled, non-selectable
    # (customdata=None), no-legend markers trace at spec.unselected_opacity.
    udf = getattr(spec, "unselected_df", None)
    if udf is not None and len(getattr(udf, "index", [])) and {xcol, ycol, zcol} <= set(getattr(udf, "columns", [])):
        ucols = set(getattr(udf, "columns", []))
        if "timepoint" in ucols and spec.track_col in ucols:
            # Grey context as connecting LINES per track, drawn as a SINGLE Scatter3d
            # trace with a None separator between tracks: the line never bridges two
            # tracks, and the browser draws ONE trace (not thousands), so 3D zoom
            # stays fast. Capped by WHOLE tracks to a ~4000-point budget (each shown
            # track keeps its full path); excess context tracks are dropped.
            gx: list = []
            gy: list = []
            gz: list = []
            used = 0
            for _tid, g in udf.groupby(spec.track_col, sort=False):
                if used >= _MAX_UNSELECTED_3D_POINTS:
                    break
                g = g.sort_values("timepoint")
                gx.extend(g[xcol].tolist())
                gx.append(None)
                gy.extend(g[ycol].tolist())
                gy.append(None)
                gz.extend(g[zcol].tolist())
                gz.append(None)
                used += len(g)
            fig.add_trace(
                go.Scatter3d(
                    x=gx,
                    y=gy,
                    z=gz,
                    mode="lines+markers",
                    line={"color": "lightgrey", "width": 1},
                    marker={"size": max(1, spec.marker_size - 3), "color": "lightgrey"},
                    opacity=float(spec.unselected_opacity),
                    customdata=None,
                    hoverinfo="skip",
                    showlegend=False,
                    name="unselected",
                )
            )
        else:
            # Mean-centroid context (one point per track): markers only, no path.
            if len(udf) > _MAX_UNSELECTED_3D_POINTS:
                udf = udf.iloc[:: max(1, len(udf) // _MAX_UNSELECTED_3D_POINTS)]
            fig.add_trace(
                go.Scatter3d(
                    x=udf[xcol],
                    y=udf[ycol],
                    z=udf[zcol],
                    mode="markers",
                    marker={"size": max(2, spec.marker_size - 2), "color": "lightgrey"},
                    opacity=float(spec.unselected_opacity),
                    customdata=None,
                    hoverinfo="skip",
                    showlegend=False,
                    name="unselected",
                )
            )
    if trajectory_mode:
        # One lines+markers trace per track, points ordered by timepoint. Grouping
        # by track guarantees a line NEVER connects points across different tracks.
        # Cap the number of trajectory traces so a large experiment (thousands of
        # tracks) can't emit thousands of Scatter3d traces and hang the browser;
        # an explicit track selection (FilterSpec) already narrows the frame.
        total_tracks = int(df[spec.track_col].nunique())
        drawn = 0
        for _tid, g in df.groupby(spec.track_col, sort=False):
            if drawn >= _MAX_3D_TRAJECTORY_TRACKS:
                break
            g = g.sort_values("timepoint")
            _add_scatter3d_trace(fig, g, spec, xcol, ycol, zcol, color_by, mode="lines+markers")
            drawn += 1
        if total_tracks > drawn:
            fig.add_annotation(
                text=f"Showing {drawn} of {total_tracks} tracks — select fewer to see all",
                showarrow=False,
                xref="paper",
                yref="paper",
                x=0.0,
                y=1.0,
                font={"size": 12, "color": _FONT},
            )
    else:
        _add_scatter3d_trace(fig, df, spec, xcol, ycol, zcol, color_by, mode="markers")

    # uirevision keeps the user's camera (rotation/zoom) across figure updates —
    # critical during time playback, where a new figure is returned every tick and
    # would otherwise snap the 3D view back to the default angle each frame.
    # F57: clickmode "event+select" makes a single click on a 3D marker emit
    # clickData, so a click resolves to a track via selection_to_track_ids
    # (customdata[0] is the track id) — Plotly 3D has no box/lasso, so click is
    # the only selection path.
    fig.update_layout(
        scene={"xaxis_title": xcol, "yaxis_title": ycol, "zaxis_title": zcol},
        uirevision="bfs-scatter3d",
        clickmode="event+select",
    )
    # Guard the legend on the column being present: the centroid query may not
    # carry color_by (e.g. predicted_class), and df[color_by] would KeyError.
    # Use 3D (Scatter3d) legend proxies, NOT the 2D add_class_legend: 2D proxies
    # would add an empty cartesian xaxis/yaxis subplot that overlaps the 3D scene.
    if color_by and spec.color_map and color_by in cols:
        # Coloring by track_id can mean thousands of values — one legend proxy per
        # track would flood the legend, so suppress it above the cap (the per-point
        # colors still apply; only the key is hidden).
        n_present = int(df[color_by].nunique())
        if not (color_by == spec.track_col and n_present > _MAX_TRACK_LEGEND):
            _add_class_legend_3d(fig, spec.color_map, df[color_by].tolist())
    return fig


def _add_class_legend_3d(fig, color_map: dict[str, str], classes) -> None:
    """Add one Scatter3d legend-proxy trace per present class (in place).

    The 3D analogue of :func:`add_class_legend`: zero-data ``Scatter3d`` markers
    so the class->color key lives in the SAME 3D scene, without introducing a 2D
    cartesian subplot that would overlap the scene.
    """
    import plotly.graph_objects as go

    present = {str(c) for c in classes}
    for cls, color in color_map.items():
        key = str(cls)
        if key not in present:
            continue
        fig.add_trace(
            go.Scatter3d(
                x=[None],
                y=[None],
                z=[None],
                mode="markers",
                marker={"color": color, "size": 6},
                name=key,
                showlegend=True,
                hoverinfo="skip",
            )
        )


def _scatter3d_customdata(df, track_col: str):
    """Build the 3D ``customdata`` rows (F27): ``[track_id, timepoint?]``.

    ``customdata[0]`` is always the track id (preserving the selection contract).
    A ``timepoint`` value is appended ONLY when the frame carries a ``timepoint``
    column, so the 3D hovertemplate can omit the time line in per-track-mean mode
    rather than rendering ``t=null``. Returns ``None`` when the track column is
    absent (no selection mapping possible).
    """
    cols = getattr(df, "columns", [])
    if track_col not in cols:
        return None
    tids = df[track_col].tolist()
    if "timepoint" in cols:
        times = df["timepoint"].tolist()
        return [[tid, t] for tid, t in zip(tids, times, strict=False)]
    return [[tid] for tid in tids]


# 3D hovertemplate WITHOUT a timepoint line (per-track-mean mode): show track +
# x/y/z only, so no ``t=null`` is ever rendered (F27).
_HOVERTEMPLATE_3D_NO_TIME = "Track %{customdata[0]}<br>x=%{x}<br>y=%{y}<br>z=%{z}<extra></extra>"
# 3D hovertemplate WITH a real per-object timepoint (per-timepoint / playback mode).
_HOVERTEMPLATE_3D_TIME = "Track %{customdata[0]}<br>t=%{customdata[1]}<br>x=%{x}<br>y=%{y}<br>z=%{z}<extra></extra>"


def _add_scatter3d_trace(fig, g, spec: ChartSpec, xcol, ycol, zcol, color_by, *, mode: str) -> None:
    """Append one ``Scatter3d`` trace for sub-frame ``g`` (in place).

    Used by both the per-track trajectory loop (``mode="lines+markers"``) and the
    single markers-only mean/playback trace (``mode="markers"``). Picks the 3D
    hovertemplate WITH a timepoint line only when ``g`` carries a ``timepoint``
    column (F27), so mean mode never renders ``t=null``.
    """
    import plotly.graph_objects as go

    cols = getattr(g, "columns", [])
    colors = _marker_colors(g, color_by, spec.color_map)
    marker = {"size": spec.marker_size}
    if colors is not None:
        marker["color"] = colors
    customdata = _scatter3d_customdata(g, spec.track_col)
    has_time = "timepoint" in cols
    if customdata is None:
        hovertemplate = None
    elif has_time:
        hovertemplate = _HOVERTEMPLATE_3D_TIME
    else:
        hovertemplate = _HOVERTEMPLATE_3D_NO_TIME
    fig.add_trace(
        go.Scatter3d(
            x=g[xcol],
            y=g[ycol],
            z=g[zcol],
            mode=mode,
            marker=marker,
            customdata=customdata,
            hovertemplate=hovertemplate,
            showlegend=False,
        )
    )


# Per-annotation vertical block size (paper coords) for stacking multiple fit
# stat boxes in the corner (F34). Each fit annotation reserves this much height so
# a linear AND an exponential box can be read at once without overlapping.
_FIT_ANNOTATION_BLOCK = 0.16


def _fit_stats_text(fit: dict, unit: str | None) -> str:
    """Build the in-figure fit-annotation text (F34) from a regression result.

    Renders the model name, R^2, the equation, and the named coefficients (with an
    optional ``unit`` suffix on the slope/growth term). Returns ``""`` for an
    error/empty fit so the caller can skip adding an annotation.
    """
    if not fit or fit.get("error"):
        return ""
    model = str(fit.get("model", "fit"))
    lines = [f"<b>{model} fit</b>"]
    r2 = fit.get("r2")
    if r2 is not None:
        lines.append(f"R²={float(r2):.4f}")
    equation = fit.get("equation")
    if equation:
        lines.append(str(equation))
    coeffs = fit.get("coeffs") or {}
    unit_suffix = f" {unit}" if unit else ""
    for name, value in coeffs.items():
        # Attach the physical unit to the rate-like coefficient (slope / growth b).
        suffix = unit_suffix if name in ("slope", "b") else ""
        lines.append(f"{name}={float(value):.4g}{suffix}")
    return "<br>".join(lines)


def add_fit_overlay(fig, x, y_fit, label: str, fit: dict | None = None, unit: str | None = None):
    """Overlay a regression fit line/curve on ``fig`` without touching selection.

    Adds exactly one extra ``go.Scatter`` line trace named ``label`` (e.g.
    ``"linear fit R2=0.98"``). The overlay carries no ``customdata`` and is
    excluded from selection so it never perturbs the per-point track mapping or
    box/lasso selection.

    F34: when ``fit`` (a regression result dict carrying ``r2`` / ``equation`` /
    ``coeffs``) is supplied, the fit stats are ALSO placed as an in-figure corner
    annotation (top-left) via :meth:`fig.add_annotation`, so the metrics render
    inside the plot window rather than below it. Calling :func:`add_fit_overlay`
    again (e.g. a linear AND an exponential fit) stacks the new annotation BELOW
    the previous one(s) so multiple fits can be compared at once. ``unit`` (e.g.
    ``"µm³/min"``) is appended to the rate coefficient. Returns ``fig`` (mutated in
    place).
    """
    import plotly.graph_objects as go

    fig.add_trace(
        go.Scatter(
            x=list(x),
            y=list(y_fit),
            mode="lines",
            name=label,
            line={"color": "#f5a623", "width": 2, "dash": "dash"},
            customdata=None,
            hoverinfo="skip",
            showlegend=True,
        )
    )
    text = _fit_stats_text(fit, unit) if fit is not None else ""
    if text:
        # Stack each fit box DOWNWARD from the top-left so linear + exponential read
        # without overlap: the Nth existing fit annotation sits one block lower.
        existing = sum(1 for a in fig.layout.annotations if getattr(a, "name", None) == "fit-stats")
        fig.add_annotation(
            name="fit-stats",
            text=text,
            xref="paper",
            yref="paper",
            x=0.01,
            y=0.99 - existing * _FIT_ANNOTATION_BLOCK,
            xanchor="left",
            yanchor="top",
            showarrow=False,
            align="left",
            font={"size": 11, "color": _FONT},
            bgcolor="rgba(15,17,23,0.75)",
            bordercolor="#f5a623",
            borderwidth=1,
            borderpad=4,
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
    if _track_ids_all_null(df, spec) and spec.x in df.columns and spec.y in df.columns:
        # Untracked objects: one bar per X value, split by the color column when it
        # has values. Grouping by track (or by an all-null class column) would drop
        # every row, so keep NULL groups too.
        has_color = color_by in df.columns and color_by != spec.x and bool(df[color_by].notna().any())
        color = color_by if has_color else None
        keys = [spec.x, color] if color else [spec.x]
        agg = df.groupby(keys, as_index=False, dropna=False)[spec.y].mean()
        return px.bar(agg, x=spec.x, y=spec.y, barmode=spec.barmode, **_color_kwargs(spec, color))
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
    fig.update_layout(yaxis={"tickformat": ".0%", "title": "fraction"}, xaxis={"title": short_axis_label(spec.x)})
    return fig


# --- F68: axis binning ------------------------------------------------------


def _clean_floats(values) -> list[float]:
    """Coerce ``values`` to a list of finite floats, dropping NaN/inf/non-numeric.

    Used to vet the input to the binning helpers so a NULL/NaN-bearing column (the
    predictions LEFT-JOIN case) or a stray string can't poison ``numpy.quantile`` /
    ``numpy.arange``.
    """
    import math

    out: list[float] = []
    for v in values if values is not None else []:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


def compute_bin_edges(values, mode: str, value) -> list[float]:
    """Compute monotonic bin edges for ``values`` (F68).

    ``mode="percentile"``: ``value`` evenly-spaced quantile cut points via
    :func:`numpy.quantile` (so ``value`` bins hold roughly equal counts). Returns
    ``value + 1`` edges from the 0th to the 100th percentile.

    ``mode="absolute"``: fixed-``value``-width bins via :func:`numpy.arange` from
    ``min`` to ``max`` (the final edge is ``max + width`` so the maximum value is
    captured by the last bin).

    Degenerate input returns ``[]`` (no usable bins) WITHOUT raising, so callers
    fall back to the unbinned chart: fewer than 2 finite values, all values equal
    (zero range), a non-positive ``value``, or an unknown ``mode``.
    """
    import numpy as np

    cleaned = _clean_floats(values)
    if len(cleaned) < 2:
        return []
    arr = np.asarray(cleaned, dtype=float)
    lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return []

    if mode == "percentile":
        n_bins = int(value)
        if n_bins < 1:
            return []
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(arr, quantiles)
        # Quantiles can tie on a heavily skewed column (repeated values); collapse
        # duplicate edges so each surviving bin is non-empty and monotonic.
        edges = np.unique(edges)
        return [float(e) for e in edges] if len(edges) >= 2 else []

    if mode == "absolute":
        width = float(value)
        if width <= 0:
            return []
        edges = np.arange(lo, hi + width, width)
        # arange can emit a single edge when width >= range; ensure a closing edge.
        if len(edges) < 2:
            edges = np.asarray([lo, lo + width])
        return [float(e) for e in edges]

    return []


def bin_series(values, edges) -> list[str | None]:
    """Assign each value in ``values`` to a bin label given monotonic ``edges``.

    Each label is the half-open interval ``"lo-hi"`` (rounded to 3 sig figs) the
    value falls in, with the LAST bin closed on the right so the maximum value is
    included. Values outside ``[edges[0], edges[-1]]`` and non-finite/non-numeric
    values map to ``None``. Returns one label per input value (order preserved).
    """
    import math

    if edges is None or len(edges) < 2:
        return [None] * len(list(values))
    labels = [f"{_fmt_edge(edges[i])}-{_fmt_edge(edges[i + 1])}" for i in range(len(edges) - 1)]
    out: list[str | None] = []
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            out.append(None)
            continue
        if not math.isfinite(f) or f < edges[0] or f > edges[-1]:
            out.append(None)
            continue
        # Rightmost edge is inclusive; find the bin whose right edge first exceeds f
        # (or equals the closing edge for the maximum value).
        idx = next((i for i in range(len(edges) - 1) if f < edges[i + 1]), len(edges) - 2)
        out.append(labels[idx])
    return out


def _fmt_edge(value: float) -> str:
    """Format a bin edge compactly for a ``lo-hi`` label (3 significant figures)."""
    return f"{float(value):.3g}"


def _bin_axis_request(spec: ChartSpec) -> tuple[str | None, dict]:
    """Resolve which axis (if any) is binned and its spec dict (F68).

    Returns ``("x", x_bin)`` when the X axis is binned, else ``("y", y_bin)`` when
    only Y is binned, else ``(None, {})``. X takes precedence when both are set.
    """

    def _active(b) -> bool:
        return isinstance(b, dict) and b.get("mode") not in (None, "none")

    if _active(spec.x_bin):
        return "x", spec.x_bin
    if _active(spec.y_bin):
        return "y", spec.y_bin
    return None, {}


def _build_binned(df, spec: ChartSpec):
    """Render an aggregated view of a binned axis (F68).

    - **Binned X**: a box of the Y feature per X-bin (one box per bin, bins ordered
      low->high). The continuous X axis is grouped into the bins from
      :func:`compute_bin_edges` and Y is summarized per bin.
    - **Binned Y (X unbinned)**: a histogram of Y over its bins (a single-axis
      binned distribution).

    Returns ``None`` when binning is degenerate (no usable edges, missing column),
    so :func:`build_figure` falls back to the unbinned chart.
    """
    import plotly.express as px

    axis, bin_spec = _bin_axis_request(spec)
    if axis is None:
        return None
    mode = str(bin_spec.get("mode"))
    value = bin_spec.get("value")
    col = spec.x if axis == "x" else spec.y
    if not col or col not in getattr(df, "columns", []):
        return None
    edges = compute_bin_edges(df[col].tolist(), mode, value)
    if len(edges) < 2:
        return None

    color_by = _normalize_color_by(spec.color_by)
    if axis == "x":
        if spec.y not in getattr(df, "columns", []):
            return None
        labels = bin_series(df[col].tolist(), edges)
        plot_df = df.assign(_xbin=labels)
        plot_df = plot_df[plot_df["_xbin"].notna()]
        if len(plot_df) == 0:
            return None
        # Order the categorical bins low->high (the bin labels in edge order).
        ordered = [f"{_fmt_edge(edges[i])}-{_fmt_edge(edges[i + 1])}" for i in range(len(edges) - 1)]
        fig = px.box(plot_df, x="_xbin", y=spec.y, **_color_kwargs(spec, color_by))
        fig.update_xaxes(categoryorder="array", categoryarray=ordered, title_text=short_axis_label(spec.x))
        fig.update_yaxes(title_text=short_axis_label(spec.y))
        return fig

    # Binned Y, X unbinned -> a histogram of Y over its bins.
    fig = px.histogram(df, x=spec.y, nbins=max(1, len(edges) - 1), **_color_kwargs(spec, color_by))
    fig.update_xaxes(title_text=short_axis_label(spec.y))
    return fig


_DISPATCH = {
    "scatter": lambda df, spec: _build_scatter(df, spec),
    "line": lambda df, spec: _build_line(df, spec, markers=False),
    "line+markers": lambda df, spec: _build_line(df, spec, markers=True),
    "trellis": _build_trellis,
    "scatter3d": build_scatter3d,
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
    # A line/trellis draws one path per track, and groupby drops NULL track ids, so
    # untracked objects (no tracking results, e.g. a fixed single-timepoint sample)
    # would render as an empty chart. Draw them as points instead.
    if spec.chart_type in _PER_TRACK_TYPES and _track_ids_all_null(df, spec):
        spec = replace(spec, chart_type="scatter")
    # Every chart except stacked_area (fixed x/fraction columns) and scatter3d
    # (resolves its own centroid x/y/z axes) needs a resolvable Y feature; guard
    # the empty/removed-Y case instead of crashing on df[""].
    if spec.chart_type not in ("stacked_area", "scatter3d") and not _y_columns(df, spec):
        return _empty_figure("Select a Y feature.")
    # F68: when an axis bin mode is active, render the aggregated binned view
    # (box-of-Y-per-X-bin, or a Y histogram for a binned Y) instead of the raw
    # chart. stacked_area/scatter3d resolve their own axes and are left unbinned.
    # _build_binned returns None on degenerate input -> fall through to the chart.
    binned = None
    if spec.chart_type not in ("stacked_area", "scatter3d"):
        binned = _build_binned(df, spec)
    fig = binned if binned is not None else _DISPATCH[spec.chart_type](df, spec)
    _apply_theme(fig)
    # Multi-feature line/scatter legends label features; otherwise label the color column.
    multi_y = len(_y_columns(df, spec)) > 1 and spec.chart_type in ("line", "line+markers", "scatter")
    fig.update_layout(legend_title_text=("Feature" if multi_y else (spec.color_by or "")))
    # Box/lasso select only applies to 2D selectable charts. Plotly 3D does NOT
    # support box/lasso selectedData (selection is click-based per F6), so the
    # 2D ``dragmode="select"`` must not be forced onto the Scatter3d figure.
    # The trellis sets its OWN dragmode="pan" (F56) — box/lasso stay on the
    # modebar — so it is excluded here to preserve the pan default.
    if spec.chart_type in _SELECTABLE_TYPES and spec.chart_type not in ("scatter3d", "trellis"):
        fig.update_layout(dragmode="select")
    return fig


def pick_default_y(numeric_cols) -> str:
    """Choose a sensible default Y feature from a list of numeric column names.

    Prefers the first column whose name contains ``gpu_volume_um3`` (matched
    case-insensitively, so it works regardless of the preprocessing suffix, e.g.
    ``gpu_volume_um3_C1_nuclei_..._Crop``), or ``gpu_area_um2`` for a 2-D image.
    Falls back to the first numeric column, then to ``""`` when the list is empty.
    """
    cols = list(numeric_cols or [])
    for size in ("gpu_volume_um3", "gpu_area_um2"):
        for c in cols:
            if size in str(c).lower():
                return c
    return cols[0] if cols else ""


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
