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

import numbers
import re
from dataclasses import dataclass, field, replace
from math import ceil

from .store_filters import TRACK_SCOPE_COLUMNS

__all__ = [
    "CHART_TYPES",
    "DOSE_RESPONSE_CHART",
    "POPULATION_CHART_TYPE",
    "ChartSpec",
    "add_fit_overlay",
    "bin_series",
    "build_dose_response",
    "build_figure",
    "build_population_timecourse",
    "build_scatter3d",
    "compute_bin_edges",
    "dose_level_summary",
    "drop_shown_tracks",
    "figure_to_html",
    "pick_default_y",
    "point_scenes",
    "selection_to_track_ids",
    "short_axis_label",
    "track_keys",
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


def track_keys(df, track_col: str):
    """Each row's track, to group a frame's rows into tracks.

    ``df[track_col]`` itself, unless the frame carries :data:`TRACK_SCOPE_COLUMNS`
    (rows from several scenes): then one number per ``(dataset_id, scene_key,
    track_col)``, numbered in order of first appearance, so two scenes' track 1 are
    two tracks. NaN where the row has no track id, which a ``groupby`` drops like a
    missing id.
    """
    cols = getattr(df, "columns", [])
    scope = [c for c in TRACK_SCOPE_COLUMNS if c in cols]
    if not scope:
        return df[track_col]
    codes = df.groupby([*scope, track_col], sort=False, dropna=False).ngroup()
    return codes.where(df[track_col].notna())


def drop_shown_tracks(context, shown, track_col: str):
    """``context`` without the tracks ``shown`` plots (the grey 3D context, pure).

    A track is matched on its id and the :data:`TRACK_SCOPE_COLUMNS` both frames
    carry, so a frame over several scenes drops only the shown scene's track 1, not
    every scene's.
    """
    ccols = getattr(context, "columns", [])
    if context is None or track_col not in ccols or shown is None or track_col not in getattr(shown, "columns", []):
        return context
    names = [*(c for c in TRACK_SCOPE_COLUMNS if c in ccols and c in shown.columns), track_col]
    if len(names) == 1:
        return context[~context[track_col].isin(shown[track_col].dropna().unique())]
    import pandas as pd

    plotted = pd.MultiIndex.from_frame(shown[names].dropna(subset=[track_col]).drop_duplicates())
    return context[~pd.MultiIndex.from_frame(context[names]).isin(plotted)]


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


#: Where a customdata row carries the object's key (P1-13): ``customdata[4]`` is its scene
#: (:func:`point_scenes`; ``None`` when the frame has none) and ``customdata[5]`` its
#: ``object_id``, beside ``customdata[1]`` = timepoint. Present only when the frame carries
#: ``object_id`` and ``timepoint``; a box/lasso maps these back to ``(scene, timepoint,
#: object_id)`` keys and a double-click to the napari scene and label.
CUSTOMDATA_SCENE_SLOT = 4
CUSTOMDATA_OBJECT_SLOT = 5


def point_scenes(df) -> list:
    """Each row's scene for its customdata (:data:`CUSTOMDATA_SCENE_SLOT`), ``None`` where it has none.

    The row's ``scene_key``, or the composite ``<dataset_id>::<scene_key>`` when the frame
    carries ``dataset_id`` (a multi-project store), because a scene key is only unique within
    its project: a click or a selection then names the point's own project, which is what
    the napari router and the object-key filter narrow by.
    """
    cols = getattr(df, "columns", [])
    if "scene_key" not in cols:
        return [None] * len(df)
    scenes = df["scene_key"].tolist()
    if "dataset_id" not in cols:
        return scenes
    from bfs2.analytics.multi_store import encode_scene

    return [
        encode_scene(dataset, scene) if isinstance(dataset, str) and isinstance(scene, str) else scene
        for dataset, scene in zip(df["dataset_id"].tolist(), scenes, strict=True)
    ]


def _customdata_rows(df, spec: ChartSpec, ycol: str):
    """Build a per-point 2D customdata array of rows for hover/selection.

    Each row is ``[track_id, timepoint, predicted_class, primary_y_value]``, plus
    ``[scene, object_id]`` when the frame carries ``object_id`` and
    ``timepoint`` (see :data:`CUSTOMDATA_OBJECT_SLOT`). ``track_id`` is always at
    index 0 (so :func:`selection_to_track_ids` keeps working); any column that is
    absent is filled with ``None`` so the row shape stays constant. Returns
    ``None`` when the track column is absent (no selection mapping is possible).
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
    columns = [tids, times, classes, yvals]
    if _has_object_keys(cols):
        columns.append(point_scenes(df))
        columns.append(df["object_id"].tolist())
    return [list(row) for row in zip(*columns, strict=False)]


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


# --- Grouping axes (bar / box / violin / stacked_area, and Color-by splits) ---

# A numeric column with at most this many distinct values is always a valid
# grouping axis (a dose series, a few timepoints, a small test frame).
_ALWAYS_GROUPABLE = 12
# Above that, a numeric column groups only when its values repeat (each group
# holds >= 2 objects on average) and it has at most this many distinct values.
# A continuous measurement has about one object per value and would draw one
# hair-thin bar (or box, or area stripe) per value.
_MAX_NUMERIC_GROUPS = 500

# NULL group values get a visible label: pandas groupby and plotly express drop
# NaN groups silently, which turned an all-NULL class column into a blank chart.
_UNCLASSIFIED_LABEL = "unclassified"
_MISSING_LABEL = "(none)"

# Name of the explanatory note annotation the aggregate builders add.
_NOTE_NAME = "dv-note"

# Columns of a precomputed per-group box summary (go.Box's own names); see
# :func:`build_figure`.
_QUARTILE_COLUMNS = ("q1", "median", "q3")
_OPTIONAL_BOX_STATS = ("lowerfence", "upperfence", "mean")


def _is_class_column(col: str | None) -> bool:
    """True for a classifier output column (``predicted_class`` or a per-run ``class__*``)."""
    from .track_data import PER_RUN_CLASS_PREFIX

    return bool(col) and (col == "predicted_class" or str(col).startswith(PER_RUN_CLASS_PREFIX))


def _missing_label(col: str) -> str:
    """Label shown for NULL values of grouping column ``col``."""
    return _UNCLASSIFIED_LABEL if _is_class_column(col) else _MISSING_LABEL


def _empty_column_note(col: str) -> str:
    """Note explaining that grouping column ``col`` has no values at all."""
    if _is_class_column(col):
        return f"'{short_axis_label(col)}' is empty here (no classifier results), so nothing is split by class."
    return f"'{short_axis_label(col)}' has no values for this selection, so nothing is split by it."


def _natural_key(value) -> tuple:
    """Sort key ordering embedded numbers numerically (``S2`` before ``S10``, ``A2`` before ``A10``)."""
    text = str(value)
    parts = tuple((0, int(p), "") if p.isdecimal() else (1, 0, p.lower()) for p in re.split(r"(\d+)", text) if p)
    return parts, text


def _ordered_groups(values, missing_label: str | None = None) -> list:
    """Distinct ``values`` in display order: numbers ascending, text in natural order, the NULL label last."""
    values = list(values)
    distinct = [v for v in dict.fromkeys(values) if missing_label is None or v != missing_label]
    if all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in distinct):
        ordered = sorted(distinct)
    else:
        ordered = sorted(distinct, key=_natural_key)
    if missing_label is not None and missing_label in values:
        ordered.append(missing_label)
    return ordered


def _format_group_value(value) -> str:
    """Text for a group value once its column has to hold the NULL label too."""
    if isinstance(value, str):
        return value
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _label_missing(df, cols) -> tuple:
    """Return ``(frame, orders)`` with NULLs in each grouping column replaced by a label.

    ``orders`` maps each column to its display order (:func:`_ordered_groups`),
    ready for plotly express ``category_orders``. A column with NULLs becomes
    text (numbers formatted compactly) so the label can sit beside its values.
    ``df`` is copied only when a column actually changes.
    """
    import pandas as pd

    out = df
    orders: dict[str, list] = {}
    for col in dict.fromkeys(c for c in cols if c):
        series = out[col]
        label = None
        numeric_order = None
        if bool(series.isna().any()):
            label = _missing_label(col)
            present = series.dropna().tolist()
            if all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in present):
                # Ordered by value before the numbers become text, where "-2" sorts before "-10".
                numeric_order = [*dict.fromkeys(_format_group_value(v) for v in sorted(set(present))), label]
            series = series.map(lambda v, lbl=label: lbl if pd.isna(v) else _format_group_value(v))
            if out is df:
                out = df.copy()
            out[col] = series
        orders[col] = numeric_order or _ordered_groups(series.tolist(), label)
    return out, orders


def _sort_by_order(df, col: str, order: list):
    """Rows of ``df`` sorted so ``col`` follows ``order`` (stable within a group)."""
    rank = {v: i for i, v in enumerate(order)}
    return df.iloc[df[col].map(rank).argsort(kind="stable")]


def _continuous_axis_reason(values, counts=None, *, max_groups: int | None = _MAX_NUMERIC_GROUPS) -> str | None:
    """Why ``values`` cannot be a grouping axis, or ``None`` when it can.

    Text, categorical and boolean columns always group. A numeric column groups
    when it has at most :data:`_ALWAYS_GROUPABLE` distinct values, or when its
    values repeat (on average >= 2 objects per value) and it has at most
    ``max_groups`` of them (``None``: any number) -- a timepoint, a dose, a well
    index. ``counts`` (aligned with ``values``) weights each row when the frame is
    already aggregated, e.g. the stacked-area proportions frame.
    """
    import pandas as pd

    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        return None
    present = values.notna()
    n_distinct = int(values[present].nunique())
    n_objects = float(counts[present].sum()) if counts is not None else float(present.sum())
    return _numeric_continuous_reason(n_distinct, n_objects, max_groups=max_groups)


def _numeric_continuous_reason(
    n_distinct: int, n_objects: float, *, max_groups: int | None = _MAX_NUMERIC_GROUPS
) -> str | None:
    """:func:`_continuous_axis_reason` of a numeric column from its distinct-value and object counts."""
    if n_distinct <= _ALWAYS_GROUPABLE:
        return None
    if (max_groups is None or n_distinct <= max_groups) and n_objects >= 2 * n_distinct:
        return None
    return f"a continuous feature ({n_distinct:,} distinct values)"


def _continuous_color_note(col: str, reason: str) -> str:
    """The note of a Color-by column dropped as continuous (``reason`` from :func:`_continuous_axis_reason`)."""
    return f"Color by '{short_axis_label(col)}' is {reason}: too many values to split by."


def _continuous_x_message(chart: str, col: str, reason: str) -> str:
    """Empty-figure text refusing a continuous X for an aggregate chart."""
    return (
        f"{chart} needs a grouping X, but '{short_axis_label(col)}' is {reason}<br>"
        "and would draw one sliver per value. Pick a categorical X (scene, well,<br>"
        "class, compound or timepoint), or bin X to group it."
    )


def _split_column(
    df, col: str | None, *, exclude: str | None, chart: str, counts=None
) -> tuple[str | None, str | None]:
    """Resolve a Color-by column for an aggregate chart: ``(column or None, note or None)``.

    The column is dropped (with a note saying why) when the frame does not carry
    it, when it is entirely NULL, or when it is continuous; it is dropped
    silently when unset or equal to ``exclude`` (the grouping axis). ``counts``
    weights each row for the continuity test when ``df`` holds one row per group
    (see :func:`_continuous_axis_reason`).
    """
    if not col or col == exclude:
        return None, None
    name = short_axis_label(col)
    if col not in df.columns:
        return None, f"Color by '{name}' is not available for {chart} charts, so values are not split by it."
    if not bool(df[col].notna().any()):
        return None, _empty_column_note(col)
    reason = _continuous_axis_reason(df[col], counts)
    if reason:
        return None, _continuous_color_note(col, reason)
    return col, None


def _add_note(fig, text: str | None) -> None:
    """Add (or extend) one small explanatory note above the plot area, in place."""
    if not text:
        return
    for ann in fig.layout.annotations:
        if getattr(ann, "name", None) == _NOTE_NAME:
            ann.text = f"{ann.text}<br>{text}"
            return
    fig.add_annotation(
        name=_NOTE_NAME,
        text=text,
        xref="paper",
        yref="paper",
        x=0.0,
        y=1.0,
        xanchor="left",
        yanchor="bottom",
        align="left",
        showarrow=False,
        font={"size": 11, "color": _UNMAPPED_MARKER_COLOR},
    )


def _no_class_message(spec: ChartSpec) -> str:
    """Why a stacked area has nothing to stack."""
    col = short_axis_label(_normalize_color_by(spec.color_by) or "predicted_class")
    return (
        f"Nothing to stack: '{col}' has no values for this selection.<br>"
        "Stacked area shows class fractions: run a classification, or set Color by<br>"
        "to a categorical column (scene, well, compound) to stack by it."
    )


def _centroid_columns_problem(cols) -> str | None:
    """Why the 3D scatter cannot place objects with these columns, or ``None``."""
    centroid = [c for c in cols if "centroid" in str(c).lower()]
    if not centroid:
        return (
            "No centroid columns in this data.<br>The 3D scatter places objects at their centroid x/y/z measurements."
        )
    if len(centroid) < 3:
        return (
            "This dataset has no z centroid (2D data), so there is no 3D view.<br>"
            "Plot the centroid x/y columns in a 2D scatter instead."
        )
    return None


def _empty_frame_message(df, spec: ChartSpec) -> str:
    """Why ``spec`` has nothing to draw when the query returned no rows."""
    if spec.chart_type == "stacked_area":
        return _no_class_message(spec)
    if spec.chart_type == "scatter3d":
        cols = list(getattr(df, "columns", []))
        problem = _centroid_columns_problem(cols)
        if problem:
            return problem
        if spec.track_col in cols:
            return (
                "No tracked objects to place in 3D.<br>The 3D scatter plots track centroids; this scene has<br>"
                "no tracking results, or the filters exclude every track."
            )
        return "No objects to place in 3D: the filters exclude every object in this selection."
    if not spec.y:
        return "Select a Y feature."
    return (
        f"No objects to plot: nothing in this selection has a '{short_axis_label(spec.y)}' value.<br>"
        "Check the scene, the class and numeric filters, and the QC settings."
    )


def _no_y_values_message(spec: ChartSpec) -> str:
    """Why ``spec`` has nothing to draw when every selected object is missing Y."""
    return (
        f"'{short_axis_label(spec.y)}' has no values in this selection (every object is missing it).<br>"
        "Pick another Y feature, or check the scene and filters."
    )


def _color_kwargs(spec: ChartSpec, color_by: str | None) -> dict:
    if not color_by:
        return {}
    kwargs: dict = {"color": color_by}
    if spec.color_map:
        # NULL groups (labelled by _label_missing) take the grey of unmapped scatter points.
        null_grey = {_UNCLASSIFIED_LABEL: _UNMAPPED_MARKER_COLOR, _MISSING_LABEL: _UNMAPPED_MARKER_COLOR}
        kwargs["color_discrete_map"] = {**null_grey, **spec.color_map}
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
    Per-object rows (untracked data) carry their object key at the 2-D slots instead
    (:func:`_scatter3d_customdata`), so a double-click focuses napari on the label.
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
        return _empty_figure(
            _centroid_columns_problem(cols) or "Need 3D centroid columns (x/y/z) for the spatial scatter."
        )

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
            for _tid, g in udf.groupby(track_keys(udf, spec.track_col), sort=False):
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
        # A track is its id within its scene (and project) when the rows span several.
        keys = track_keys(df, spec.track_col)
        total_tracks = int(keys.nunique())
        drawn = 0
        for _tid, g in df.groupby(keys, sort=False):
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


def _has_object_keys(cols) -> bool:
    """True when a frame's rows carry an object key (``object_id`` and ``timepoint``)."""
    return "object_id" in cols and "timepoint" in cols


def _scatter3d_customdata(df, track_col: str):
    """Build the 3D ``customdata`` rows (F27): ``[track_id, timepoint?]``.

    ``customdata[0]`` is always the track id (preserving the selection contract).
    A ``timepoint`` value is appended ONLY when the frame carries a ``timepoint``
    column, so the 3D hovertemplate can omit the time line in per-track-mean mode
    rather than rendering ``t=null``. A frame with object keys (the per-object
    centroids of untracked data) gets the 2-D layout instead, ``[track_id, timepoint,
    None, None, scene, object_id]``, so a double-click focuses napari on the object's
    label (:data:`CUSTOMDATA_OBJECT_SLOT`). Returns ``None`` when the frame has neither
    a track column nor object keys (no selection mapping possible).
    """
    cols = getattr(df, "columns", [])
    if _has_object_keys(cols):
        n = len(df)
        tids = df[track_col].tolist() if track_col in cols else [None] * n
        columns = [tids, df["timepoint"].tolist(), [None] * n, [None] * n, point_scenes(df), df["object_id"].tolist()]
        return [list(row) for row in zip(*columns, strict=True)]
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
# 3D hovertemplate of an untracked object (its label instead of a track).
_HOVERTEMPLATE_3D_OBJECT = "Object %{customdata[5]}<br>t=%{customdata[1]}<br>x=%{x}<br>y=%{y}<br>z=%{z}<extra></extra>"


def _scatter3d_hovertemplate(cols, track_col: str, has_customdata: bool) -> str | None:
    """The 3D hovertemplate for a frame with ``cols``: track + time, track only, or the object label."""
    if not has_customdata:
        return None
    if track_col not in cols:
        return _HOVERTEMPLATE_3D_OBJECT
    return _HOVERTEMPLATE_3D_TIME if "timepoint" in cols else _HOVERTEMPLATE_3D_NO_TIME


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
    hovertemplate = _scatter3d_hovertemplate(cols, spec.track_col, customdata is not None)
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

    # A Color by the distribution frame does not carry, that is all NULL, or that is
    # continuous is dropped with a note instead of raising (HTTP 500) or drawing a
    # trace per value; partly NULL classes keep their NULL rows as their own group.
    color, note = _split_column(df, _normalize_color_by(spec.color_by), exclude=None, chart="histogram")
    plot_df, orders = _label_missing(df, [color])
    fig = px.histogram(
        plot_df,
        x=spec.y,
        nbins=spec.nbins,
        barmode=spec.barmode,
        category_orders=orders,
        **_color_kwargs(spec, color),
    )
    _add_note(fig, note)
    return fig


def _build_distribution(df, spec: ChartSpec, *, violin: bool):
    """Box or violin of Y per group.

    The group is ``spec.x`` when the frame carries it (a scene, well, class,
    compound or timepoint column; a continuous X is refused with a message),
    otherwise the Color-by column, otherwise one box of every value. Groups are
    ordered naturally (``S2`` before ``S10``) and NULL groups are kept under a
    label. Color by splits each group further when it is a different column.
    """
    import plotly.express as px

    if _is_quartile_frame(df, spec):
        return _build_quartile_box(df, spec, violin=violin)
    chart = "violin" if violin else "box"
    color_by = _normalize_color_by(spec.color_by)
    note = None
    if spec.x in df.columns and spec.x != spec.y:
        reason = _continuous_axis_reason(df[spec.x])
        if reason:
            return _empty_figure(_continuous_x_message(f"A {chart} plot", spec.x, reason))
        group: str | None = spec.x
        if not bool(df[spec.x].notna().any()):
            note = _empty_column_note(spec.x)
        color, color_note = _split_column(df, color_by, exclude=group, chart=chart)
    else:
        group, color_note = _split_column(df, color_by, exclude=None, chart=chart)
        color = group
    plot_df, orders = _label_missing(df, [group, color])
    builder = px.violin if violin else px.box
    extra = {"box": True} if violin else {}
    fig = builder(plot_df, x=group, y=spec.y, category_orders=orders, **extra, **_color_kwargs(spec, color))
    if group:
        fig.update_xaxes(type="category", title_text=short_axis_label(group))
    fig.update_yaxes(title_text=short_axis_label(spec.y))
    _add_note(fig, note)
    _add_note(fig, color_note)
    return fig


def _build_box(df, spec: ChartSpec):
    return _build_distribution(df, spec, violin=False)


def _build_violin(df, spec: ChartSpec):
    return _build_distribution(df, spec, violin=True)


def _is_quartile_frame(df, spec: ChartSpec) -> bool:
    """True when ``df`` is a per-group box summary rather than raw values (see :func:`build_figure`)."""
    cols = set(getattr(df, "columns", []))
    return bool(spec.y) and set(_QUARTILE_COLUMNS) <= cols and spec.y not in cols


def _build_quartile_box(df, spec: ChartSpec, *, violin: bool):
    """Box per group drawn from precomputed quartiles (``go.Box`` q1/median/q3/fences).

    Used for large selections, where the per-group statistics come from SQL and
    the raw values never reach the browser. A violin needs every value, so it is
    drawn as the same boxes with a note.
    """
    import plotly.graph_objects as go

    group = spec.x if spec.x in df.columns else ("group" if "group" in df.columns else None)
    color, note = _split_column(df, _normalize_color_by(spec.color_by), exclude=group, chart="box")
    plot_df, orders = _label_missing(df, [group, color])
    if group:
        plot_df = _sort_by_order(plot_df, group, orders[group])
    splits = [(v, plot_df[plot_df[color] == v]) for v in orders[color]] if color else [(None, plot_df)]
    fig = go.Figure()
    for value, sub in splits:
        stats = {k: sub[k].tolist() for k in (*_QUARTILE_COLUMNS, *_OPTIONAL_BOX_STATS) if k in sub.columns}
        trace: dict = {"boxmean": "mean" in stats}
        if value is not None and str(value) in spec.color_map:
            trace["marker"] = {"color": spec.color_map[str(value)]}
            trace["line"] = {"color": spec.color_map[str(value)]}
        fig.add_trace(
            go.Box(
                x=sub[group].tolist() if group else ["all objects"] * len(sub),
                name=str(value) if value is not None else short_axis_label(spec.y),
                showlegend=value is not None,
                **stats,
                **trace,
            )
        )
    fig.update_layout(boxmode="group" if color else "overlay", yaxis={"title": short_axis_label(spec.y)})
    if group:
        fig.update_xaxes(
            type="category", categoryorder="array", categoryarray=orders[group], title_text=short_axis_label(group)
        )
    _add_note(fig, note)
    if violin:
        _add_note(fig, "Violins need every value; showing quartile boxes from the per-group summary.")
    return fig


def _build_bar(df, spec: ChartSpec):
    """Bar of mean Y per group.

    The group is ``spec.x`` (a scene, well, class, compound or timepoint column;
    a continuous X is refused with a message instead of one hair-thin bar per
    value), or the Color-by column when the frame has no X. NULL groups are kept
    under a label rather than dropped, so an all-NULL class column still draws.
    Color by splits each group when it is a different, usable column.
    """
    import pandas as pd
    import plotly.express as px

    color_by = _normalize_color_by(spec.color_by)
    note = None
    if spec.x in df.columns and spec.x != spec.y:
        reason = _continuous_axis_reason(df[spec.x])
        if reason:
            return _empty_figure(_continuous_x_message("A bar chart", spec.x, reason))
        group: str | None = spec.x
        if not bool(df[spec.x].notna().any()):
            note = _empty_column_note(spec.x)
        color, color_note = _split_column(df, color_by, exclude=group, chart="bar")
    else:
        group, color_note = _split_column(df, color_by, exclude=None, chart="bar")
        color = None
    keys = [c for c in (group, color) if c]
    plot_df, orders = _label_missing(df, keys)
    if keys:
        agg = plot_df.groupby(keys, as_index=False, dropna=False, sort=False)[spec.y].mean()
    else:
        group = "selection"
        agg = pd.DataFrame({group: ["all objects"], spec.y: [plot_df[spec.y].mean()]})
    fig = px.bar(agg, x=group, y=spec.y, barmode=spec.barmode, category_orders=orders, **_color_kwargs(spec, color))
    fig.update_xaxes(type="category", title_text=short_axis_label(group))
    fig.update_yaxes(title_text=short_axis_label(spec.y))
    _add_note(fig, note)
    _add_note(fig, color_note)
    return fig


def _build_stacked_area(df, spec: ChartSpec):
    """Build a 100%-stacked area plot from a class-proportions frame.

    Expects columns ``x``, ``category``, ``fraction`` (as produced by
    :meth:`TrackDataStore.get_class_proportions`). A timepoint X stays a time
    axis; a text X (scene, well, compound) is a category axis in natural order.
    A continuous X or a continuous stacking column is refused with a message.
    """
    import plotly.express as px

    if not {"x", "category", "fraction"} <= set(df.columns):
        return _empty_figure(_no_class_message(spec))
    counts = df["count"] if "count" in df.columns else None
    # An area runs along X instead of drawing one shape per value, so a timelapse of any
    # length stacks; only an X whose values do not repeat (a measurement) is refused.
    reason = _continuous_axis_reason(df["x"], counts, max_groups=None)
    if reason:
        return _empty_figure(_continuous_x_message("A stacked area", spec.x, reason))
    reason = _continuous_axis_reason(df["category"], counts)
    if reason:
        col = short_axis_label(_normalize_color_by(spec.color_by) or "predicted_class")
        return _empty_figure(
            f"Stacked area stacks the categories of Color by, but '{col}' is {reason}.<br>"
            "Set Color by to a class or categorical column (scene, well, compound)."
        )
    plot_df, orders = _label_missing(df, ["x", "category"])
    # Areas connect points in row order, so the rows must follow the axis order.
    plot_df = _sort_by_order(plot_df, "x", orders["x"])
    fig = px.area(
        plot_df,
        x="x",
        y="fraction",
        color="category",
        color_discrete_map=spec.color_map or None,
        groupnorm="fraction",
        category_orders=orders,
    )
    fig.update_layout(yaxis={"tickformat": ".0%", "title": "fraction"}, xaxis={"title": short_axis_label(spec.x)})
    if any(isinstance(v, str) for v in orders["x"]):
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=orders["x"])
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

    # A Color by the frame lacks, that is all NULL or continuous is dropped with a
    # note (px would raise on a missing column); NULL classes keep a labelled group.
    color, note = _split_column(df, _normalize_color_by(spec.color_by), exclude=None, chart="binned")
    labelled, orders = _label_missing(df, [color])
    if axis == "x":
        if spec.y not in getattr(df, "columns", []):
            return None
        labels = bin_series(df[col].tolist(), edges)
        plot_df = labelled.assign(_xbin=labels)
        plot_df = plot_df[plot_df["_xbin"].notna()]
        if len(plot_df) == 0:
            return None
        # Order the categorical bins low->high (the bin labels in edge order).
        ordered = [f"{_fmt_edge(edges[i])}-{_fmt_edge(edges[i + 1])}" for i in range(len(edges) - 1)]
        fig = px.box(plot_df, x="_xbin", y=spec.y, category_orders=orders, **_color_kwargs(spec, color))
        fig.update_xaxes(categoryorder="array", categoryarray=ordered, title_text=short_axis_label(spec.x))
        fig.update_yaxes(title_text=short_axis_label(spec.y))
        _add_note(fig, note)
        return fig

    # Binned Y, X unbinned -> a histogram of Y over its bins.
    fig = px.histogram(
        labelled, x=spec.y, nbins=max(1, len(edges) - 1), category_orders=orders, **_color_kwargs(spec, color)
    )
    fig.update_xaxes(title_text=short_axis_label(spec.y))
    _add_note(fig, note)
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


def _builder(chart_type: str, fast: bool):
    """The figure builder for ``chart_type``: the fast_traces one when ``fast`` and it has one."""
    if fast:
        # Imported here: fast_traces imports this module.
        from bfs2.analytics.fast_traces import FAST_DISPATCH

        if chart_type in FAST_DISPATCH:
            return FAST_DISPATCH[chart_type]
    return _DISPATCH[chart_type]


def build_figure(df, spec: ChartSpec, *, fast: bool = False):
    """Build a Plotly figure for ``spec`` from ``df``.

    ``fast`` draws scatter, line, line+markers, trellis and scatter3d with
    :data:`bfs2.analytics.fast_traces.FAST_DISPATCH` (host arrays, numeric marker
    colours, WebGL above 10k points; same picture and click payloads). The Data
    Viewer passes it; a caller that adds an SVG overlay to such a figure then calls
    :func:`bfs2.analytics.fast_traces.promote_overlays_to_webgl`.

    When there is nothing to draw, returns a themed empty figure whose message
    says why (no class values to stack, no centroid columns or no z for the 3D
    scatter, no tracked objects, no values of Y in the selection, a continuous X
    for a bar/box/violin/stacked area). Raises ``ValueError`` for an unknown
    ``chart_type``.

    For ``box`` and ``violin``, a frame carrying precomputed ``q1``, ``median``
    and ``q3`` columns (optionally ``lowerfence``, ``upperfence``, ``mean``) and
    no ``spec.y`` column is a per-group summary: one row per group, the group in
    ``spec.x`` (or a ``group`` column), optionally split by ``spec.color_by``.
    The boxes are drawn from those statistics so large selections never ship
    their raw values to the browser.
    """
    if spec.chart_type not in _DISPATCH:
        raise ValueError(f"Unknown chart_type '{spec.chart_type}'. Valid types: {', '.join(CHART_TYPES)}.")
    if df is None or len(df) == 0:
        return _empty_figure(_empty_frame_message(df, spec))
    note = None
    # A line/trellis draws one path per track, and groupby drops NULL track ids, so
    # untracked objects (no tracking results, e.g. a fixed single-timepoint sample)
    # would render as an empty chart. Draw them as points instead, and say so.
    if spec.chart_type in _PER_TRACK_TYPES and _track_ids_all_null(df, spec):
        spec = replace(spec, chart_type="scatter")
        note = "No tracking results for this selection: objects are drawn as points (per-track lines need tracks)."
    quartiles = spec.chart_type in ("box", "violin") and _is_quartile_frame(df, spec)
    # Every chart except stacked_area (fixed x/fraction columns), scatter3d
    # (resolves its own centroid x/y/z axes) and a quartile summary needs a
    # resolvable Y feature; guard the empty/removed-Y case instead of crashing on
    # df[""], and say so when the Y column holds no value at all.
    raw_y = spec.chart_type not in ("stacked_area", "scatter3d") and not quartiles
    if raw_y:
        y_cols = _y_columns(df, spec)
        if not y_cols:
            return _empty_figure("Select a Y feature.")
        if not any(bool(df[c].notna().any()) for c in y_cols):
            return _empty_figure(_no_y_values_message(spec))
    # F68: when an axis bin mode is active, render the aggregated binned view
    # (box-of-Y-per-X-bin, or a Y histogram for a binned Y) instead of the raw
    # chart. stacked_area/scatter3d resolve their own axes and are left unbinned.
    # _build_binned returns None on degenerate input -> fall through to the chart.
    binned = _build_binned(df, spec) if raw_y else None
    fig = binned if binned is not None else _builder(spec.chart_type, fast)(df, spec)
    _add_note(fig, note)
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


POPULATION_CHART_TYPE = "population"
_POPULATION_BAND_ALPHA = 0.18
_POPULATION_COUNT_TITLE = "Objects per frame"


def _hex_rgba(color: str, alpha: float) -> str:
    """``#rrggbb`` as ``rgba(r,g,b,alpha)``; any other colour string unchanged."""
    if isinstance(color, str) and len(color) == 7 and color.startswith("#"):
        r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
        return f"rgba({r},{g},{b},{alpha})"
    return color


def build_population_timecourse(df, spec: ChartSpec, *, y: str | None = None, note: str | None = None):
    """The population time course of a timelapse: one line per group over time.

    ``df`` is :func:`bfs2.analytics.viewer_kpis.population_timecourse` output (``timepoint``,
    optional ``group``, ``n``, ``median``, ``q1``, ``q3``). With a ``y`` feature each group
    draws its median per frame with the interquartile range as a band, and its objects per
    frame as a dotted line on a right-hand axis; without one, the objects per frame are the
    line. Groups are coloured from ``spec.color_map`` (the Color-by palette) in natural order;
    the X axis follows the time units (``spec.x_time_interval_min`` / ``x_time_unit``). The
    median points carry ``customdata`` ``[None, timepoint, group, n]`` like the track charts,
    so hover and selection read them the same way. ``note`` is shown above the plot (e.g.
    groups that were left out).
    """
    import plotly.colors
    import plotly.graph_objects as go

    if df is None or len(df) == 0:
        return _empty_figure("No objects in the filtered timepoints.")
    spec = replace(spec, x="timepoint")
    frame = df.sort_values("timepoint")
    has_y = bool(y) and "median" in frame.columns and frame["median"].notna().any()
    grouped = "group" in frame.columns
    groups = _ordered_groups(frame["group"].dropna().tolist()) if grouped else [None]
    if grouped and frame["group"].isna().any():
        groups.append(None)
    palette = plotly.colors.qualitative.Plotly
    fig = go.Figure()
    count_axis = {"yaxis": "y2"} if has_y else {}
    for i, group in enumerate(groups):
        part = frame if not grouped else frame[frame["group"].isna() if group is None else frame["group"] == group]
        if part.empty:
            continue
        label = (
            _MISSING_LABEL if (grouped and group is None) else (None if group is None else _format_group_value(group))
        )
        mapped = spec.color_map.get(str(group)) or spec.color_map.get(str(label))
        color = mapped or palette[i % len(palette)]
        xs = _x_series(part, spec).tolist()
        tps = part["timepoint"].tolist()
        counts = part["n"].astype(int).tolist()
        if has_y:
            q1, q3 = part["q1"].tolist(), part["q3"].tolist()
            fig.add_trace(
                go.Scatter(
                    x=xs + xs[::-1],
                    y=q3 + q1[::-1],
                    fill="toself",
                    fillcolor=_hex_rgba(color, _POPULATION_BAND_ALPHA),
                    line={"width": 0},
                    mode="lines",
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=str(label),
                    name=f"IQR · {label}" if label else "IQR",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=part["median"].tolist(),
                    mode="lines+markers",
                    line={"color": color, "width": 2},
                    marker={"color": color, "size": max(int(spec.marker_size) - 1, 3)},
                    name=label or f"median {short_axis_label(str(y))}",
                    legendgroup=str(label),
                    customdata=[[None, tp, label, n] for tp, n in zip(tps, counts, strict=True)],
                    hovertemplate=(
                        "t=%{customdata[1]}<br>" + (f"{label}<br>" if label else "") + "median=%{y:.4g}<br>"
                        "n=%{customdata[3]}<extra></extra>"
                    ),
                )
            )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=counts,
                mode="lines",
                line={"color": color, "width": 1.5 if has_y else 2, "dash": "dot" if has_y else "solid"},
                name=(f"{label} · objects" if label else "objects") if has_y else (label or "objects per frame"),
                legendgroup=str(label),
                showlegend=not has_y or not grouped,
                customdata=[[None, tp, label, n] for tp, n in zip(tps, counts, strict=True)],
                hovertemplate="t=%{customdata[1]}<br>"
                + (f"{label}<br>" if label else "")
                + "objects=%{y}<extra></extra>",
                **count_axis,
            )
        )
    y_title = f"median {short_axis_label(str(y))} (IQR band)" if has_y else _POPULATION_COUNT_TITLE
    fig.update_layout(xaxis={"title": _x_axis_title(spec)}, yaxis={"title": y_title}, hovermode="closest")
    if has_y:
        fig.update_layout(
            yaxis2={
                "title": _POPULATION_COUNT_TITLE,
                "overlaying": "y",
                "side": "right",
                "showgrid": False,
                "rangemode": "tozero",
                "automargin": True,
            }
        )
    _apply_theme(fig)
    _add_note(fig, note)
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


# --- Dose-response chart ---

# The Data Viewer's per-well dose-response chart. It is drawn from a per-well table
# (bfs2.analytics.dose_response.dose_chart_data), not a ChartSpec frame, so it is not
# one of CHART_TYPES; the plate view mode offers it as a primary chart type.
DOSE_RESPONSE_CHART = "dose_response"
_DOSE_PALETTE = ("#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3", "#FF6692", "#B6E880")
_VEHICLE_COLOR = "#9aa0aa"
_POSCON_COLOR = "#f5f5f5"
_DOSE_GROUP_ALL = "all wells"


def dose_level_summary(wells, value: str = "value") -> list[tuple[float, float, float, int]]:
    """``(dose, mean, sd, n)`` per distinct dose of ``wells`` (pure), doses ascending.

    ``sd`` is the sample SD of the wells at that dose (0 for a single well); non-finite values are skipped.
    """
    import numpy as np

    out: list[tuple[float, float, float, int]] = []
    doses = np.asarray(wells["dose"], dtype=float)
    values = np.asarray(wells[value], dtype=float)
    keep = np.isfinite(doses) & np.isfinite(values)
    for dose in np.unique(doses[keep]):
        vals = values[keep & (doses == dose)]
        sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
        out.append((float(dose), float(np.mean(vals)), sd, int(vals.size)))
    return out


def _dose_hover(wells, group: str | None, value: str) -> list[str]:
    site = "Metadata_Well" if "Metadata_Well" in wells.columns and wells["Metadata_Well"].notna().any() else None
    site = site or ("scene_id" if "scene_id" in wells.columns else None)
    rows = []
    for _, row in wells.iterrows():
        parts = [f"{site}: {row[site]}"] if site else []
        if group:
            parts.append(f"{group}: {row[group]}")
        parts.append(f"dose: {row['dose']:.4g}" if row["role"] == "treated" else f"role: {row['role']}")
        parts.append(f"{value}: {row[value]:.4g}")
        if "n_objects" in wells.columns:
            parts.append(f"objects: {int(row['n_objects'])}")
        rows.append("<br>".join(parts))
    return rows


def build_dose_response(
    wells,
    axis,
    *,
    value: str = "value",
    group: str | None = None,
    color_map: dict | None = None,
    y_title: str = "",
):
    """Per-well readouts against a log dose axis, the vehicle at the left margin (pure figure code).

    ``wells`` has one row per well (or site) with ``dose``, ``role`` (``treated``/``vehicle``/
    ``poscon``/``undosed``) and ``value``, plus ``group`` when given. ``axis`` is a
    :class:`bfs2.analytics.dose_response.DoseAxis`: the vehicle wells sit at its ``vehicle_x``
    behind an axis-break mark, under a ``vehicle`` tick. Positive controls (no dose of their own)
    sit one dilution step above the top dose under a ``poscon`` tick. Each group gets its wells as
    markers and its per-dose mean +/- SD (:func:`dose_level_summary`) as a line with error bars.
    Undosed wells are left out.
    """
    import math

    import plotly.graph_objects as go

    color_map = color_map or {}
    roles = wells["role"].astype(str)
    treated = wells[(roles == "treated").to_numpy(dtype=bool)]
    if treated.empty:
        return _empty_figure("No well has a dose above 0: set concentrations in the plate map.")
    fig = go.Figure()
    labels = treated[group].astype("string").fillna(_MISSING_LABEL) if group else None
    order = _ordered_groups(labels.tolist(), _MISSING_LABEL) if labels is not None else [_DOSE_GROUP_ALL]
    spare = iter(c for c in _DOSE_PALETTE * 4 if c not in color_map.values())
    for name in order:
        part = treated if labels is None else treated[(labels == name).to_numpy(dtype=bool)]
        color = color_map.get(str(name)) or next(spare, _DOSE_PALETTE[0])
        legend = str(name)
        fig.add_trace(
            go.Scatter(
                x=part["dose"].tolist(),
                y=part[value].tolist(),
                mode="markers",
                name=legend,
                legendgroup=legend,
                marker={"color": color, "size": 9, "opacity": 0.85},
                hovertext=_dose_hover(part, group, value),
                hoverinfo="text",
            )
        )
        levels = dose_level_summary(part, value)
        fig.add_trace(
            go.Scatter(
                x=[lv[0] for lv in levels],
                y=[lv[1] for lv in levels],
                error_y={"type": "data", "array": [lv[2] for lv in levels], "visible": True, "thickness": 1.2},
                mode="lines+markers",
                name=f"{legend} mean ± SD",
                legendgroup=legend,
                showlegend=False,
                line={"color": color, "width": 1.5, "dash": "dot"},
                marker={"color": color, "size": 5, "symbol": "line-ew-open"},
                hoverinfo="skip",
            )
        )
    tickvals, ticktext = list(axis.tickvals), list(axis.ticktext)
    lo, hi = axis.range_log10
    vehicle = wells[(roles == "vehicle").to_numpy(dtype=bool)]
    if not vehicle.empty and axis.vehicle_x is not None:
        fig.add_trace(
            go.Scatter(
                x=[axis.vehicle_x] * len(vehicle),
                y=vehicle[value].tolist(),
                mode="markers",
                name="vehicle",
                marker={"color": _VEHICLE_COLOR, "size": 9, "symbol": "diamond-open", "line": {"width": 2}},
                hovertext=_dose_hover(vehicle, group, value),
                hoverinfo="text",
            )
        )
    poscon = wells[(roles == "poscon").to_numpy(dtype=bool)]
    if not poscon.empty:
        poscon_x = float(treated["dose"].max()) * axis.step
        hi = max(hi, math.log10(poscon_x) + 0.15)
        tickvals.append(poscon_x)
        ticktext.append("poscon")
        fig.add_trace(
            go.Scatter(
                x=[poscon_x] * len(poscon),
                y=poscon[value].tolist(),
                mode="markers",
                name="positive control",
                marker={"color": _POSCON_COLOR, "size": 9, "symbol": "x-thin-open", "line": {"width": 2}},
                hovertext=_dose_hover(poscon, group, value),
                hoverinfo="text",
            )
        )
    if axis.break_x is not None:
        # The axis break between the vehicle placeholder and the first real dose.
        fig.add_annotation(
            x=math.log10(axis.break_x), y=0, xref="x", yref="paper", text="⫽", showarrow=False, yshift=-2
        )
    fig.update_xaxes(type="log", tickvals=tickvals, ticktext=ticktext, range=[lo, hi], title_text=axis.title)
    fig.update_yaxes(title_text=y_title or short_axis_label(value))
    if group:
        fig.update_layout(legend_title_text=short_axis_label(group))
    return _apply_theme(fig)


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
