"""
Fast Plotly trace builders for the Data Viewer's per-track charts.

Drop-in replacements for :mod:`bfs2.analytics.track_plots`' ``_build_scatter``,
``_build_line``, ``_build_trellis`` and ``build_scatter3d``, with the same
``(df, spec) -> go.Figure`` contract (see :data:`FAST_DISPATCH`), producing the
same picture and the same click/selection payloads, only faster.

Why the originals are slow: every trace hands Plotly Python lists -- a per-point
colour *string* list and a list-of-lists ``customdata`` -- which Plotly
validates element by element (``ColorValidator`` runs a regex per point) and then
deep-copies on ``add_trace``. On the lattice (50 tracks, 42k rows) that is
0.7-1.9 s per line chart, almost all of it validation, not the trace count.

What these builders do instead:

- **Host arrays.** Coordinates are NumPy arrays (a 2-D integer X such as the
  frame index keeps its dtype, so it ships as the same compact ``int16`` typed
  array as before) and ``customdata`` is a 2-D object array holding the same
  Python values as the old rows (``[track_id, timepoint, class, y]`` in 2-D, plus
  ``[scene, object_id]`` when the frame has object ids; ``[track_id, timepoint?]``
  in 3-D, or the 2-D layout for per-object rows), so the payload decodes to the
  same rows. An object array serializes as JSON lists, never base64, so
  ``selectedData`` keeps it.
  NumPy is used directly, not ``get_array_module()``: Plotly serializes host
  arrays only.
- **Per-point class colour as numbers.** ``marker.color`` is an integer code per
  point into a discrete colorscale whose stops ARE the palette colours (code
  ``i`` sits exactly on stop ``i``), so every point renders in the colour
  ``color_map.get(str(value), unmapped)`` gave it before, without validating one
  colour string per point. A track that changes class is still one continuous
  path with per-point marker colours.
- **2-D: one trace per track, as before.** Same trace order, names, default
  colorway colours, legend groups and legend entries. Grouping tracks into one
  trace per colour was measured and rejected for 2-D: it changes which tracks are
  drawn on top in dense plots (9.8% of pixels differed on the lattice line chart,
  against 1.5% for per-track WebGL, all of it anti-aliasing), while per-track
  costs only ~15 ms more to build and loads as fast in the browser.
- **3-D: one trace per line colour.** An old trajectory trace took its line
  colour from the template colorway by trace index; tracks sharing a colorway
  slot are concatenated into one ``Scatter3d`` with an all-NaN gap row between
  tracks, so a line never joins two tracks and at most ``len(colorway)`` traces
  are drawn. The 3-D scene is depth-tested, so draw order does not change the
  picture (pixel-identical on the lattice), and the browser renders 10 traces
  1.6x faster than 150.
- **WebGL above a point threshold.** 2-D figures plotting more than
  :data:`WEBGL_MIN_POINTS` points use ``go.Scattergl``; smaller ones keep SVG
  ``go.Scatter`` (sharper, and no WebGL context: browsers cap live contexts at
  about 16 per page, and every WebGL figure holds one). The choice is per figure
  so all data traces share one layer.

Track order (``groupby(sort=False)``), the within-track sort (``g.sort_values``:
quicksort, NaN last, ties in the same order), facets and their cap, legend
proxies, axis titles, dual Y axis, the 3-D trajectory cap and the grey
unselected overlay all follow the originals.

What differs from the originals:

- ``marker.color`` is numeric (codes + ``colorscale``/``cmin``/``cmax``) rather
  than a list of colour strings.
- 3-D trajectory traces hold several tracks; ``pointNumber`` indexes the grouped
  trace (customdata still carries each point's own track id and timepoint).
- WebGL and SVG anti-alias differently, and a click over several overlapping
  markers can return a different one of them (WebGL picks the nearest point,
  SVG the first trace's point under the marker radius).
- Plotly draws the WebGL layer ABOVE the SVG layer, so an SVG overlay added on
  top of a WebGL figure (regression fit, double-click highlight) would land under
  the data. :func:`promote_overlays_to_webgl` redraws such overlays as WebGL.
"""

from __future__ import annotations

from math import ceil

import numpy as np
import pandas as pd

from bfs2.analytics import track_plots as tp
from bfs2.analytics.store_filters import TRACK_SCOPE_COLUMNS

__all__ = [
    "FAST_DISPATCH",
    "WEBGL_MIN_POINTS",
    "build_line",
    "build_scatter",
    "build_scatter3d",
    "build_trellis",
    "promote_overlays_to_webgl",
]

# 2-D figures plotting more points than this render through WebGL (go.Scattergl).
# Plotly's own guidance puts SVG's comfortable limit around 10k points; below it
# SVG is crisper and does not spend one of the page's ~16 WebGL contexts.
WEBGL_MIN_POINTS = 10_000

# The template track_plots._apply_theme applies to every figure; the old per-track
# 3-D traces took their default line colour from ITS colorway by trace index.
_THEME_TEMPLATE = "plotly_dark"

# Row position marking a gap (a break in the path) between two tracks.
_GAP = -1


def _colorway() -> tuple[str, ...]:
    import plotly.io as pio

    return tuple(pio.templates[_THEME_TEMPLATE].layout.colorway)


def _trace_class(n_points: int):
    """``go.Scattergl`` above :data:`WEBGL_MIN_POINTS` plotted points, else ``go.Scatter``."""
    import plotly.graph_objects as go

    return go.Scattergl if n_points > WEBGL_MIN_POINTS else go.Scatter


def _object_values(series: pd.Series) -> np.ndarray:
    """1-D object array of the column's ``tolist()`` values (what the old rows held)."""
    values = series.tolist()
    return np.fromiter(values, dtype=object, count=len(values))


def _values(series: pd.Series) -> np.ndarray:
    """Host array of a plotted 2-D column: a NumPy numeric dtype is kept as is.

    Integer frame indices then serialize as the same compact typed array the old
    Series did. Anything else (nullable, string, boolean, datetime) goes through
    :func:`_gap_values`.
    """
    if isinstance(series.dtype, np.dtype) and series.dtype.kind in "iuf":
        return series.to_numpy()
    return _gap_values(series)[0]


def _gap_values(series: pd.Series) -> tuple[np.ndarray, object]:
    """Host array for a plotted column, plus the value that breaks a path at a gap.

    Numeric columns become float64 with NaN gaps (integers only while every value
    is exact in float64, i.e. below 2**53). Anything else -- strings, booleans,
    datetimes, huge integers -- stays an object array of the column's own Python
    values with ``None`` gaps, which is what Plotly received before.
    """
    dtype = series.dtype
    if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
        values = series.to_numpy(dtype=np.float64, na_value=np.nan)
        if pd.api.types.is_float_dtype(dtype):
            return values, np.nan
        finite = values[~np.isnan(values)]
        if not finite.size or float(np.abs(finite).max()) < 2.0**53:
            return values, np.nan
    return _object_values(series), None


def _take(values: np.ndarray, order: np.ndarray, gap) -> np.ndarray:
    """``values[order]`` with ``gap`` written wherever ``order`` holds :data:`_GAP`."""
    is_gap = order < 0
    if not is_gap.any():
        return values[order]
    out = values[np.where(is_gap, 0, order)]
    out[is_gap] = gap
    return out


def _sort_key(series: pd.Series) -> tuple[np.ndarray, np.ndarray] | None:
    """``(values, na_mask)`` that ``DataFrame.sort_values`` sorts this column on.

    Covers numeric columns, NumPy-backed or masked (``Int64``/``Float64``): pandas
    hands ``nargsort`` the same non-NA values either way. Returns ``None`` for any
    other dtype; :func:`_run_order` then sorts through pandas itself.
    """
    dtype = series.dtype
    if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        return None
    na = series.isna().to_numpy()
    if isinstance(dtype, np.dtype):
        return series.to_numpy(), na
    numpy_dtype = getattr(dtype, "numpy_dtype", None)
    if numpy_dtype is None:
        return None
    return series.to_numpy(dtype=numpy_dtype, na_value=numpy_dtype.type(0)), na


def _run_order(run: np.ndarray, key: pd.Series, key_arrays) -> np.ndarray:
    """Positions of ``run`` reordered like ``df.iloc[run].sort_values(key.name)``.

    Replicates pandas' ``nargsort`` (quicksort on the non-NA values in row order,
    NA rows appended in row order) so tied values come out in the same order the
    old per-group ``sort_values`` produced.
    """
    if key_arrays is None:
        sub = key.iloc[run].reset_index(drop=True)
        return run[sub.sort_values(kind="quicksort").index.to_numpy()]
    values, na = key_arrays
    sub = values[run]
    sub_na = na[run]
    if not sub_na.any():
        return run[sub.argsort(kind="quicksort")]
    idx = np.arange(len(run))
    ordered = idx[~sub_na][sub[~sub_na].argsort(kind="quicksort")]
    return run[np.concatenate([ordered, idx[sub_na]])]


def _track_runs(df: pd.DataFrame, track_col: str | None, sort_col: str, positions=None, limit=None) -> list[np.ndarray]:
    """Row positions of each track, in ``groupby(track_col, sort=False)`` order.

    Each run is ordered like ``g.sort_values(sort_col)``. Rows with a missing
    track id are dropped (as ``groupby`` drops them). ``positions`` restricts the
    rows considered; ``limit`` keeps only the first ``limit`` tracks. With no
    track column the whole frame is one run.
    """
    if positions is None:
        positions = np.arange(len(df))
    key = df[sort_col]
    key_arrays = _sort_key(key)
    if track_col is None:
        return [_run_order(positions, key, key_arrays)]
    codes, _ = pd.factorize(df[track_col].iloc[positions], sort=False)
    keep = codes >= 0
    if limit is not None:
        keep &= codes < limit
    if not keep.all():
        positions = positions[keep]
        codes = codes[keep]
    if not len(codes):
        return []
    by_track = np.argsort(codes, kind="stable")
    sorted_codes = codes[by_track]
    runs = np.split(positions[by_track], np.flatnonzero(np.diff(sorted_codes)) + 1)
    return [_run_order(run, key, key_arrays) for run in runs]


def _join_runs(runs: list[np.ndarray], trailing_gap: bool = False) -> np.ndarray:
    """Concatenate runs with a :data:`_GAP` between consecutive runs (and after the last)."""
    parts: list[np.ndarray] = []
    gap = np.array([_GAP], dtype=np.intp)
    for i, run in enumerate(runs):
        if i:
            parts.append(gap)
        parts.append(run)
    if trailing_gap:
        parts.append(gap)
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.intp)


def _colour_groups(n_runs: int, first_index: int, n_colours: int) -> list[tuple[int, list[int]]]:
    """Group run indices by the colorway slot their old per-track trace would get.

    Run ``k`` was trace ``first_index + k``, coloured ``colorway[(first_index + k) %
    n_colours]``. Groups come back ordered by their first run.
    """
    groups: dict[int, list[int]] = {}
    for k in range(n_runs):
        groups.setdefault((first_index + k) % n_colours, []).append(k)
    return list(groups.items())


class _PointColours:
    """Per-row marker colours as palette codes, mapped like ``track_plots._marker_colors``.

    Each row's colour is ``color_map.get(str(value), _UNMAPPED_MARKER_COLOR)`` of its
    ``color_by`` value, as before; it is shipped as an integer code into a discrete
    colorscale whose stop ``i`` is ``palette[i]``.
    """

    def __init__(self, series: pd.Series, color_map: dict[str, str]):
        keys = np.fromiter((str(v) for v in series.tolist()), dtype=object, count=len(series))
        key_codes, uniques = pd.factorize(keys, sort=False)
        colours = [color_map.get(k, tp._UNMAPPED_MARKER_COLOR) for k in uniques]
        palette = list(dict.fromkeys(colours))
        slot = np.array([palette.index(c) for c in colours], dtype=np.intp)
        self.palette = palette
        self.codes = slot[key_codes].astype(np.min_scalar_type(max(len(palette) - 1, 0)))

    def marker_props(self, order: np.ndarray) -> dict:
        n = len(self.palette)
        if n == 0:
            # An empty frame (e.g. a playback timepoint with no objects): the old
            # builder sent an empty colour list.
            return {"color": []}
        if n == 1:
            scale = [[0.0, self.palette[0]], [1.0, self.palette[0]]]
        else:
            scale = [[i / (n - 1), colour] for i, colour in enumerate(self.palette)]
        # Gap rows get code 0; they have no position, so they are never drawn.
        return {
            "color": _take(self.codes, order, 0),
            "colorscale": scale,
            "cmin": 0,
            "cmax": max(n - 1, 1),
            "showscale": False,
        }


def _point_colours(df: pd.DataFrame, color_by: str | None, color_map: dict[str, str]) -> _PointColours | None:
    """``None`` wherever ``track_plots._marker_colors`` returned ``None``."""
    if not color_by or color_by not in df.columns or not color_map:
        return None
    return _PointColours(df[color_by], color_map)


def _customdata_columns(df: pd.DataFrame, spec) -> list[np.ndarray] | None:
    """Columns of ``track_plots._customdata_rows`` but the Y value: track id, timepoint, class,
    then the object key (scene, object id) when the frame carries ``object_id`` and ``timepoint``."""
    cols = df.columns
    if spec.track_col not in cols:
        return None
    if "timepoint" in cols:
        times = _object_values(df["timepoint"])
    elif spec.x in cols:
        times = _object_values(df[spec.x])
    else:
        times = np.full(len(df), None, dtype=object)
    color_by = tp._normalize_color_by(spec.color_by)
    if color_by and color_by in cols:
        classes = _object_values(df[color_by])
    else:
        classes = np.full(len(df), None, dtype=object)
    columns = [_object_values(df[spec.track_col]), times, classes]
    if tp._has_object_keys(cols):
        columns += [_point_scenes(df), _object_values(df["object_id"])]
    return columns


def _point_scenes(df: pd.DataFrame) -> np.ndarray:
    """1-D object array of ``track_plots.point_scenes`` (composite in a multi-project frame)."""
    return np.fromiter(tp.point_scenes(df), dtype=object, count=len(df))


def _customdata(columns: list[np.ndarray] | None, order: np.ndarray) -> np.ndarray | None:
    """2-D object customdata for the rows in ``order`` (gap rows are all ``None``)."""
    if columns is None:
        return None
    out = np.empty((len(order), len(columns)), dtype=object)
    for i, col in enumerate(columns):
        out[:, i] = _take(col, order, None)
    return out


def _with_y(columns: list[np.ndarray] | None, df: pd.DataFrame, ycol: str) -> list[np.ndarray] | None:
    """The 2-D customdata columns with the ``ycol`` value after the class
    (``[tid, t, class, y]``, then ``[scene, object_id]`` when present)."""
    if columns is None:
        return None
    return [*columns[:3], _object_values(df[ycol]), *columns[3:]]


def build_scatter(df, spec, markers: bool = True):
    """Fast ``track_plots._build_scatter``: one markers trace per Y column (``markers`` is unused there too)."""
    import plotly.graph_objects as go

    color_by = tp._normalize_color_by(spec.color_by)
    y_cols = tp._y_columns(df, spec) or [spec.y]
    multi = len(y_cols) > 1
    colours = _point_colours(df, color_by, spec.color_map) if not multi else None
    class_colored = bool(color_by and spec.color_map)
    trace_cls = _trace_class(len(df) * len(y_cols))
    order = np.arange(len(df))
    x_values = _values(tp._x_series(df, spec))
    cd_columns = _customdata_columns(df, spec)

    traces = []
    for ycol in y_cols:
        marker: dict = {"size": spec.marker_size}
        if colours is not None:
            marker.update(colours.marker_props(order))
        customdata = _customdata(_with_y(cd_columns, df, ycol), order)
        traces.append(
            trace_cls(
                x=x_values,
                y=_values(df[ycol]),
                mode="markers",
                name=ycol,
                marker=marker,
                customdata=customdata,
                hovertemplate=tp._HOVERTEMPLATE if customdata is not None else None,
                showlegend=multi,
            )
        )
    fig = go.Figure(data=traces)
    fig.update_layout(xaxis={"title": tp._x_axis_title(spec)}, yaxis={"title": tp.short_axis_label(y_cols[0])})
    tp._maybe_dual_axis(fig, spec, y_cols)
    if class_colored and not multi:
        tp.add_class_legend(fig, spec.color_map, df[color_by].unique())
    return fig


def build_line(df, spec, markers: bool = False):
    """Fast ``track_plots._build_line``: one x-ordered path per track, built from host arrays."""
    import plotly.graph_objects as go

    color_by = tp._normalize_color_by(spec.color_by)
    y_cols = tp._y_columns(df, spec) or [spec.y]
    mode = "lines+markers" if markers else "lines"
    has_track = spec.track_col in df.columns
    # Class shows as per-point marker colour, so a class-coloured line gets markers.
    class_colored = bool(color_by and spec.color_map)
    if class_colored and mode == "lines":
        mode = "lines+markers"
    multi_y = len(y_cols) > 1

    runs = _track_runs(df, spec.track_col if has_track else None, spec.x)
    tids = df[spec.track_col].to_numpy() if has_track else None
    trace_cls = _trace_class(sum(len(r) for r in runs) * len(y_cols))
    x_values = _values(tp._x_series(df, spec))
    # In multi-Y mode each feature's own colour labels it; class colours only in single-Y.
    colours = _point_colours(df, color_by, spec.color_map) if not multi_y else None
    cd_columns = _customdata_columns(df, spec) if has_track else None

    traces = []
    for ycol in y_cols:
        y_values = _values(df[ycol])
        cd_y = _with_y(cd_columns, df, ycol)
        for k, run in enumerate(runs):
            marker: dict = {"size": spec.marker_size}
            if colours is not None:
                marker.update(colours.marker_props(run))
            customdata = _customdata(cd_y, run)
            name = ycol if multi_y else (f"{spec.track_col} {tids[run[0]]}" if tids is not None else ycol)
            traces.append(
                trace_cls(
                    x=x_values[run],
                    y=y_values[run],
                    mode=mode,
                    name=name,
                    marker=marker,
                    customdata=customdata,
                    hovertemplate=tp._HOVERTEMPLATE if customdata is not None else None,
                    # One legend entry per feature in multi-Y mode, none otherwise.
                    showlegend=multi_y and k == 0,
                    legendgroup=ycol,
                )
            )
    fig = go.Figure(data=traces)
    fig.update_layout(xaxis={"title": tp._x_axis_title(spec)}, yaxis={"title": tp.short_axis_label(y_cols[0])})
    tp._maybe_dual_axis(fig, spec, y_cols)
    if class_colored and not multi_y:
        tp.add_class_legend(fig, spec.color_map, df[color_by].unique())
    return fig


def build_trellis(df, spec):
    """Fast ``track_plots._build_trellis``: per-facet, per-track paths built from host arrays."""
    from plotly.subplots import make_subplots

    facet = spec.facet_by or spec.track_col
    if facet not in df.columns:
        facet = spec.track_col
    color_by = tp._normalize_color_by(spec.color_by)
    has_track = spec.track_col in df.columns
    has_facet = facet in df.columns
    mode = "lines+markers" if bool(color_by and spec.color_map) else "lines"

    if has_facet:
        # Same facets as the original: distinct non-NaN values in first-appearance
        # order, capped at max_facets; rows of dropped / NaN facets are not drawn.
        facet_codes, uniques = pd.factorize(df[facet], sort=False)
        facet_values = list(uniques[: spec.max_facets])
        kept = np.flatnonzero((facet_codes >= 0) & (facet_codes < len(facet_values)))
        facet_rows = [kept[facet_codes[kept] == i] for i in range(len(facet_values))]
    else:
        facet_values = [None]
        kept = np.arange(len(df))
        facet_rows = [kept]

    n = len(facet_values)
    cols = max(1, min(spec.trellis_cols, n))
    rows = max(1, ceil(n / cols))
    titles = [f"{facet}={v}" for v in facet_values] if has_facet else None
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles)

    track_col = spec.track_col if has_track else None
    facet_runs = [_track_runs(df, track_col, spec.x, positions=r) for r in facet_rows]
    tids = df[spec.track_col].to_numpy() if has_track else None
    trace_cls = _trace_class(sum(len(r) for runs in facet_runs for r in runs))
    x_values = _values(tp._x_series(df, spec))
    y_values = _values(df[spec.y])
    colours = _point_colours(df, color_by, spec.color_map)
    cd_columns = _with_y(_customdata_columns(df, spec), df, spec.y) if has_track else None

    traces, trace_rows, trace_cols = [], [], []
    for idx, runs in enumerate(facet_runs):
        for run in runs:
            marker: dict = {"size": spec.marker_size}
            if colours is not None:
                marker.update(colours.marker_props(run))
            customdata = _customdata(cd_columns, run)
            traces.append(
                trace_cls(
                    x=x_values[run],
                    y=y_values[run],
                    mode=mode,
                    name=f"{spec.track_col} {tids[run[0]]}" if tids is not None else spec.y,
                    marker=marker,
                    customdata=customdata,
                    hovertemplate=tp._HOVERTEMPLATE if customdata is not None else None,
                    showlegend=False,
                )
            )
            trace_rows.append(idx // cols + 1)
            trace_cols.append(idx % cols + 1)
    if traces:
        fig.add_traces(traces, rows=trace_rows, cols=trace_cols)
    fig.update_xaxes(title_text=tp._x_axis_title(spec))
    if bool(color_by and spec.color_map):
        tp.add_class_legend(fig, spec.color_map, df[color_by].iloc[kept].unique())
    # Same height / pan / click semantics as track_plots._build_trellis (F13/F56/F57/F60).
    if spec.fill_height or rows <= 1:
        fig.update_layout(autosize=True, height=None, dragmode="pan", clickmode="event+select")
    else:
        fig.update_layout(height=rows * spec.panel_height, dragmode="pan", clickmode="event+select")
    return fig


def _scatter3d_customdata_columns(df: pd.DataFrame, track_col: str) -> list[np.ndarray] | None:
    """Columns of ``track_plots._scatter3d_customdata``: track id, then timepoint when present;
    the 2-D layout with the object key when the frame carries one."""
    if tp._has_object_keys(df.columns):
        none = np.full(len(df), None, dtype=object)
        tids = _object_values(df[track_col]) if track_col in df.columns else none
        return [tids, _object_values(df["timepoint"]), none, none, _point_scenes(df), _object_values(df["object_id"])]
    if track_col not in df.columns:
        return None
    columns = [_object_values(df[track_col])]
    if "timepoint" in df.columns:
        columns.append(_object_values(df["timepoint"]))
    return columns


_TRACK_KEY_COLUMN = "__track_key"


def _with_track_key(df: pd.DataFrame, track_col: str) -> tuple[pd.DataFrame, str]:
    """``(frame, column)`` whose column groups the rows into tracks (:func:`track_plots.track_keys`).

    ``track_col`` itself unless the frame carries the scene (and project) columns, where
    a track id repeats; then a copy with a per-track key column.
    """
    if not any(c in df.columns for c in TRACK_SCOPE_COLUMNS):
        return df, track_col
    return df.assign(**{_TRACK_KEY_COLUMN: tp.track_keys(df, track_col)}), _TRACK_KEY_COLUMN


def _grey_trajectories(udf: pd.DataFrame, spec, xcol: str, ycol: str, zcol: str):
    """The unselected tracks as ONE gap-separated grey line trace, budgeted like the original.

    Tracks are taken whole in first-appearance order while fewer than
    ``_MAX_UNSELECTED_3D_POINTS`` points have been used (the last one may cross it),
    each ordered by timepoint and followed by a gap.
    """
    import plotly.graph_objects as go

    keyed, key_col = _with_track_key(udf, spec.track_col)
    codes, uniques = pd.factorize(keyed[key_col], sort=False)
    sizes = np.bincount(codes[codes >= 0], minlength=len(uniques))
    before = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    n_tracks = int(np.searchsorted(before, tp._MAX_UNSELECTED_3D_POINTS, side="left"))
    runs = _track_runs(keyed, key_col, "timepoint", limit=n_tracks)
    order = _join_runs(runs, trailing_gap=True)
    is_gap = order < 0
    rows = np.where(is_gap, 0, order)

    def _gap_list(col: str) -> list:
        # The same Python lists the original sent (rounded centroids are shorter as
        # JSON text than as base64 float64), with None between tracks.
        values = udf[col].iloc[rows].tolist()
        for i in np.flatnonzero(is_gap):
            values[i] = None
        return values

    return go.Scatter3d(
        x=_gap_list(xcol),
        y=_gap_list(ycol),
        z=_gap_list(zcol),
        mode="lines+markers",
        line={"color": "lightgrey", "width": 1},
        marker={"size": max(1, spec.marker_size - 3), "color": "lightgrey"},
        opacity=float(spec.unselected_opacity),
        customdata=None,
        hoverinfo="skip",
        showlegend=False,
        name="unselected",
    )


def build_scatter3d(df, spec):
    """Fast ``track_plots.build_scatter3d`` (mean / trajectory / playback modes, grey context)."""
    import plotly.graph_objects as go

    cols = list(getattr(df, "columns", []))
    color_by = tp._normalize_color_by(spec.color_by)
    if spec.anim_timepoint is not None and "timepoint" in cols:
        df = df[df["timepoint"] == spec.anim_timepoint]
        cols = list(df.columns)

    def _pick(axis: str, fallback: str | None) -> str | None:
        name = f"centroid_{axis}"
        if name in cols:
            return name
        if fallback and fallback in cols:
            return fallback
        return None

    xcol = _pick("x", spec.x)
    ycol = _pick("y", spec.y)
    zcol = "centroid_z" if "centroid_z" in cols else None
    if zcol is None:
        taken_cols = {xcol, ycol}
        zcol = next((c for c in cols if "centroid" in c.lower() and c not in taken_cols), None)
    if not xcol or not ycol or not zcol:
        return tp._empty_figure(
            tp._centroid_columns_problem(cols) or "Need 3D centroid columns (x/y/z) for the spatial scatter."
        )

    trajectory_mode = "timepoint" in cols and spec.anim_timepoint is None and spec.track_col in cols
    traces = []
    udf = getattr(spec, "unselected_df", None)
    if udf is not None and len(getattr(udf, "index", [])) and {xcol, ycol, zcol} <= set(getattr(udf, "columns", [])):
        ucols = set(udf.columns)
        if "timepoint" in ucols and spec.track_col in ucols:
            traces.append(_grey_trajectories(udf, spec, xcol, ycol, zcol))
        else:
            if len(udf) > tp._MAX_UNSELECTED_3D_POINTS:
                udf = udf.iloc[:: max(1, len(udf) // tp._MAX_UNSELECTED_3D_POINTS)]
            traces.append(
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

    colours = _point_colours(df, color_by, spec.color_map)
    cd_columns = _scatter3d_customdata_columns(df, spec.track_col)
    hovertemplate = tp._scatter3d_hovertemplate(cols, spec.track_col, cd_columns is not None)

    annotation = None
    if trajectory_mode:
        keyed, key_col = _with_track_key(df, spec.track_col)
        total_tracks = int(keyed[key_col].nunique())
        runs = _track_runs(keyed, key_col, "timepoint", limit=tp._MAX_3D_TRAJECTORY_TRACKS)
        xs, ys, zs = (_gap_values(df[c])[0] for c in (xcol, ycol, zcol))
        colorway = _colorway()
        # Tracks sharing the colorway slot their old per-track trace had are one trace.
        for slot, members in _colour_groups(len(runs), len(traces), len(colorway)):
            order = _join_runs([runs[k] for k in members])
            marker: dict = {"size": spec.marker_size}
            if colours is not None:
                marker.update(colours.marker_props(order))
            else:
                marker["color"] = colorway[slot]
            traces.append(
                go.Scatter3d(
                    x=_take(xs, order, np.nan),
                    y=_take(ys, order, np.nan),
                    z=_take(zs, order, np.nan),
                    mode="lines+markers",
                    line={"color": colorway[slot]},
                    marker=marker,
                    customdata=_customdata(cd_columns, order),
                    hovertemplate=hovertemplate,
                    showlegend=False,
                )
            )
        if total_tracks > len(runs):
            annotation = f"Showing {len(runs)} of {total_tracks} tracks — select fewer to see all"
    else:
        order = np.arange(len(df))
        marker = {"size": spec.marker_size}
        if colours is not None:
            marker.update(colours.marker_props(order))
        traces.append(
            go.Scatter3d(
                x=_values(df[xcol]),
                y=_values(df[ycol]),
                z=_values(df[zcol]),
                mode="markers",
                marker=marker,
                customdata=_customdata(cd_columns, order),
                hovertemplate=hovertemplate,
                showlegend=False,
            )
        )

    fig = go.Figure(data=traces)
    if annotation:
        fig.add_annotation(
            text=annotation,
            showarrow=False,
            xref="paper",
            yref="paper",
            x=0.0,
            y=1.0,
            font={"size": 12, "color": tp._FONT},
        )
    fig.update_layout(
        scene={"xaxis_title": xcol, "yaxis_title": ycol, "zaxis_title": zcol},
        uirevision="bfs-scatter3d",
        clickmode="event+select",
    )
    if color_by and spec.color_map and color_by in cols:
        n_present = int(df[color_by].nunique())
        if not (color_by == spec.track_col and n_present > tp._MAX_TRACK_LEGEND):
            tp._add_class_legend_3d(fig, spec.color_map, df[color_by].unique())
    return fig


def promote_overlays_to_webgl(fig):
    """Redraw SVG overlay traces as WebGL when the figure's data is WebGL (in place).

    Plotly stacks its WebGL canvas ABOVE the SVG trace layer, so an SVG trace added
    after WebGL data traces -- the regression fit line (``add_fit_overlay``), the
    double-click highlight (``apply_dblclick_highlight``) -- would sit under the
    data instead of on top of it. Each ``go.Scatter`` that plots at least one point
    becomes an equivalent ``go.Scattergl`` appended after the other traces (it was
    added last anyway); zero-point legend proxies stay SVG. A figure without
    WebGL traces is returned untouched. Returns ``fig``.
    """
    import plotly.graph_objects as go

    if not any(isinstance(tr, go.Scattergl) for tr in fig.data):
        return fig
    kept, promoted = [], []
    for tr in fig.data:
        if isinstance(tr, go.Scatter) and tr.x is not None and any(v is not None for v in tr.x):
            props = tr.to_plotly_json()
            props.pop("type", None)
            promoted.append(go.Scattergl(props, skip_invalid=True))
        else:
            kept.append(tr)
    if promoted:
        fig.data = kept
        fig.add_traces(promoted)
    return fig


# Swap-in replacements for the matching entries of track_plots._DISPATCH.
FAST_DISPATCH = {
    "scatter": build_scatter,
    "line": lambda df, spec: build_line(df, spec, markers=False),
    "line+markers": lambda df, spec: build_line(df, spec, markers=True),
    "trellis": build_trellis,
    "scatter3d": build_scatter3d,
}
