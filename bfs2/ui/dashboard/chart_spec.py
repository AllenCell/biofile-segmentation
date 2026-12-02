"""Pure chart helpers the chart, the panels, the lineage and the fits share.

The ChartSpec builder, the per-spec data query, the time-axis units and the
double-click highlight live below every callback module so each can import them
without an import cycle.
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from bfs2.analytics.dist_agg import DistributionAggregate, build_distribution_figure, supports_aggregation
from bfs2.analytics.store_filters import _q
from bfs2.analytics.track_data import FilterSpec
from bfs2.analytics.track_plots import ChartSpec, _normalize_color_by, _x_series, build_figure
from bfs2.ui.dashboard.context import _normalize_dropdown

__all__ = [
    "apply_dblclick_highlight",
    "build_chart_spec",
    "chart_figure",
    "chart_interval_min",
    "default_chart_controls",
    "dual_axis_for_y",
    "filtered_track_ids",
    "parse_frame_interval_min",
    "query_distribution_aggregate",
    "quartile_box_frame",
    "query_for_spec",
    "read_frame_interval_min",
    "resolve_highlight_xy",
    "use_quartile_box",
    "x_units_scale",
    "x_units_to_chart",
]


# Default cap on tracks shown when no explicit selection is made.
DEFAULT_MAX_TRACKS = 50

# Cap on objects a chart plots for a scene with no tracking results, where every
# object is its own point (the charts render SVG, so keep this bounded).
DEFAULT_MAX_OBJECTS = 20_000

# A box or violin over more values than this is drawn from per-group quartiles
# computed in DuckDB (see quartile_box_frame), not from the raw values.
QUARTILE_BOX_MIN_ROWS = 50_000
# ... unless its X splits it into more groups than this (a continuous X).
MAX_QUARTILE_GROUPS = 1_000


def chart_interval_min(x_units: str | None, interval_min: float | None) -> float | None:
    """Resolve the effective minutes-per-frame for the chart X axis (pure, F32/F49).

    Returns the positive ``interval_min`` when the X-units toggle is set to a
    real-time unit (``"minutes"`` OR ``"hours"`` — both scale the timepoint axis
    from the minutes-per-frame interval); ``None`` for the ``"frames"`` (default)
    mode, a missing/non-positive interval, or a non-numeric value — leaving the X
    axis as the integer frame index. The unit (min vs h) is carried separately by
    :func:`x_units_to_chart`; the interval magnitude is the same for both.
    """
    if str(x_units) not in ("minutes", "hours"):
        return None
    try:
        value = float(interval_min)
    except (TypeError, ValueError):
        return None
    return value if value > 0.0 else None


def x_units_to_chart(x_units: str | None) -> tuple[str, str | None]:
    """Map the X-units SegmentedControl value to chart + regression units (pure, F49).

    The X-units toggle offers three options — ``"frames"``, ``"minutes"``,
    ``"hours"``. This returns ``(x_time_unit, regression_x_unit)``:

    - ``x_time_unit`` ("frames"/"minutes"/"hours") feeds
      :attr:`bfs2.analytics.track_plots.ChartSpec.x_time_unit` so a ``timepoint``
      X axis (with an interval set) is scaled + labelled "Time (min)"/"Time (h)";
    - ``regression_x_unit`` is the slope's X unit string for a time fit —
      ``"min"`` for minutes, ``"h"`` for hours — so the slope reads e.g.
      ``um^3/min`` or ``um^3/h``. Frames (the default, or any unrecognized value)
      yields ``("frames", None)`` (a bare, dimensionless slope).
    """
    unit = str(x_units)
    if unit == "minutes":
        return "minutes", "min"
    if unit == "hours":
        return "hours", "h"
    return "frames", None


def x_units_scale(x_units: str | None, interval_min: float | None) -> float:
    """Per-frame multiplier converting a timepoint (frame) to the chosen X units (F75).

    ``frames`` -> 1.0; ``minutes`` -> interval; ``hours`` -> interval / 60. Returns
    1.0 (frames) when no real-time interval applies. Used to RESCALE the retained
    fit selection's frames into the current units so a regression re-computes
    correctly when the user toggles Frames <-> Minutes <-> Hours.
    """
    iv = chart_interval_min(x_units, interval_min)
    if iv is None:
        return 1.0
    return iv / 60.0 if str(x_units) == "hours" else iv


def parse_frame_interval_min(raw: str | float | None) -> float:
    """Coerce a persisted ``frame_interval_min`` value to a positive float (pure, F32).

    The timelapse interval is stored as a string in the project's
    ``processing_parameters.csv``. Returns the parsed minutes-per-frame when it is
    a positive number, else ``1.0`` (per-frame) for a missing, blank, non-numeric,
    or non-positive value — so the X-units toggle always has a usable default.
    """
    if raw is None or raw == "":
        return 1.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 1.0
    return value if value > 0.0 else 1.0


def read_frame_interval_min(project_root: str | None) -> float:
    """Read the persisted ``frame_interval_min`` analysis param for ``project_root`` (F32).

    Loads ``<project_root>/configs/processing_parameters.csv`` (the same param the
    Load Data page persists) and returns its ``frame_interval_min`` as a positive
    float via :func:`parse_frame_interval_min`, defaulting to ``1.0`` (per-frame)
    when the project, file, or param is absent/invalid. The CSV reader is imported
    lazily so importing this module stays cheap.
    """
    if not project_root:
        return 1.0
    from pathlib import Path as _Path

    from bfs2.config.params_io import load_params_csv

    csv_path = _Path(project_root) / "configs" / "processing_parameters.csv"
    params = load_params_csv(csv_path)
    return parse_frame_interval_min(params.get("frame_interval_min"))


def build_chart_spec(
    chart_type: str,
    x: str,
    y: list[str] | str | None,
    color_by: str | None,
    facet_by: str | None,
    color_map: dict[str, str] | None = None,
    dual_axis: bool = False,
    max_facets: int | None = None,
    marker_size: int = 6,
    trellis_cols: int | None = None,
    x_time_interval_min: float | None = None,
    x_time_unit: str = "frames",
    x_bin: dict | None = None,
    y_bin: dict | None = None,
) -> ChartSpec:
    """Assemble a :class:`ChartSpec` from raw control values (pure).

    ``y`` may be a single column name or a list of feature columns (multi-Y from
    the Y ``MultiSelect``). The first entry becomes the primary :attr:`ChartSpec.y`;
    the rest become :attr:`ChartSpec.y_extra` (overlaid traces).

    ``max_facets`` (when given) caps the trellis facet count, matching the same
    user-set "Max tracks to plot" limit the timeseries query uses. ``None`` keeps
    the :class:`ChartSpec` default.

    ``marker_size`` (px) sets :attr:`ChartSpec.marker_size`, threaded from the
    "Marker size" slider so the line/scatter/trellis builders size their markers.

    ``trellis_cols`` (when given and positive) sets
    :attr:`ChartSpec.trellis_cols` — the fixed number of columns in the trellis
    grid (F13). Panels keep a constant size and extra facets extend the figure
    downward (revealed by the right-pane scroll). ``None`` keeps the default.

    ``x_time_interval_min`` (when given and positive) sets
    :attr:`ChartSpec.x_time_interval_min` so a ``timepoint`` X axis is plotted in
    minutes (``timepoint * interval``, labelled "Time (min)") — F32. ``None`` /
    non-positive keeps the frame index.

    ``x_time_unit`` ("frames"/"minutes"/"hours", default "frames") sets
    :attr:`ChartSpec.x_time_unit` so — when an interval is present — the
    ``timepoint`` X axis scales to minutes or hours (F49); the line/scatter AND
    trellis builders honor it.

    ``x_bin`` / ``y_bin`` (F68) set the per-axis binning spec
    (:attr:`ChartSpec.x_bin` / :attr:`ChartSpec.y_bin`):
    ``{"mode": "none"|"percentile"|"absolute", "value": <n bins | width>}``.
    ``None`` (default) leaves that axis unbinned (``{"mode": "none"}``), so
    :func:`bfs2.analytics.track_plots.build_figure` renders the raw chart.
    """
    if isinstance(y, str):
        y_cols = [y] if y else []
    else:
        y_cols = [c for c in (y or []) if c]
    primary = y_cols[0] if y_cols else ""
    extra = tuple(y_cols[1:])
    spec = ChartSpec(
        chart_type=chart_type,
        x=x or "timepoint",
        y=primary,
        y_extra=extra,
        color_by=_normalize_dropdown(color_by),
        facet_by=_normalize_dropdown(facet_by),
        color_map=color_map or {},
        dual_axis=bool(dual_axis) and len(y_cols) == 2,
        marker_size=int(marker_size),
        x_time_unit=str(x_time_unit),
    )
    if max_facets is not None and max_facets > 0:
        spec.max_facets = int(max_facets)
    if trellis_cols is not None and trellis_cols > 0:
        spec.trellis_cols = int(trellis_cols)
    if x_time_interval_min is not None and float(x_time_interval_min) > 0.0:
        spec.x_time_interval_min = float(x_time_interval_min)
    if isinstance(x_bin, dict):
        spec.x_bin = x_bin
    if isinstance(y_bin, dict):
        spec.y_bin = y_bin
    return spec


def dual_axis_for_y(y: list[str] | str | None) -> bool:
    """Decide whether a Y selection should plot on a DUAL Y axis (pure, F42).

    Returns ``True`` only when EXACTLY two distinct Y features are selected — the
    two-feature case where a secondary Y axis (:func:`track_plots._maybe_dual_axis`)
    keeps differently-scaled features readable. One Y (or three+) returns ``False``
    (a single shared axis / stacked overlay). Threaded into
    :func:`build_chart_spec`'s ``dual_axis`` so a 2-Y chart auto-splits the axes;
    ``build_chart_spec`` itself re-checks the count, so this is the app-side
    "default ON for 2 Y" decision.
    """
    if isinstance(y, str):
        cols = [y] if y else []
    else:
        cols = [c for c in (y or []) if c]
    return len(cols) == 2


def default_chart_controls(
    all_cols: list[str], numeric_cols: list[str], primary_y: str | None, tracked: bool
) -> tuple[str, str | None]:
    """Pick the opening chart type and X axis (pure).

    Tracked projects open on a per-track line over ``timepoint``. Without
    tracking results there are no tracks to draw and usually a single timepoint,
    so open on a feature-vs-feature scatter: X is the first numeric feature that
    is not the primary Y (falling back to ``timepoint`` / the first column).
    """
    fallback_x = "timepoint" if "timepoint" in all_cols else (all_cols[0] if all_cols else None)
    if tracked:
        return "line", fallback_x
    feature_x = next((c for c in numeric_cols if c != primary_y), None)
    return "scatter", feature_x or fallback_x


# get_table_page takes a row LIMIT; this one never truncates a scene's track ids.
_ALL_ROWS = 2**62


def filtered_track_ids(store, scene: str | None, filter_spec: FilterSpec | None = None) -> list[int]:
    """Ascending ids of the scene's tracks with at least one row passing ``filter_spec``.

    The "Max tracks to plot" cap takes the first N of THESE ids. Taking them from
    the unfiltered scene list instead (the old behaviour) let the cap pick tracks
    the filters then removed: with volume >= p90 the chart showed 5 tracks while
    52 matched. A spec with no filter beyond the scene uses the scene's track list
    directly. Rows with no track id (untracked objects) never contribute.

    Without a scene each id is listed once although every scene numbers its tracks
    from 1, so the badge counts tracks with ``store.track_count``, not ``len()`` of this.
    """
    scene = _normalize_dropdown(scene)
    if filter_spec is None:
        return store.track_ids(scene)
    spec = replace(filter_spec, scene=scene) if scene is not None else filter_spec
    if replace(spec, scene=None) == FilterSpec():
        return store.track_ids(spec.scene)
    rows = store.get_table_page(["track_id"], spec=spec, limit=_ALL_ROWS, order_by="track_id")
    return [int(t) for t in rows["track_id"].dropna().unique()]


def use_quartile_box(chart_type: str | None, n_rows: int) -> bool:
    """True when a box/violin of ``n_rows`` values is drawn from per-group quartiles (pure).

    Above :data:`QUARTILE_BOX_MIN_ROWS` the raw values would make a 15 MB figure; the
    quartiles, fences and mean per group come from DuckDB instead.
    """
    return chart_type in ("box", "violin") and int(n_rows) > QUARTILE_BOX_MIN_ROWS


def quartile_box_frame(store, spec: ChartSpec, scene: str | None, track_ids, filter_spec: FilterSpec | None):
    """The per-group box summary of a large box/violin selection, or ``None`` to draw the raw values.

    One row per (X, Color) group with ``q1``/``median``/``q3``, the fences, mean, min and
    max (:func:`bfs2.analytics.viewer_kpis.box_summary`), which ``build_figure`` draws as
    boxes. ``None`` when the selection holds at most :data:`QUARTILE_BOX_MIN_ROWS` values,
    when the store cannot run a filtered relation, or when the X would split it into more
    than :data:`MAX_QUARTILE_GROUPS` groups (a continuous X, refused by the raw builder).
    """
    if not spec.y or not callable(getattr(store, "run_filtered", None)):
        return None
    from bfs2.analytics.viewer_kpis import box_summary

    fspec = filter_spec or FilterSpec()
    if scene is not None:
        fspec = replace(fspec, scene=scene)
    if track_ids:
        fspec = replace(fspec, track_ids=tuple(int(t) for t in track_ids))
    columns = set(store.all_columns())
    keys = [c for c in dict.fromkeys((spec.x, spec.color_by)) if c and c in columns and c != spec.y]
    rel = store.run_filtered(fspec)
    try:
        sql, params = rel.narrowed(f"{_q(spec.y)} IS NOT NULL").select("COUNT(*)")
        if not use_quartile_box(spec.chart_type, rel.fetchall(sql, params)[0][0]):
            return None
        summary = box_summary(rel, spec.y, keys)
    finally:
        rel.con.close()
    n_groups = summary[spec.x].nunique(dropna=False) if spec.x in keys else 1
    return summary if n_groups <= MAX_QUARTILE_GROUPS else None


def query_for_spec(
    store,
    spec: ChartSpec,
    scene: str | None,
    track_ids: list[int] | None,
    filter_spec: FilterSpec | None = None,
    max_tracks: int | None = None,
):
    """Pull the right DataFrame for ``spec`` from the store (pure dispatch).

    ``filter_spec`` (when given) is threaded through every store query so the
    composed filters (class/timepoint/numeric/confidence) narrow the chart data
    the same way they narrow the KPIs and the table.

    ``max_tracks`` caps how many track ids the timeseries-like charts plot when
    the user has not selected specific tracks (defaults to
    :data:`DEFAULT_MAX_TRACKS`). It mirrors the "Max tracks to plot" control so
    the line chart and the trellis facets respect the same user-set limit. The
    cap applies AFTER filtering: it keeps the first N tracks that pass
    ``filter_spec`` (:func:`filtered_track_ids`). A tracked scene whose tracks
    the filters all remove gives an empty frame, not its untracked objects.
    ``scene`` is the raw picker value: "All scenes" queries every scene.
    """
    scene = _normalize_dropdown(scene)
    cap = int(max_tracks) if max_tracks and max_tracks > 0 else DEFAULT_MAX_TRACKS
    ct = spec.chart_type
    if ct == "stacked_area":
        return store.get_class_proportions(
            class_col=spec.color_by or "predicted_class", x=spec.x, scene=scene, spec=filter_spec
        )
    if ct in ("box", "violin"):
        summary = quartile_box_frame(store, spec, scene, track_ids, filter_spec)
        if summary is not None:
            return summary
    if ct in ("histogram", "box", "violin"):
        if not spec.y:
            # No Y feature picked (a cleared Y): build_figure says "Select a Y feature."
            return pd.DataFrame()
        # The colour column rides along, as in the aggregate (query_distribution_aggregate),
        # so both paths split by it (a multi-project Dataset, a Metadata_* column), and so
        # does the X a box/violin groups by (a scene, a well, a compound...); a name that
        # is not a merged column is skipped.
        return store.get_feature_distribution(
            spec.y,
            scene=scene,
            track_ids=track_ids or None,
            spec=filter_spec,
            extra_cols=[_normalize_dropdown(spec.x), _normalize_color_by(spec.color_by)],
        )
    # Timeseries-like charts (scatter/line/line+markers/trellis/bar). Always carry
    # the metadata columns the figure builder needs for per-point customdata rows
    # (track_id, timepoint, predicted_class) and hover, on TOP of the plotted
    # x/y/color/facet columns. track_id/timepoint are added by get_track_timeseries
    # itself; predicted_class is included only when the project has predictions so
    # the column reference stays valid. dataset_id (a multi-project store) rides with
    # scene_key so each point's customdata names its own project's scene
    # (track_plots.point_scenes). de-duped via dict.fromkeys (order-stable).
    all_columns = store.all_columns()
    meta = [c for c in ("predicted_class", "dataset_id") if c in all_columns]
    cols = [
        c
        for c in dict.fromkeys(
            (spec.x, "timepoint", spec.y, *spec.y_extra, spec.color_by, spec.facet_by, *meta, "object_id", "scene_key")
        )
        if c
    ]
    if not track_ids and not store.track_ids(scene):
        # No tracking results for this scene (e.g. a fixed single-timepoint
        # sample): plot every filtered object instead of an empty track set.
        return store.get_object_rows(cols, scene=scene, spec=filter_spec, limit=DEFAULT_MAX_OBJECTS)
    ids = track_ids or filtered_track_ids(store, scene, filter_spec)[:cap]
    if not ids:
        # A tracked scene whose tracks the filters all remove: an empty frame,
        # never the scene's untracked objects.
        return store.get_track_timeseries([], [], scene=scene, spec=filter_spec)
    return store.get_track_timeseries(ids, cols, scene=scene, spec=filter_spec)


def query_distribution_aggregate(
    store,
    spec: ChartSpec,
    scene: str | None,
    track_ids: list[int] | None,
    filter_spec: FilterSpec | None = None,
) -> DistributionAggregate | None:
    """The DuckDB summary that draws ``spec``'s histogram/box/violin, or ``None``.

    Same rows as :func:`query_for_spec`'s distribution frame, summarized in the
    store (bins, quartiles, fences, outliers; see :mod:`bfs2.analytics.dist_agg`),
    so a 645k-object selection sends KB instead of 7-15 MB. ``None`` when the raw
    rows are needed: :func:`~bfs2.analytics.dist_agg.supports_aggregation` refuses
    the spec (binned axes, a feature coloured by itself, a box/violin grouped by an
    X the frame carries), or the colour is not a merged column (a stale preset),
    which the raw frame skips with a note.
    """
    if not supports_aggregation(spec):
        return None
    color = _normalize_color_by(spec.color_by)
    if color is not None and color not in store.all_columns():
        return None
    return store.get_distribution_aggregate(
        spec.y,
        spec.chart_type,
        color_by=color,
        scene=_normalize_dropdown(scene),
        track_ids=track_ids or None,
        spec=filter_spec,
        nbins=int(spec.nbins),
    )


def chart_figure(
    store,
    spec: ChartSpec,
    scene: str | None,
    track_ids: list[int] | None,
    filter_spec: FilterSpec | None = None,
    max_tracks: int | None = None,
):
    """Query and draw a 2-D chart for the viewer: ``(figure, frame, aggregate)``.

    A histogram/box/violin the store can summarize is drawn from the aggregate
    (``frame`` is ``None``); every other chart from :func:`query_for_spec`'s rows
    with the fast per-track builders (``aggregate`` is ``None``). The main chart and
    every extra panel render through here, so they draw the same figure for the same
    state.
    """
    agg = query_distribution_aggregate(store, spec, scene, track_ids, filter_spec)
    if agg is not None:
        return build_distribution_figure(agg, spec), None, agg
    df = query_for_spec(store, spec, scene, track_ids, filter_spec=filter_spec, max_tracks=max_tracks)
    return build_figure(df, spec, fast=True), df, None


_HIGHLIGHTABLE_CHART_TYPES = frozenset({"scatter", "line", "line+markers", "trellis", "scatter3d"})


def resolve_highlight_xy(df, spec, track_id, timepoint, is_3d):
    """Locate the ``(track_id, timepoint)`` point's plotted ``(x, y, z)`` in THIS plot.

    The double-click highlight is cast to EVERY plot, but each plot has its own
    axes (a 3D panel uses centroids; a 2D line/scatter uses ``spec.x`` + a y
    feature), so the marker must be placed from each plot's OWN ``df`` — not the
    clicked plot's coordinates. Returns ``(x, y, z)`` (``z`` is ``None`` for 2D) of
    the first row matching ``track_id`` (and ``timepoint`` when the frame carries a
    ``timepoint`` column), or ``None`` when the point isn't in this plot (filtered
    out, a different timepoint, or axes without that point). Pure.
    """
    if track_id is None:
        return None
    cols = list(getattr(df, "columns", []))
    if spec.track_col not in cols:
        return None
    mask = df[spec.track_col] == int(track_id)
    if timepoint is not None and "timepoint" in cols:
        mask = mask & (df["timepoint"] == timepoint)
    sub = df[mask]
    if len(getattr(sub, "index", [])) == 0:
        return None
    row = sub.iloc[0]

    def _num(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    if is_3d:
        xcol = "centroid_x" if "centroid_x" in cols else spec.x
        ycol = "centroid_y" if "centroid_y" in cols else spec.y
        zcol = "centroid_z" if "centroid_z" in cols else None
        if zcol is None:
            used = {xcol, ycol}
            zcol = next((c for c in cols if "centroid" in c.lower() and c not in used), None)
        if not xcol or not ycol or not zcol or not {xcol, ycol, zcol} <= set(cols):
            return None
        return _num(row.get(xcol)), _num(row.get(ycol)), _num(row.get(zcol))
    xcol = spec.x
    ycol = spec.y[0] if isinstance(spec.y, (list, tuple)) else spec.y
    if not xcol or not ycol or xcol not in cols or ycol not in cols:
        return None
    # The X as plotted: a timepoint axis is drawn in minutes or hours, not frames.
    return _num(_x_series(sub, spec).iloc[0]), _num(row.get(ycol)), None


def apply_dblclick_highlight(fig, highlight: dict | None, df, spec, is_3d: bool):
    """Draw the double-click highlight marker + annotation on ANY plot (pure).

    The highlight (``{track_id, timepoint}`` from ``dv-dblclick-highlight``) is cast
    to every plot: :func:`resolve_highlight_xy` finds the point in THIS plot's own
    ``df``/axes, so the same selected cell is marked across the main chart and every
    panel (compare against the napari window). A diamond marker (drawn on top) + a
    pinned ``T<id> · t<tp>`` annotation persist until the next double-click. Only
    point/line/scatter(3d)/trellis charts are highlightable (aggregate types have no
    single point); a missing point or unsupported chart type is a no-op. Mutates and
    returns ``fig``.
    """
    if not highlight or spec.chart_type not in _HIGHLIGHTABLE_CHART_TYPES:
        return fig
    tid = highlight.get("track_id")
    tp = highlight.get("timepoint")
    coords = resolve_highlight_xy(df, spec, tid, tp, is_3d)
    if coords is None:
        return fig
    x, y, z = coords
    if x is None or y is None:
        return fig
    import plotly.graph_objects as go

    label = f"T{tid}" if tid is not None else "selected"
    if tp is not None:
        label += f" · t{tp}"
    if is_3d:
        if z is None:
            return fig
        fig.add_trace(
            go.Scatter3d(
                x=[x],
                y=[y],
                z=[z],
                mode="markers+text",
                marker={"size": 9, "color": "#FFD400", "symbol": "diamond", "line": {"color": "#222", "width": 2}},
                text=[label],
                textposition="top center",
                customdata=None,
                hoverinfo="skip",
                showlegend=False,
                name="dblclick-highlight",
            )
        )
        return fig
    fig.add_trace(
        go.Scatter(
            x=[x],
            y=[y],
            mode="markers",
            marker={
                "size": 16,
                "color": "rgba(0,0,0,0)",
                "symbol": "diamond-open",
                "line": {"color": "#FFD400", "width": 3},
            },
            customdata=None,
            hoverinfo="skip",
            showlegend=False,
            name="dblclick-highlight",
        )
    )
    fig.add_annotation(
        x=x,
        y=y,
        text=label,
        showarrow=True,
        arrowhead=2,
        arrowcolor="#FFD400",
        ax=0,
        ay=-28,
        bgcolor="rgba(255,212,0,0.85)",
        bordercolor="#222",
        font={"color": "#222", "size": 11},
    )
    return fig
