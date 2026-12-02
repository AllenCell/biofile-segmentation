"""The main chart (``dv-chart``): its figure callback, the 3D timepoint playback, and
the view-mode chart-type menu and axis resolver."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from bfs2.analytics.fast_traces import promote_overlays_to_webgl
from bfs2.analytics.track_plots import (
    CHART_TYPES,
    DOSE_RESPONSE_CHART,
    POPULATION_CHART_TYPE,
    build_figure,
    build_population_timecourse,
    drop_shown_tracks,
    short_axis_label,
)
from bfs2.analytics.viewer_kpis import population_timecourse
from bfs2.ui.dashboard.chart_spec import (
    DEFAULT_MAX_OBJECTS,
    DEFAULT_MAX_TRACKS,
    apply_dblclick_highlight,
    build_chart_spec,
    chart_figure,
    chart_interval_min,
    dual_axis_for_y,
    x_units_to_chart,
)
from bfs2.ui.dashboard.context import (
    NONE_OPTION,
    PRIMARY_CHART_PANEL_ID,
    ViewerContext,
    _normalize_dropdown,
    dv_verbose,
    make_color_map,
    make_track_color_map,
)
from bfs2.ui.dashboard.fit_panel import _overlay_fits, fit_context, fit_filter_key
from bfs2.ui.dashboard.kpi_row import object_count_text, plotted_track_count, track_count_text
from bfs2.ui.dashboard.mode_state import mode_axis_context, mode_from_store
from bfs2.ui.dashboard.modes import MODE_SPECS, AxisContext, allowed_chart_types, resolve_axes
from bfs2.ui.dashboard.panel_render import add_dropped_notice, drop_missing_columns
from bfs2.ui.dashboard.panels import panel_config_map, panel_is_maximized, resolve_panel_color_by

__all__ = [
    "MAIN_CHART_TYPES",
    "POPULATION_MAX_GROUPS",
    "advance_timepoint",
    "dose_response_view",
    "population_badge_text",
    "population_figure",
    "rail_axes_update",
    "register",
    "resolve_3d_centroid_mode",
]

# The population line draws at most this many Color-by groups (the largest ones).
POPULATION_MAX_GROUPS = 12

# The types the main chart draws: every frame chart type plus the main-chart-only
# views that are not CHART_TYPES (no extra-panel body can draw them).
MAIN_CHART_TYPES = (*CHART_TYPES, POPULATION_CHART_TYPE, DOSE_RESPONSE_CHART)


def population_badge_text(frame) -> str:
    """The chart badge of the population line: objects and frames it summarizes (pure)."""
    if frame is None or len(frame) == 0:
        return "No objects in the filtered timepoints"
    n_frames = int(frame["timepoint"].nunique())
    return f"Population over {n_frames:,} frames · {int(frame['n'].sum()):,} objects"


def population_figure(store, spec, filter_spec, color_col: str | None):
    """The untracked population time course for the main chart: ``(figure, badge)``.

    Objects per frame and the median / IQR of the chart's first Y per frame
    (:func:`~bfs2.analytics.viewer_kpis.population_timecourse` over every object the
    filters keep, never capped), one line per Color-by group. A track-id colour is
    ignored (one line per track is the tracking chart's job), and only the
    :data:`POPULATION_MAX_GROUPS` largest groups are drawn, with a note naming how
    many were left out.
    """
    group = None if color_col in (None, "track_id") else color_col
    frame = population_timecourse(
        store.run_filtered(filter_spec), spec.y or None, group, max_groups=POPULATION_MAX_GROUPS
    )
    dropped = int(frame.attrs.get("dropped") or 0)
    note = (
        f"Showing the {POPULATION_MAX_GROUPS} largest of {frame.attrs.get('n_groups')} '{group}' groups "
        f"({dropped} left out)."
        if dropped
        else None
    )
    fig = build_population_timecourse(frame, spec, y=spec.y or None, note=note)
    return fig, population_badge_text(frame)


def dose_response_view(store, spec, y, color_by: str | None, project_root: str | None = None) -> tuple[Any, str, dict]:
    """The ``dose_response`` chart: its figure, badge text and dose context.

    Per-well medians of the first Y against dose over the whole plate
    (:func:`bfs2.analytics.dose_response.dose_chart_data`: the FilterSpec applies
    except its scene selectors), on a log dose axis with the vehicle at the left
    margin (:func:`bfs2.analytics.track_plots.build_dose_response`). One curve per
    value of the Color-by when it is a ``Metadata_*`` column, else per compound. The
    dose context (dose and group columns, unit, readout, feature, whether points
    are wells or scenes) is what a fit of this chart needs; it is empty when there
    is nothing to plot, and the figure then says what to change.
    """
    from bfs2.analytics.dose_response import VIEW_READOUT, dose_chart_data
    from bfs2.analytics.feature_semantics import classify_column
    from bfs2.analytics.track_plots import _empty_figure, build_dose_response

    feature = (y[0] if y else None) if isinstance(y, (list, tuple)) else y
    try:
        data = dose_chart_data(
            store, spec, feature, color_by=_normalize_dropdown(color_by), output_dir=project_root or "."
        )
    except ValueError as exc:
        return _empty_figure(str(exc)), "Dose-response: nothing to plot", {}
    unit = "well" if data.by_well else "scene"
    group = data.group_column
    label = classify_column(data.feature).short_label or short_axis_label(data.feature)
    fig = build_dose_response(
        data.wells,
        data.axis,
        group=group,
        color_map=make_color_map(store.category_values(group)) if group else {},
        y_title=f"Median {label} per {unit}",
    )
    roles = data.wells["role"]
    n_points = int(roles.isin(("treated", "vehicle", "poscon")).sum())
    badge = (
        f"{n_points:,} wells · all scenes" if data.by_well else f"{n_points:,} scenes (no well metadata) · all scenes"
    )
    n_undosed = int((roles == "undosed").sum())
    if n_undosed:
        badge += f" · {n_undosed:,} without a dose"
    context = {
        "dose_column": data.dose_column,
        "group_column": group,
        "unit": data.unit,
        "readout": VIEW_READOUT,
        "feature": data.feature,
        "aggregation_level": "well" if data.by_well else "site",
    }
    return fig, badge, context


def rail_axes_update(
    chart_type: str | None,
    x: str | None,
    color_by: str | None,
    facet_by: str | None,
    actx: AxisContext,
) -> dict[str, Any]:
    """The rail controls a chart-type change must rewrite, keyed by field (pure).

    Applies :func:`~bfs2.ui.dashboard.modes.resolve_axes`: only fields that are
    invalid for ``chart_type`` in this mode come back (``x``, ``color_by``,
    ``facet_by``, with ``(none)`` for "no column"), plus ``memory`` when the
    numeric X to restore on a later switch back to a scatter changed. An empty dict
    means the rail already suits the type.
    """
    axes = resolve_axes(str(chart_type or ""), x, color_by, facet_by, actx)
    out: dict[str, Any] = {}
    if "x" in axes.changed:
        out["x"] = axes.x
    for field in ("color_by", "facet_by"):
        if field in axes.changed:
            out[field] = getattr(axes, field) or NONE_OPTION
    if axes.last_numeric_x != actx.last_numeric_x:
        out["memory"] = axes.last_numeric_x
    return out


log = logging.getLogger(__name__)


def resolve_3d_centroid_mode(mode: str | None, anim_timepoint: int | None) -> tuple[bool, int | None]:
    """Resolve the scatter3d view mode into ``get_track_centroids_3d`` kwargs (pure, F26/F17).

    Maps the ``dv-3d-mode`` SegmentedControl value to the row granularity the 3D
    scatter fetch needs, returning ``(trajectory, at_timepoint)``:

    - ``"trajectory"`` (the DEFAULT 3D view, F26) → ``(True, None)``: fetch one row
      per ``(track, timepoint)`` WITH a timepoint column so
      :func:`bfs2.analytics.track_plots.build_scatter3d` connects each track's
      centroids into a continuous path.
    - ``"time"`` (F17 playback) → ``(False, anim_timepoint)``: fetch one row per
      track at the single playback ``anim_timepoint`` (markers only). A missing
      ``anim_timepoint`` yields ``(False, None)`` so it degrades to the mean view
      rather than an empty single frame.
    - ``"mean"`` (and any unrecognized value) → ``(False, None)``: the per-track
      mean centroid (one markers-only point per track).

    The returned ``at_timepoint`` is ALSO what the caller assigns to
    :attr:`ChartSpec.anim_timepoint` (only set in Time mode), keeping the fetch
    granularity and the figure builder's mode in lockstep.
    """
    if str(mode) == "trajectory":
        return True, None
    if str(mode) == "time" and anim_timepoint is not None:
        return False, int(anim_timepoint)
    return False, None


def advance_timepoint(current: int | None, lo: int, hi: int) -> int:
    """Step the 3D-playback timepoint one frame forward, wrapping at the end (pure, F17).

    The Play toggle drives a ``dcc.Interval`` that calls this on each tick to step
    the timepoint slider through ``[lo, hi]`` (inclusive). Past ``hi`` (or from a
    missing/None current) it wraps back to ``lo`` so playback loops. ``lo``/``hi``
    are coerced to ints and an inverted range collapses to ``lo``.
    """
    lo = int(lo)
    hi = int(hi)
    if hi < lo:
        hi = lo
    if current is None:
        return lo
    nxt = int(current) + 1
    if nxt > hi or nxt < lo:
        return lo
    return nxt


def register(app, vctx: ViewerContext) -> None:
    """Register the main chart figure callback, the 3D playback, and the mode chart-type menu / axis resolver."""
    from dash import Input, Output, State, callback, ctx, no_update

    store = vctx.store
    tp_min = vctx.tp_min
    tp_max = vctx.tp_max
    launch_mode = vctx.view_mode.mode

    def _mode_axes(mode_data, y=None, last_numeric_x=None) -> AxisContext:
        mode = mode_from_store(mode_data, launch_mode)
        # The store's traits NOW: a classifier rebuild swaps the store and can add
        # or drop class columns, which the launch-time vctx.traits never sees.
        return mode_axis_context(
            mode, store.dataset_traits(), vctx.numeric_cols, vctx.categorical_cols, y=y, last_numeric_x=last_numeric_x
        )

    # The chart types the view mode offers (initial call included, so the menu
    # matches the launch mode on first paint): types outside the mode are left
    # out, and ones the data cannot feed are disabled with the reason. A store rebuild
    # re-reads the traits: a saved plate map with concentrations enables dose_response.
    @callback(Output("dv-chart-type", "data"), Input("dv-mode-resolved", "data"), Input("dv-store-rev", "data"))
    def _chart_type_menu(mode_data, _store_rev):
        return allowed_chart_types(MODE_SPECS[mode_from_store(mode_data, launch_mode)], store.dataset_traits())

    # When the rail chart type changes, rewrite only the rail X / Color / Facet that
    # do not suit it in this mode (a plate bar groups by its best group column, a
    # line runs over time, a stacked area stacks a class column), and remember the
    # last numeric X so going back to a scatter restores it. A preset that sets the
    # type and a valid X together keeps its X.
    @callback(
        Output("dv-x", "value", allow_duplicate=True),
        Output("dv-color", "value", allow_duplicate=True),
        Output("dv-facet", "value", allow_duplicate=True),
        Output("dv-x-scatter-memory", "data"),
        Input("dv-chart-type", "value"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        State("dv-facet", "value"),
        State("dv-x-scatter-memory", "data"),
        State("dv-mode-resolved", "data"),
        prevent_initial_call=True,
    )
    def _resolve_rail_axes(chart_type, x, y, color_by, facet_by, remembered, mode_data):
        update = rail_axes_update(chart_type, x, color_by, facet_by, _mode_axes(mode_data, y, remembered))
        return tuple(update.get(k, no_update) for k in ("x", "color_by", "facet_by", "memory"))

    @callback(
        Output("dv-chart", "figure"),
        Output("dv-track-count", "children"),
        Output("dv-chart-context", "data"),
        # P1-05: the rail's filters (scene, track selection, class, timepoint,
        # numeric, confidence, category and QC) as ONE store, collected once.
        Input("dv-filter-state", "data"),
        Input("dv-chart-type", "value"),
        Input("dv-x", "value"),
        Input("dv-y", "value"),
        Input("dv-color", "value"),
        Input("dv-facet", "value"),
        Input("dv-max-tracks", "value"),
        Input("dv-marker-size", "value"),
        Input("dv-trellis-cols", "value"),
        Input("dv-fit-store", "data"),
        Input("dv-3d-timepoint", "value"),
        Input("dv-3d-mode", "value"),
        Input("dv-3d-show-unselected", "checked"),
        Input("dv-3d-unselected-opacity", "value"),
        Input("dv-x-units", "value"),
        Input("dv-interval-min", "value"),
        # F65/F67/F68/F40: the primary chart's OWN panel-model entry (right-click
        # menu overrides and its "Color by classifier" choice, which
        # panels._sync_panel_classifiers folds into the model). Only that entry, so
        # adding/removing/editing an extra panel does not redraw the main chart. Not
        # the classifier widget itself: it lives in the grid, and Dash re-fires an
        # Input inside dv-grid.items on every grid patch (each panel add). A full grid
        # rebuild still re-seeds dv-chart, because Dash re-runs every callback whose
        # output it newly mounts.
        Input("dv-primary-panels", "data"),
        # F39/F40: re-fire after a classifier rebuild swaps the store (new columns).
        Input("dv-store-rev", "data"),
        # F60: re-fire when a panel is maximized so a maximized trellis fills the
        # full-view window (fill_height) instead of its fixed small height.
        Input("dv-maximized", "data"),
        # Re-fire when a double-click persists a new highlighted point so the
        # distinct marker + pinned annotation are (re)drawn on the chart.
        Input("dv-dblclick-highlight", "data"),
        State("dv-classifier", "value"),
        # The view mode whose axis rules make the X / Color / Facet valid at render.
        # Keep it LAST: _update_chart takes it as the trailing mode_data argument.
        State("dv-mode-resolved", "data"),
    )
    def _update_chart(
        filter_data,
        chart_type,
        x,
        y,
        color_by,
        facet_by,
        max_tracks,
        marker_size,
        trellis_cols,
        fits,
        anim_tp,
        three_d_mode,
        show_unselected,
        unselected_opacity,
        x_units,
        interval_min,
        panels,
        _store_rev,
        maximized,
        dblclick_highlight,
        primary_classifier,
        mode_data=None,
    ):
        state = vctx.filter_state(filter_data)
        if state is None:  # the filter collector has not run yet
            return no_update, no_update, no_update
        scene = state.scene
        # Coalesce an empty/None "Max tracks to plot" to DEFAULT_MAX_TRACKS BEFORE
        # use so the SAME cap drives both the line slice (query_for_spec) AND the
        # trellis facets (build_chart_spec). Previously a None fell back to 50 for
        # the line but to the ChartSpec default (20) for facets — they diverged.
        cap = int(max_tracks) if max_tracks and max_tracks > 0 else DEFAULT_MAX_TRACKS
        # F65/F67/F68: the primary chart is ALSO a panel in dv-panels. The rail
        # X/Y/Color/type controls are its DEFAULT editor, but the right-click config
        # menu writes per-panel overrides into its model entry. Resolve each axis
        # field from the panel's config when set (menu override), else the rail
        # control; binning has NO rail control, so it comes only from the panel.
        primary_cfg = panel_config_map(panels).get(PRIMARY_CHART_PANEL_ID, {})
        # The primary's model ``type`` defaults to the reserved "chart" sentinel
        # (not a real chart type) — only honor it as a chart type when the menu set
        # it to an actual CHART_TYPE; otherwise the rail chart-type control drives.
        if primary_cfg.get("type") in CHART_TYPES:
            chart_type = primary_cfg["type"]
        if chart_type not in MAIN_CHART_TYPES:
            # A mode switch swaps the type Select's options, and the Select reports an
            # empty value while its old type is not among them; the mode's default view
            # sets the new type right after. Keep the chart instead of raising (an HTTP
            # 500 "Unknown chart_type 'None'" on some lattice Tracking -> Single switches).
            return no_update, no_update, no_update
        rail_values = {"x": x, "y": y, "color_by": color_by}
        x = primary_cfg.get("x") or x
        # y is None when UNCONFIGURED (normalize default) -> fall back to the rail Y;
        # an explicit menu clear stores [] (falsy but not None) which we honor so the
        # primary can be cleared to the "Select a Y feature" state like extra panels
        # (v7-MED). A real column/list is used directly.
        if primary_cfg.get("y") is not None:
            y = primary_cfg.get("y")
        if primary_cfg.get("color_by") is not None:
            color_by = primary_cfg.get("color_by")
        x_bin = primary_cfg.get("x_bin")
        y_bin = primary_cfg.get("y_bin")
        # F40: a per-panel "Color by classifier" choice OVERRIDES the shared Color-by
        # with that run's class column (predicted_class for the primary, class__<run>
        # for a compared run), so the primary chart can be colored by a specific run.
        color_by = resolve_panel_color_by(
            primary_cfg.get("classifier"), color_by, _normalize_dropdown(primary_classifier)
        )
        # An axis on a column the store no longer has (an override kept through a
        # plate-map save or a dropped compared run) falls back to the rail's, with a
        # note in the figure, instead of failing every redraw.
        checked, dropped_columns = drop_missing_columns(
            {"x": x, "y": y, "color_by": color_by, "facet_by": facet_by}, store.all_columns(), rail_values
        )
        x, y, color_by, facet_by = checked["x"], checked["y"], checked["color_by"], checked["facet_by"]
        # Render only axes that suit the chart type in this view mode, whatever the
        # rail, a right-click override or a loaded preset left: a plate bar never
        # draws hair-thin bars on a continuous X, a line always runs over time.
        axes = resolve_axes(chart_type, x, color_by, facet_by, _mode_axes(mode_data, y))
        x, color_by, facet_by = axes.x, axes.color_by, axes.facet_by
        # Rebuild the color map for the CURRENTLY selected color column. The
        # module-level color_map only covers predicted_class; using it for any
        # other "Color by" categorical leaves every value unmapped (crashed the
        # chart before _marker_colors gained its unmapped fallback, and still
        # mislabels the legend). category_values() is a cheap DISTINCT query.
        norm_color = _normalize_dropdown(color_by)
        # track_id is numeric (not a stored category) and can have thousands of
        # values — build its per-track color map AFTER the df is fetched (from the
        # bounded set actually plotted), not from a giant category_values() query.
        if norm_color == "track_id":
            cmap = {}
        elif norm_color:
            cmap = make_color_map(store.category_values(norm_color))
        else:
            cmap = {}
        # F32/F49: scale the timepoint X axis to minutes/hours when the X-units
        # toggle is set (the interval is the same magnitude; the unit picks the
        # min-vs-hour scale + axis label, and the trellis path honors it too — F53).
        x_interval = chart_interval_min(x_units, interval_min)
        x_time_unit, _ = x_units_to_chart(x_units)
        spec = build_chart_spec(
            chart_type,
            x,
            y,
            color_by,
            facet_by,
            cmap,
            # F42: exactly two selected Y features auto-enable the dual Y axis.
            dual_axis=dual_axis_for_y(y),
            max_facets=cap,
            marker_size=int(marker_size) if marker_size else 6,
            trellis_cols=int(trellis_cols) if trellis_cols else None,
            x_time_interval_min=x_interval,
            x_time_unit=x_time_unit,
            # F68: the primary chart's per-axis binning (from the right-click menu).
            x_bin=x_bin,
            y_bin=y_bin,
        )
        # F60: when the primary chart panel is MAXIMIZED, let a trellis fill the
        # full-view window (drop the fixed rows*panel_height pixel height).
        if panel_is_maximized(maximized, PRIMARY_CHART_PANEL_ID):
            spec.fill_height = True
        track_ids = state.track_ids
        if dv_verbose():
            try:
                _trig = ctx.triggered_id
            except Exception:  # noqa: BLE001 - diagnostics must never crash the callback
                _trig = None
            log.debug(
                "[DV chart] trigger=%s type=%s x=%s y=%s color=%s n_selected=%d classes=%s "
                "tp=%s numeric=%s show_unselected=%s opacity=%s mode=%s",
                _trig,
                chart_type,
                x,
                y,
                color_by,
                len(track_ids),
                state.classes,
                state.tp_range,
                state.numeric,
                show_unselected,
                unselected_opacity,
                three_d_mode,
            )
        fspec = vctx.filter_spec(state)
        if chart_type == DOSE_RESPONSE_CHART:
            # The whole plate whatever the scene picker shows, so a scene change keeps the fits.
            plate_spec = replace(fspec, scene=None, scenes=())
            fig, badge, dose = dose_response_view(store, plate_spec, y, color_by, vctx.cfg.project_root)
            chart_context = fit_context(
                None,
                chart_type,
                dose.get("dose_column"),
                y,
                fit_filter_key(plate_spec),
                _store_rev,
                color_by=dose.get("group_column"),
            )
            chart_context["dose"] = dose
            _overlay_fits(fig, fits, chart_context)
            fig.update_layout(uirevision="dv-chart-selection")
            return add_dropped_notice(fig, dropped_columns), badge, chart_context
        # The badge counts tracks the same way the chart picks them: ``matching``
        # tracks pass the filters (the explicit track selection aside), and the
        # "Max tracks" cap takes the first of those (query_for_spec), so neither
        # number counts tracks the filters removed. On All scenes a track is its id
        # in its own scene (track ids repeat per scene), as the plotted count is.
        total = store.track_count(scene)
        matching = store.track_count(scene, spec=replace(fspec, track_ids=())) if total else 0
        chart_context = fit_context(scene, chart_type, x, y, fit_filter_key(fspec), _store_rev, color_by=norm_color)
        # F6: the scatter3d type plots per-track centroids (one point per track),
        # not the timeseries — pull centroids and let build_scatter3d resolve the
        # x/y/z axes. The same FilterSpec narrows it so it cross-filters with the
        # other plots; an explicit track selection isolates those tracks' centroids.
        # F17: when a 3D timepoint is set, pull per-OBJECT centroids at that
        # timepoint (anim_timepoint) so playback steps positions over time.
        if chart_type == "scatter3d":
            # F26/F17: resolve the 3D mode into the fetch granularity. "Trajectory"
            # (default) pulls per-(track, timepoint) rows WITH a timepoint column so
            # build_scatter3d connects each track's centroids into a path; "Time"
            # pulls the single playback frame; "Mean" the per-track mean centroid.
            trajectory, at_tp = resolve_3d_centroid_mode(three_d_mode, anim_tp)
            spec.anim_timepoint = at_tp
            if not total:
                # No tracking results (a plate, a fixed sample): one marker per object
                # in every 3D mode, since a per-track mean has no tracks to average.
                df = store.get_object_centroids_3d(spec=fspec, at_timepoint=at_tp, limit=DEFAULT_MAX_OBJECTS)
                fig = build_figure(df, spec)
                apply_dblclick_highlight(fig, dblclick_highlight, df, spec, is_3d=True)
                return add_dropped_notice(fig, dropped_columns), object_count_text(len(df)), chart_context
            df = store.get_track_centroids_3d(scene=scene, spec=fspec, at_timepoint=at_tp, trajectory=trajectory)
            # Color by track_id: build the per-track palette from the bounded set
            # actually plotted (the deferred cmap above left it empty).
            if norm_color == "track_id" and spec.track_col in getattr(df, "columns", []):
                spec.color_map = make_track_color_map(df[spec.track_col].tolist())
            # Grey context overlay: the centroids of the tracks NOT in the current
            # selection, drawn behind the colored selection at the slider opacity.
            # Fire whenever the toggle is on (not only when an explicit dv-tracks
            # isolation exists): track_ids == [] means "exclude nothing", and
            # get_unselected_centroids_3d returns the full filtered complement —
            # i.e. the whole field behind the colored selection, the expected UX
            # for a "show context dots" toggle. The earlier `and track_ids` gate
            # made the checkbox a no-op in the common (filter-but-don't-isolate)
            # workflow.
            if show_unselected:
                # Grey context = the WHOLE scene's OTHER tracks (the field behind the
                # colored selection), NOT the same-filtered complement. Exclude the
                # ids actually COLORED in df (not just an explicit dv-tracks isolation)
                # and drop the selection filters (spec=None -> scene-only) so grey is
                # "everything not currently shown". The old (spec=fspec, exclude=
                # track_ids) made grey == colored == invisible whenever no track was
                # isolated (the user-reported "checkbox does nothing").
                # Grey context = the WHOLE scene's OTHER tracks as connecting LINES
                # (trajectory rows; build_scatter3d draws ONE NaN-separated line trace
                # capped to ~4000 points so zoom stays fast). spec=None drops the
                # selection filters; dropping the colored tracks makes grey "everything
                # not currently shown". Over several scenes a colored track is its id in
                # its own scene, so another scene's track with that id stays grey.
                spec.unselected_df = drop_shown_tracks(
                    store.get_unselected_centroids_3d([], scene=scene, spec=None, trajectory=True), df, spec.track_col
                )
                spec.unselected_opacity = float(unselected_opacity) if unselected_opacity else 0.3
                if dv_verbose():
                    _udf = spec.unselected_df
                    log.debug(
                        "[DV grey] chart=scatter3d n_colored=%d df_rows=%d grey_rows=%s opacity=%s",
                        plotted_track_count(df, fallback=0),
                        len(getattr(df, "index", [])),
                        (len(getattr(_udf, "index", [])) if _udf is not None else None),
                        spec.unselected_opacity,
                    )
            shown = plotted_track_count(df, fallback=len(track_ids) or min(cap, matching))
            fig = build_figure(df, spec, fast=True)
            # Persisted double-click highlight: distinct marker + pinned annotation
            # on the spatial scatter (uses the point's stored x/y/z).
            apply_dblclick_highlight(fig, dblclick_highlight, df, spec, is_3d=True)
            badge = track_count_text(shown, matching, explicit_selection=bool(track_ids), scene_total=total)
            return add_dropped_notice(fig, dropped_columns), badge, chart_context
        if chart_type == POPULATION_CHART_TYPE:
            # P1-14: objects / median Y per frame over every filtered object, per group.
            fig, badge = population_figure(store, spec, fspec, norm_color)
            _overlay_fits(fig, fits, chart_context)
            fig.update_layout(uirevision="dv-chart-selection")
            return add_dropped_notice(fig, dropped_columns), badge, chart_context
        # A histogram/box/violin is summarized in DuckDB (agg, no frame); every other
        # chart pulls its rows and draws them with the fast per-track builders.
        fig, df, agg = chart_figure(store, spec, scene, track_ids or None, filter_spec=fspec, max_tracks=cap)
        if total:
            shown = (
                agg.n_tracks
                if agg is not None
                else plotted_track_count(df, fallback=len(track_ids) or min(cap, matching))
            )
            badge = track_count_text(shown, matching, explicit_selection=bool(track_ids), scene_total=total)
        else:
            # Only per-object frames (scatter/line fallback) have one row per object;
            # distribution/stacked-area frames are aggregated or feature-only.
            per_object = "object_id" in getattr(df, "columns", [])
            badge = object_count_text(len(df) if per_object else None)
        # Overlay the stored curve fits made on this view (fit_panel). F33: keep the
        # user's lasso selection visible across fits by pinning uirevision so the
        # figure re-render doesn't clear selectedData / the selection box.
        _overlay_fits(fig, fits, chart_context)
        fig.update_layout(uirevision="dv-chart-selection")
        # Persisted double-click highlight: distinct marker + pinned annotation on
        # the just-double-clicked point so it stays visible to compare with napari.
        apply_dblclick_highlight(fig, dblclick_highlight, df, spec, is_3d=False)
        # Plotly draws WebGL data above SVG traces: lift the fit lines and the
        # highlight onto the WebGL layer when the fast builders went WebGL.
        promote_overlays_to_webgl(fig)
        return add_dropped_notice(fig, dropped_columns), badge, chart_context

    # F17: the Play toggle enables/disables the playback Interval; each enabled tick
    # advances the 3D timepoint slider one frame (wrapping at the end). Pausing stops
    # the interval so the slider stays put at the current frame.
    @callback(
        Output("dv-3d-interval", "disabled"),
        Output("dv-3d-mode", "value", allow_duplicate=True),
        Input("dv-3d-play", "checked"),
        State("dv-3d-mode", "value"),
        prevent_initial_call=True,
    )
    def _toggle_3d_play(checked, mode):
        # Playing implies Time mode (else animating the slider has no visible
        # effect); pausing leaves the mode as-is.
        return (not bool(checked)), ("time" if checked else (mode or "mean"))

    @callback(
        Output("dv-3d-timepoint", "value"),
        Input("dv-3d-interval", "n_intervals"),
        State("dv-3d-timepoint", "value"),
        prevent_initial_call=True,
    )
    def _advance_3d_timepoint(_n, current):
        return advance_timepoint(current, tp_min, tp_max)
