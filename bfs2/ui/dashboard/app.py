"""
Plotly Dash layout + callbacks for the interactive Data Viewer.

Runs inside the Data Viewer subprocess (see ``launch.py``). The UI is a polished,
dark-themed Dash Mantine Components ``AppShell``: a header with a theme toggle, a
collapsible control rail (Data / Chart / Filters / Actions), and a main area with
KPI cards, the interactive chart, and a paginated data table. Pick a chart type,
X / multi-Y / color / facet columns and a scene, compose filters (class,
timepoint, per-feature numeric ranges, confidence), and everything — chart, KPIs
and table — updates together. Selecting points (click/box/lasso) writes a
``filter_tracks`` IPC command so the paired napari window highlights those tracks.

The data/spec logic lives in pure helpers (:func:`build_filter_spec`,
:func:`build_chart_spec`, :func:`query_for_spec`, :func:`make_color_map`,
:func:`kpi_cards_data`, :func:`table_column_defs`, :func:`slider_bounds`) so it
unit-tests without a running server. ALL heavy imports (``dash``,
``dash_mantine_components``, ``dash_iconify``, ``dash_ag_grid``, ``plotly``) live
inside :func:`build_dash_app` / the callbacks; the module top level imports only
from :mod:`bfs2.analytics`, so the helpers (and CI, which lacks those deps)
import cleanly.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bfs2.analytics.figure_export import default_export_dir, export_figure_html, export_figure_image
from bfs2.analytics.lineage import (
    lineage_ancestors,
    lineage_subgraph,
    lineage_tree_group,
    subtree_for_tracks,
)
from bfs2.analytics.presets import (
    delete_preset,
    export_preset,
    exports_dir,
    import_preset,
    load_presets,
    presets_store_path,
    save_preset,
)
from bfs2.analytics.regression import fit_exponential, fit_linear
from bfs2.analytics.track_data import (
    PER_RUN_CLASS_PREFIX,
    VOLUME_SENTINEL,
    FilterSpec,
    list_prediction_sources,
    sanitize_run_suffix,
)
from bfs2.analytics.track_plots import (
    CHART_TYPES,
    ChartSpec,
    build_figure,
    pick_default_y,
    selection_to_track_ids,
)

__all__ = [
    "DashboardConfig",
    "active_classifier_text",
    "add_panel",
    "advance_timepoint",
    "apply_incoming_selection",
    "assemble_zone_bounds",
    "build_chart_spec",
    "build_dash_app",
    "build_filter_spec",
    "builtin_default_view_config",
    "chart_interval_min",
    "clamp_navbar_width",
    "classifier_color_column",
    "classifier_options",
    "click_to_track_and_timepoint",
    "click_point_xy",
    "resolve_highlight_xy",
    "build_dblclick_highlight",
    "apply_dblclick_highlight",
    "debug_env_enabled",
    "dv_verbose",
    "set_dv_verbose",
    "default_chart_controls",
    "default_unified_layout",
    "default_unified_panels",
    "dual_axis_for_y",
    "even_tile_layout",
    "extra_panels_from_view_config",
    "filters_from_view_config",
    "fit_result_text",
    "global_panel_defaults",
    "grid_items_match_panels",
    "kpi_cards_data",
    "layout_from_view_config",
    "lineage_click_to_group",
    "lineage_focus_tracks",
    "lineage_path_tracks",
    "lineage_render_graph",
    "lineage_reselect",
    "lineage_selection_to_group",
    "lineage_should_fit",
    "lineage_view_group",
    "make_color_map",
    "make_panel_id",
    "maximize_item_layout",
    "merge_panels_with_primaries",
    "merge_panel_classifiers",
    "merge_panel_config",
    "merge_track_selection",
    "metadata_pairs",
    "next_panel_origin",
    "normalize_panel",
    "normalize_panels",
    "numeric_filters_from_preset",
    "numeric_filters_from_view_config",
    "numeric_filters_to_preset",
    "object_count_text",
    "outlier_export_filenames",
    "parse_mp4_fps",
    "panel_classifier_options",
    "panel_classifiers_from_config",
    "panel_config_map",
    "panel_click_payload",
    "panel_click_to_track_ids",
    "panel_is_maximized",
    "parse_frame_interval_min",
    "parse_table_page_size",
    "read_frame_interval_min",
    "panel_type_map",
    "panels_from_view_config",
    "plotted_track_count",
    "preset_from_controls",
    "preset_to_control_values",
    "qc_mode_to_invert",
    "query_for_spec",
    "remove_panel",
    "resolve_3d_centroid_mode",
    "resolve_panel_color_by",
    "resolve_lineage_selection",
    "run_regression_fit",
    "scatter3d_click_to_track",
    "seed_panel_config",
    "upsert_fit",
    "selection_xy",
    "serialize_view_config",
    "slider_bounds",
    "sync_layout",
    "table_column_defs",
    "table_row_limit",
    "track_movie_filename",
    "x_units_scale",
    "x_units_to_chart",
    "toggle_maximized_panel",
    "track_count_text",
    "y_unit_for_column",
]


def debug_env_enabled(value: str | None) -> bool:
    """Return True when an env-var string means "enabled" (pure, testable).

    Empty/unset and the usual falsey spellings ("0", "false", "no", "off")
    are False; anything else (e.g. "1", "true") is True.
    """
    return (value or "").strip().lower() not in ("", "0", "false", "no", "off")


# Process-global verbose flag. A 1-element list (not a bare bool) so the runtime
# toggle threads in launch.py can flip it IN PLACE without a module reassign, and
# every callback reads the live value via dv_verbose(). Seeded from BFS_DV_DEBUG.
_DV_VERBOSE: list[bool] = [debug_env_enabled(os.environ.get("BFS_DV_DEBUG"))]


def dv_verbose() -> bool:
    """Return the live process-global verbose-logging flag."""
    return _DV_VERBOSE[0]


def set_dv_verbose(on: bool) -> None:
    """Flip the process-global verbose flag AND the root logger level.

    Verbose ON => root logger at DEBUG (so the gated diagnostics below, emitted
    via log.debug, reach the configured JSONL/console handlers); OFF => INFO.
    werkzeug per-request access noise stays suppressed in both modes.
    """
    _DV_VERBOSE[0] = bool(on)
    level = logging.DEBUG if on else logging.INFO
    root = logging.getLogger()
    root.setLevel(level)
    # Also set the HANDLER levels: configure_logging() created the console + JSONL
    # handlers at INFO (the app starts with debug OFF), so a DEBUG record passes the
    # root logger but is dropped AT THE HANDLER unless we lower these too. Without
    # this, toggling verbose ON printed the INFO "verbose ON" line but no DEBUG
    # [DV chart]/[DV grey]/[DV cb] diagnostics (the reported "doesn't work").
    for _h in root.handlers:
        _h.setLevel(level)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    logging.getLogger(__name__).info("[DV] verbose logging %s", "ON" if on else "OFF")


# Module logger for the dashboard. Records flow to the JSONL/console handlers
# configured by launch.main() (see configure_logging). The double-click->napari
# and per-callback diagnostics below emit through this at DEBUG, gated on
# dv_verbose(), so they appear only when --debug / BFS_DV_DEBUG is on.
log = logging.getLogger(__name__)


def _cb_log(name: str) -> None:
    """Verbose per-callback entry log (which callback fired + its trigger).

    Gated by dv_verbose() so it is a no-op unless debug mode is on. Imported
    lazily-safe: ``ctx`` is only available inside a Dash callback context, so
    failures to read it are swallowed.
    """
    if not dv_verbose():
        return
    try:
        from dash import ctx

        trig = ctx.triggered_id
    except Exception:  # noqa: BLE001 - diagnostics must never crash a callback
        trig = None
    log.debug("[DV cb] %s triggered_id=%s", name, trig)


# Default cap on tracks shown when no explicit selection is made.
DEFAULT_MAX_TRACKS = 50

# Cap on objects a chart plots for a scene with no tracking results, where every
# object is its own point (the charts render SVG, so keep this bounded).
DEFAULT_MAX_OBJECTS = 20_000

# Control-rail (AppShell navbar) widths in px, keyed by the Rail width
# SegmentedControl values. "wide" is the default (widened from the old 330 so long
# labels don't truncate); "wider" gives extra room for the longest header names.
NAVBAR_WIDTHS = {"narrow": 330, "wide": 400, "wider": 480}

# F70: the control rail is also drag-resizable via a thin handle on the navbar's
# right edge. The dragged px width is CLAMPED to this range so the rail can't be
# dragged uselessly narrow or so wide it eats the main area. The preset
# SegmentedControl widths above stay as quick options (all within this range).
NAVBAR_MIN_PX = 280
NAVBAR_MAX_PX = 640

# Rows per page in the data grid. Raised from 25 (F29) so the filtered table
# shows more rows by default; the "Rows per page" control adjusts it live.
TABLE_PAGE_SIZE = 100

# F29: the "Rows per page" choices. ``"All"`` maps to a very large page size so
# the whole fetched set is on one page (the fetch is already capped upstream).
TABLE_PAGE_SIZE_OPTIONS = (25, 50, 100, 500)
TABLE_PAGE_SIZE_ALL = 1_000_000

# Row cap for the data table. With NO track filter we cap the fetch so a huge
# project doesn't dump every object into the grid; ag-grid pagination pages through
# the fetched rows. When the selection is narrowed to a few tracks we lift the cap
# (each track is bounded — a few hundred timepoints) so EVERY row of the isolated
# track(s) is shown. Above this many selected tracks we keep the default cap.
TABLE_DEFAULT_LIMIT = 500
TABLE_NARROW_TRACK_THRESHOLD = 5
TABLE_NARROW_LIMIT = 1_000_000

# Sentinel value for "no column selected" in single-Select controls.
NONE_OPTION = "(none)"

# F40: the per-panel "Color by classifier" sentinel meaning "use the panel's own
# Color-by control" (the primary chart's ``predicted_class`` / the chosen color
# column) rather than overriding it with a specific classifier run's class column.
PANEL_CLASSIFIER_DEFAULT = "(default)"

# F68: the per-axis binning modes the right-click config menu offers. ``"none"``
# (default) leaves the axis continuous; ``"percentile"`` cuts it into N
# equal-count quantile bins; ``"absolute"`` cuts it into fixed-width bins. These
# match the ``mode`` values :func:`bfs2.analytics.track_plots.compute_bin_edges`
# accepts. The per-axis bin spec stored in the panel model is
# ``{"mode": <one of these>, "value": <n bins | width>}``.
BIN_MODES = ("none", "percentile", "absolute")

# F68: the default (unbinned) per-axis bin spec a panel opens with.
NO_BIN = {"mode": "none"}

# Export formats offered by the Export controls (F11). HTML is always available;
# PNG/SVG need the optional ``kaleido`` backend and degrade with a message.
EXPORT_FORMATS = ("html", "png", "svg")

# F62: the MP4 export runs in a BACKGROUND daemon thread (so the Dash worker is
# never blocked on full-volume lattice reads) and reports progress by writing this
# JSON status file under <project_root>/visualizations/exports/. A dcc.Interval
# polls it. The session id keeps concurrent sessions from clobbering each other.
MP4_STATUS_DIRNAME = "exports"
MP4_STATUS_FILE_TEMPLATE = ".mp4_status_{session}.json"
# How often (ms) the progress poller reads the status file while a job runs.
MP4_POLL_INTERVAL_MS = 1000

# F72: the MP4 export playback rate (frames/second). The default is intentionally
# SLOW (was ~30) so per-track movies don't race past in presentations; the FPS
# NumberInput next to the Export-MP4 button lets the user pick any rate in
# [MP4_FPS_MIN, MP4_FPS_MAX].
MP4_FPS_DEFAULT = 7
MP4_FPS_MIN = 1
MP4_FPS_MAX = 60

# F18/F19/F46: the panel types the PALETTE offers (each ADDS an extra panel).
# Every entry maps to a chart in :data:`CHART_TYPES` EXCEPT ``"lineage"`` (rendered
# by :mod:`bfs2.analytics.lineage`) and ``"table"`` (F46 — the filtered-objects
# data grid, an addable panel rather than an always-on bottom card). Neither
# ``"lineage"`` nor ``"table"`` is a ChartSpec ``chart_type``. ``"line+markers"``
# is the same chart family as ``line``.
PANEL_TYPES = (*CHART_TYPES, "lineage", "table")

# Lineage panel view modes (``dv-lineage-view``). "Parent → daughters" (the
# default) selects a clicked track with its direct parent and daughters; "Full
# tree" selects the clicked track's whole lineage tree (its root(s) and every
# descendant), e.g. an organoid grown from one founder cell.
LINEAGE_VIEW_PARENT_DAUGHTERS = "parent_daughters"
LINEAGE_VIEW_FULL_TREE = "full_tree"
LINEAGE_VIEW_OPTIONS = (
    {"label": "Parent → daughters", "value": LINEAGE_VIEW_PARENT_DAUGHTERS},
    {"label": "Full tree", "value": LINEAGE_VIEW_FULL_TREE},
)
# Above this many lineage nodes, a full-tree selection lays out ONLY the selected
# tree(s) instead of the whole forest (the same "dense 2000+ track" scale at which
# the unfocused dendrogram already scrolls).
LINEAGE_FULL_TREE_MAX_FOREST = 2000

# The model type of the editable PRIMARY chart panel (the singleton ``dv-chart``
# graph the Chart-section controls + fit/export/click callbacks drive). It is NOT
# a palette option (you can't add a second editable chart), but it is a valid
# panel-model type so a saved view config round-trips the default view.
PRIMARY_CHART_PANEL_TYPE = "chart"

# The DraggableWrapper ids of the two PRIMARY (singleton) panels. F35: every panel
# — primaries INCLUDED — now lives in ONE unified ``dv-grid`` so the lineage (and
# the editable chart) can be dragged/resized ANYWHERE. The primaries keep stable
# ids so their singleton graphs (``dv-chart`` / ``dv-lineage``) survive grid
# rebuilds; the chart/lineage figure callbacks re-fire on the ``dv-panels`` change
# so a panel add/move/remove never blanks them.
PRIMARY_CHART_PANEL_ID = "panel-chart"
PRIMARY_LINEAGE_PANEL_ID = "panel-lineage"
PRIMARY_PANEL_IDS = (PRIMARY_CHART_PANEL_ID, PRIMARY_LINEAGE_PANEL_ID)

# Panel-model types accepted when restoring a view config: the palette types plus
# the primary editable-chart type. A type outside this set is treated as foreign
# and falls back to ``"line"`` (see :func:`panels_from_view_config`).
VALID_PANEL_MODEL_TYPES = (*PANEL_TYPES, PRIMARY_CHART_PANEL_TYPE)

# F18: a freshly-added panel's default grid size (in DashGridLayout grid units —
# 12 columns, ``rowHeight`` px rows). Six columns wide / eight rows tall lets two
# panels sit side by side and a few stack vertically in the view.
PANEL_DEFAULT_W = 6
PANEL_DEFAULT_H = 8
# Number of grid columns the DashGridLayout uses at the large breakpoint.
GRID_COLS = 12

# F38/F74: the row height (in DashGridLayout rows) a MAXIMIZED panel expands to so it
# fills the visible main area. Every layout sums to 12 rows and a clientside callback
# sizes rowHeight so 12 rows span the grid card exactly (F64), so a maximized panel of
# 12 rows fills the card on any viewport. The maximize geometry pins the chosen panel
# to ``(x=0, y=0, w=GRID_COLS, h=MAXIMIZE_FULL_H)`` and parks the rest below.
MAXIMIZE_FULL_H = 12

# F61: the min pixel height a panel ``dcc.Graph`` reserves in the multi-panel grid
# so the X-axis TITLE (kept on-screen by the builder's automargin, F44) has room to
# render even in a small 4-panel layout. At the old 200px the bottom margin + axis
# title were clipped in short grid panels; ~280px leaves a band for the X label.
PANEL_GRAPH_MIN_HEIGHT = 280

# The ordered set of control values a preset captures (F12). Each entry maps a
# stable preset key to the Dash control id whose ``value`` it serializes/restores.
# REVIEW-MED3: a preset must reproduce the FULL filtered view, so beyond the
# chart/scene controls it also captures the generalized category-filter VALUES
# (``cat_filter_vals``) and the whole QC block (outlier rule + direction,
# min-track-length, QC mode). The per-feature numeric range filters are
# pattern-matching components, so they are serialized separately under the
# :data:`NUMERIC_FILTERS_KEY` (see :func:`numeric_filters_to_preset`).
PRESET_CONTROL_KEYS = (
    "scene",
    "chart_type",
    "x",
    "y",
    "color_by",
    "facet_by",
    "marker_size",
    "trellis_cols",
    "max_tracks",
    "tracks",
    "class_filter",
    "tp_filter",
    "conf_filter",
    "cat_filter_col",
    "cat_filter_vals",
    "outlier_factor",
    "outlier_direction",
    "min_track_length",
    "qc_mode",
)

# REVIEW-MED3: preset key holding the per-feature numeric range filters — a
# ``{column: [lo, hi]}`` map — captured/restored separately from the scalar
# control values because they come from pattern-matching ``dv-numfilter`` rows.
NUMERIC_FILTERS_KEY = "numeric_filters"

# F30: the reserved preset name under which "Set as default" stores the current
# view config; auto-loaded on the dashboard's initial render so the user does not
# rebuild the layout each session.
DEFAULT_PRESET_NAME = "__default__"

# Labels for the per-point customdata ROW the figure builder emits, in order:
# [track_id, timepoint, predicted_class, primary_y_value]. The right-click metadata
# menu (and any hover panel) renders the customdata against these labels.
CUSTOMDATA_LABELS = ("Track", "Timepoint", "Class", "Value")

# Plotly's default qualitative palette (Plotly category10-ish), inlined to avoid
# importing plotly.express just for the color list.
_PALETTE = (
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
    "#FFA15A",
    "#19D3F3",
    "#FF6692",
    "#B6E880",
    "#FF97FF",
    "#FECB52",
)

# BFS dark theme passed to MantineProvider (Mantine 7 / DMC 1.x).
BFS_THEME = {
    "primaryColor": "indigo",
    "fontFamily": "Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif",
    "defaultRadius": "md",
}


@dataclass
class DashboardConfig:
    """Runtime context the dashboard needs to talk to napari over IPC."""

    project_root: str = ""
    session_id: str = ""
    source_type: str = "tif"
    image_dirs: list[str] = field(default_factory=list)
    mask_dirs: list[str] = field(default_factory=list)
    # Annotation mode: when on, the launched napari opens the cell-annotation
    # interface + loads the training set (object_id_to_track_id.csv LUT) so a
    # clicked mis-classified cell can be re-labeled. Fixed at napari first launch.
    annotation_mode: bool = False
    annotation_classes: str = ""
    annotation_save_name: str = "annotations"
    annotation_add_timestamp: bool = True
    # The specific annotation file picked in the Visualize tab (loaded verbatim).
    annotation_file: str = ""
    # Guards against spawning a SECOND napari window when clicks land during the
    # multi-second cold start (Dash callbacks run on threads). Not init/compare
    # fields so existing DashboardConfig(...) constructions are unaffected.
    _launch_lock: Any = field(default_factory=threading.Lock, repr=False, compare=False)
    _last_launch_ts: list[float] = field(default_factory=lambda: [0.0], repr=False, compare=False)


# Seconds after a napari launch during which a fresh launch is suppressed (the
# window is still cold-starting; clicks update it via IPC instead of relaunching).
NAPARI_STARTUP_GRACE_S = 20.0


def make_color_map(categories: list[str]) -> dict[str, str]:
    """Return a stable category->color mapping (consistent across reruns)."""
    palette = itertools.cycle(_PALETTE)
    return {cat: next(palette) for cat in categories}


def make_track_color_map(track_ids) -> dict[str, str]:
    """Return a stable per-track color map (str(track_id) -> palette color).

    Used when coloring by ``track_id`` (a numeric column, so it never lands in the
    categorical set fed to :func:`make_color_map`). Built from the DISTINCT track
    ids actually plotted (bounded by the chart's track cap), keyed by ``str`` to
    match :func:`bfs2.analytics.track_plots._marker_colors`, which looks colors up
    by ``str(value)``.
    """
    palette = itertools.cycle(_PALETTE)
    return {str(int(t)): next(palette) for t in dict.fromkeys(track_ids)}


def clamp_navbar_width(px: float | int | None) -> int:
    """Clamp a dragged rail width to ``[NAVBAR_MIN_PX, NAVBAR_MAX_PX]`` (pure, F70).

    The drag handle reports a raw px width; this coerces it to an int clamped to
    the sensible range so the rail can't be dragged uselessly narrow or wide
    enough to eat the main area. A ``None`` / non-numeric width falls back to the
    default ("wide") preset. Mirrors the clamp the clientside drag callback applies
    live, so the server-side reconciliation can't drift out of range.
    """
    if px is None:
        return NAVBAR_WIDTHS["wide"]
    try:
        value = int(round(float(px)))
    except (TypeError, ValueError):
        return NAVBAR_WIDTHS["wide"]
    return max(NAVBAR_MIN_PX, min(NAVBAR_MAX_PX, value))


def _normalize_dropdown(value: str | None) -> str | None:
    return None if value in (None, "", NONE_OPTION) else value


def classifier_options(project_root: str | None) -> list[dict[str, str]]:
    """Build the Classifier Select options from the project's prediction runs (pure, F39).

    Wraps :func:`bfs2.analytics.track_data.list_prediction_sources` (``(name, path)``
    pairs, newest first) into ``[{"label": name, "value": name}]`` for the
    ``dv-classifier`` Select / the ``dv-compare-classifiers`` MultiSelect. Only the
    run NAME is exposed as the value (the path is internal); a missing project root
    or a project with no predictions yields an empty list (the controls are hidden).
    """
    sources = list_prediction_sources(project_root) if project_root else []
    return [{"label": name, "value": name} for name, _path in sources]


def active_classifier_text(primary_name: str | None, extra_names: list[str] | None = None) -> str:
    """Describe the active classifier selection for the status badge (pure, F39/F40).

    ``primary_name`` is the run driving ``predicted_class``/``confidence``;
    ``extra_names`` are the additional runs merged for side-by-side comparison
    (F40). Returns e.g. ``"Classifier: rf_v2"`` or, with comparisons,
    ``"Classifier: rf_v2 (+2 compared)"``. A missing primary yields
    ``"Classifier: none"``.
    """
    if not primary_name:
        return "Classifier: none"
    extras = [n for n in (extra_names or []) if n and n != primary_name]
    if extras:
        return f"Classifier: {primary_name} (+{len(extras)} compared)"
    return f"Classifier: {primary_name}"


def classifier_color_column(run_name: str | None, primary_name: str | None) -> str | None:
    """Resolve a classifier run name to the merged class column it colors by (pure, F40).

    The PRIMARY run's class lives in ``predicted_class``; every additional
    (compared) run exposes ``class__<suffix>`` where ``<suffix>`` is
    :func:`bfs2.analytics.track_data.sanitize_run_suffix` of the run name. So a
    panel "Color by classifier" choice maps to ``predicted_class`` when it names
    the primary run (or no extras exist) and to ``class__<suffix>`` otherwise.
    Returns ``None`` for a missing / sentinel run name (no override).
    """
    name = _normalize_dropdown(run_name)
    if name is None or name == PANEL_CLASSIFIER_DEFAULT:
        return None
    if primary_name is not None and name == primary_name:
        return "predicted_class"
    return f"{PER_RUN_CLASS_PREFIX}{sanitize_run_suffix(name)}"


def panel_classifier_options(
    primary_name: str | None,
    extra_names: list[str] | None,
) -> list[dict[str, str]]:
    """Build a panel's "Color by classifier" Select options (pure, F40).

    The first option is :data:`PANEL_CLASSIFIER_DEFAULT` (use the panel's own
    Color-by). When more than one classifier run is in play (the primary plus at
    least one compared run), each is offered so two panels can be colored by two
    different runs' class columns. With no comparison runs the list is just the
    default sentinel (nothing to compare), so the control degrades to a no-op.
    """
    opts: list[dict[str, str]] = [{"label": "Default (panel color)", "value": PANEL_CLASSIFIER_DEFAULT}]
    extras = [n for n in (extra_names or []) if n and n != primary_name]
    if not extras:
        return opts
    if primary_name:
        opts.append({"label": f"{primary_name} (primary)", "value": primary_name})
    opts.extend({"label": name, "value": name} for name in extras)
    return opts


def resolve_panel_color_by(
    panel_classifier: str | None,
    default_color: str | None,
    primary_name: str | None,
) -> str | None:
    """Resolve a panel's effective color-by column (pure, F40).

    A per-panel "Color by classifier" choice (mapped to its class column via
    :func:`classifier_color_column`) OVERRIDES the panel's shared ``Color by``
    control when set, so two trellis panels can be colored/faceted by two
    different runs' class columns. With no classifier override the panel falls
    back to ``default_color`` (the dashboard-wide Color-by). Returns the column
    name to color by, or ``None`` (no coloring).
    """
    override = classifier_color_column(panel_classifier, primary_name)
    return override if override is not None else default_color


def click_to_track_and_timepoint(click_data: dict | None, x_field: str | None) -> tuple[int | None, int | None]:
    """Extract the clicked track id and timepoint from a Plotly ``clickData`` payload.

    The track id comes from the clicked point's ``customdata`` (via
    :func:`selection_to_track_ids`). The timepoint is read from ``customdata[1]``
    (every builder stamps ``[track_id, timepoint, ...]`` — see CUSTOMDATA_LABELS),
    so it works for EVERY chart including scatter3d (whose X is a spatial axis,
    not the frame). Only when ``customdata[1]`` is absent do we fall back to the
    clicked ``x`` value, and then only when the X axis IS ``"timepoint"``.

    Returns ``(track_id | None, timepoint | None)``. Robust to ``None``/empty
    payloads, points without ``customdata``, and non-integer values.
    """
    track_ids = selection_to_track_ids(click_data)
    track_id = track_ids[0] if track_ids else None
    timepoint: int | None = None
    points = (click_data or {}).get("points") or []
    pt = points[0] if points and isinstance(points[0], dict) else None
    if track_id is not None and pt is not None:
        # Primary: customdata[1] carries the point's timepoint for every chart type.
        cd = pt.get("customdata")
        if isinstance(cd, (list, tuple)) and len(cd) > 1 and cd[1] is not None:
            try:
                timepoint = int(round(float(cd[1])))
            except (TypeError, ValueError):
                timepoint = None
        # Fallback: the X value, but only when the X axis is the timepoint.
        if timepoint is None and x_field == "timepoint":
            try:
                timepoint = int(round(float(pt.get("x"))))
            except (TypeError, ValueError):
                timepoint = None
    return track_id, timepoint


def metadata_pairs(customdata) -> list[tuple[str, str]]:
    """Turn a point's ``customdata`` row into ``(label, value)`` pairs (pure).

    The figure builder emits a per-point row ``[track_id, timepoint,
    predicted_class, primary_y_value]`` (track_id always first). This formats it
    against :data:`CUSTOMDATA_LABELS` for the right-click metadata menu. Robust to:
    a bare scalar (legacy ``customdata=track_id``), a short/long row (extra
    columns beyond the labels are shown as ``Field N``), and ``None``/missing
    values (rendered as an em dash). Used by the contextmenu callback to label a
    point's metadata; unit-tested without any Dash import.
    """
    if customdata is None:
        return []
    row = list(customdata) if isinstance(customdata, (list, tuple)) else [customdata]
    pairs: list[tuple[str, str]] = []
    for i, value in enumerate(row):
        label = CUSTOMDATA_LABELS[i] if i < len(CUSTOMDATA_LABELS) else f"Field {i + 1}"
        text = "—" if value is None else str(value)
        pairs.append((label, text))
    return pairs


def merge_track_selection(current: list | None, additional: list | None) -> list[str]:
    """Union two track-id selections into a sorted, de-duplicated string list (pure, F6).

    Dash ``MultiSelect`` values are strings, so both inputs are coerced to ``int``
    (ignoring blanks / non-numeric tokens), unioned, sorted numerically, and
    returned as the string ids the ``dv-tracks`` control expects. Used to expand a
    click-selected track with its spatial nearest neighbours, and to fold an
    incoming napari selection into the current one.
    """

    def _ints(seq):
        out: set[int] = set()
        for v in seq or []:
            try:
                out.add(int(v))
            except (TypeError, ValueError):
                continue
        return out

    merged = _ints(current) | _ints(additional)
    return [str(t) for t in sorted(merged)]


def apply_incoming_selection(command: dict | None, last_seq: int) -> tuple[list[str] | None, int]:
    """Resolve a napari->dashboard ``selection.json`` command into track ids (pure, F6).

    ``command`` is the parsed payload from :func:`bfs2.visualization.ipc.read_selection`
    (``{"seq", "action": "select_tracks", "track_ids": [...]}``). When its ``seq``
    is newer than ``last_seq`` (a NEW selection napari just made), returns
    ``(track_ids_as_strings, new_seq)`` so the dashboard applies those ids to
    ``dv-tracks`` and cross-filters every plot. When the command is missing, stale
    (already applied), or not a ``select_tracks`` action, returns
    ``(None, last_seq)`` so the caller leaves ``dv-tracks`` untouched.
    """
    if not command:
        return None, last_seq
    seq = int(command.get("seq", 0))
    if seq <= int(last_seq):
        return None, last_seq
    if command.get("action") != "select_tracks":
        # Advance past a non-selection command so it isn't re-evaluated forever.
        return None, seq
    ids: list[str] = []
    for v in command.get("track_ids") or []:
        try:
            ids.append(str(int(v)))
        except (TypeError, ValueError):
            continue
    return ids, seq


def lineage_view_group(mode: str | None, track_ids: list[int] | None, graph: dict[int, list[int]] | None) -> list[int]:
    """The track group a lineage selection of ``track_ids`` stands for in view ``mode`` (pure).

    - ``"full_tree"`` (:data:`LINEAGE_VIEW_FULL_TREE`): the whole lineage tree(s)
      of the tracks — their root(s) and every descendant
      (:func:`bfs2.analytics.lineage.lineage_tree_group`).
    - anything else (the ``"parent_daughters"`` default): each track plus its
      direct parent(s) and daughter(s), unioned
      (:func:`bfs2.analytics.lineage.subtree_for_tracks`) — the original behaviour.

    Returns sorted int ids; an empty list for no tracks or no graph.
    """
    if not track_ids or not graph:
        return []
    if mode == LINEAGE_VIEW_FULL_TREE:
        return lineage_tree_group(graph, track_ids)
    return subtree_for_tracks(graph, track_ids)


def lineage_click_to_group(
    click_data: dict | None,
    graph: dict[int, list[int]] | None,
    mode: str | None = LINEAGE_VIEW_PARENT_DAUGHTERS,
) -> list[str]:
    """Map a lineage-tree node click to its track-id group (pure, F7).

    ``click_data`` is a Plotly ``clickData`` payload whose clicked node carries
    ``customdata[0] = track_id`` (the lineage figure's contract). In the default
    ``"parent_daughters"`` view the clicked track plus its direct parent(s) and
    direct daughter(s) are grouped so the trellis shows the parent and daughter
    tracks together; in the ``"full_tree"`` view the clicked track's whole lineage
    tree is (:func:`lineage_view_group`). Returns the group as sorted string ids
    for ``dv-tracks``; an empty list when no track id is recoverable or no graph is
    available.
    """
    track_ids = selection_to_track_ids(click_data)
    return [str(t) for t in lineage_view_group(mode, track_ids[:1], graph)]


def lineage_selection_to_group(
    selected_data: dict | None,
    graph: dict[int, list[int]] | None,
    mode: str | None = LINEAGE_VIEW_PARENT_DAUGHTERS,
) -> list[str]:
    """Map a lineage box/lasso ``selectedData`` to a track-id group (pure, F20).

    The lasso/box gesture on the lineage dendrogram selects one or more nodes,
    each carrying ``customdata[0] = track_id``. The union of every selected
    track's group in view ``mode`` (:func:`lineage_view_group`: parent/daughters by
    default, whole trees in ``"full_tree"``) is returned as sorted string ids — so
    lassoing a clade pulls in the family of those tracks the same way clicking a
    single node does. Returns an empty list for a missing/empty selection or
    absent graph.
    """
    track_ids = selection_to_track_ids(selected_data)
    return [str(t) for t in lineage_view_group(mode, track_ids, graph)]


def _lineage_click_is_active(last_click: dict | None, tracks: list | None) -> bool:
    """Whether ``dv-tracks`` still holds the selection the last lineage click set."""
    if not last_click or not last_click.get("seeds") or not tracks:
        return False
    return {str(t) for t in last_click.get("tracks") or []} == {str(t) for t in tracks}


def lineage_reselect(
    mode: str | None,
    last_click: dict | None,
    tracks: list | None,
    graph: dict[int, list[int]] | None,
) -> list[int] | None:
    """Re-derive the lineage selection after a view-mode switch (pure).

    ``last_click`` is the ``dv-lineage-clicked`` store: ``{"seeds": [track ids the
    user clicked/lassoed], "tracks": [the dv-tracks selection that produced]}``.
    When ``dv-tracks`` (``tracks``) still holds that selection, the same seeds are
    regrouped under the new ``mode`` (:func:`lineage_view_group`), so switching
    between "Parent → daughters" and "Full tree" keeps the clicked track. Returns
    ``None`` — leave the selection alone — when there is no lineage click, or the
    selection has since been replaced by another panel, a scene change or "Clear".
    """
    if not _lineage_click_is_active(last_click, tracks):
        return None
    return lineage_view_group(mode, [int(t) for t in last_click["seeds"]], graph) or None


def lineage_path_tracks(
    mode: str | None,
    last_click: dict | None,
    tracks: list | None,
    graph: dict[int, list[int]] | None,
) -> list[int] | None:
    """The clicked track(s) plus ancestry to highlight in the full-tree view (pure).

    Only in ``"full_tree"`` mode and only while ``dv-tracks`` still holds the
    selection the last lineage click set (see :func:`lineage_reselect`): returns
    the clicked/lassoed tracks and every ancestor back to the root
    (:func:`bfs2.analytics.lineage.lineage_ancestors`) for the figure's
    ``path_tracks`` overlay. ``None`` otherwise (the parent → daughters view is
    unchanged).
    """
    if mode != LINEAGE_VIEW_FULL_TREE or not graph or not _lineage_click_is_active(last_click, tracks):
        return None
    return lineage_ancestors(graph, [int(t) for t in last_click["seeds"]])


def lineage_render_graph(
    mode: str | None,
    graph: dict[int, list[int]],
    focus_tracks: list[int] | None,
) -> dict[int, list[int]]:
    """The graph the lineage figure lays out (pure).

    Normally the whole forest. In ``"full_tree"`` mode with a selection on a
    forest of more than :data:`LINEAGE_FULL_TREE_MAX_FOREST` nodes, ONLY the
    selected tree(s) (:func:`bfs2.analytics.lineage.lineage_tree_group` of
    ``focus_tracks``) are passed on, so a click on a 100k-node forest lays out one
    family instead of every root.
    """
    if mode != LINEAGE_VIEW_FULL_TREE or not focus_tracks or not graph:
        return graph
    nodes = set(graph).union(*graph.values())
    if len(nodes) <= LINEAGE_FULL_TREE_MAX_FOREST:
        return graph
    return lineage_subgraph(graph, lineage_tree_group(graph, focus_tracks))


def resolve_lineage_selection(group: list[str] | None, valid_track_ids: list[int] | None) -> list[str] | None:
    """Intersect a lineage-derived track group with the tracks that ACTUALLY exist (pure, F21).

    The lineage graph (from ``tracking_data.json``) can name track ids that are
    absent from the current scene's merged table — and a misclick can yield an
    empty group. Setting ``dv-tracks`` to such a set gated EVERY plot to "no data
    for the current selection" with no way back. This helper:

    - keeps only the group ids present in ``valid_track_ids`` (the scene's real
      ``store.track_ids(scene)``), preserving sort order, and
    - returns ``None`` when the resolved intersection is EMPTY, signalling the
      caller to leave ``dv-tracks`` unchanged (``no_update``) rather than blank
      every plot. A non-empty intersection is returned as sorted string ids.

    So lineage only ever drives the other plots with a selection that yields
    rows; it can never blank them.
    """
    valid = {int(t) for t in (valid_track_ids or [])}
    resolved: list[str] = []
    for raw in group or []:
        try:
            tid = int(raw)
        except (TypeError, ValueError):
            continue
        if tid in valid:
            resolved.append(str(tid))
    return resolved or None


def lineage_focus_tracks(highlight: list[int] | None) -> list[int] | None:
    """Pick the lineage figure's ``focus_tracks`` from the current selection (pure, F41).

    The lineage view (:func:`bfs2.analytics.lineage.build_lineage_tree_figure`)
    frames ``focus_tracks`` when non-empty and fits the FULL zoomable tree when it
    is ``None``. So:

    - an EXPLICIT track filter (``highlight`` non-empty) → frame exactly that
      group's parent/daughter subtrees (clicking a node narrows here);
    - NO track filter (``highlight`` empty/``None``) → ``None`` so the full tree is
      fitted and zoomable.

    This fixes the bug where the no-filter case seeded ``focus_tracks`` to the
    capped plotted track set (≈ the whole tree), so the view never opened cleanly
    on the full tree and never tightly framed a clicked subtree.
    """
    return list(highlight) if highlight else None


def scatter3d_click_to_track(click_data: dict | None) -> int | None:
    """Extract the clicked track id from a scatter3d ``clickData`` payload (pure, F28).

    The 3D scatter places ``customdata[0] = track_id`` on every marker (the same
    selection contract as the 2D charts), so the clicked track id is just the
    first id :func:`selection_to_track_ids` recovers from the payload. Returns the
    clicked track id, or ``None`` for a missing/empty payload or a point without a
    recoverable track id. The app stores this in ``dv-lineage-focus`` and threads
    it into :func:`bfs2.analytics.lineage.build_lineage_tree_figure` as
    ``focus_track`` so the lineage view zooms to that track's subtree.
    """
    track_ids = selection_to_track_ids(click_data)
    return track_ids[0] if track_ids else None


def panel_click_payload(
    triggered_panel: str | None,
    graph_ids: list[dict] | None,
    click_values: list | None,
) -> dict | None:
    """Find the clickData payload of the EXTRA panel that fired (pure, F57).

    The ``{"type": "dv-panel-graph", "panel": ALL}`` clickData callback receives a
    parallel ``graph_ids`` list (each ``{"type", "panel"}``) and ``click_values``
    list (each panel's ``clickData``). Given the ``triggered_panel`` id (from
    ``ctx.triggered_id["panel"]``), this returns the matching panel's clickData
    payload — the one the user actually clicked — or ``None`` when the panel can't
    be matched (mismatched lengths, missing id, no trigger). Pure (no Dash) so the
    click→isolate mapping is unit-testable across chart types.
    """
    if not triggered_panel:
        return None
    target = str(triggered_panel)
    for gid, value in zip(graph_ids or [], click_values or [], strict=False):
        if isinstance(gid, dict) and str(gid.get("panel")) == target:
            return value
    return None


def panel_click_to_track_ids(
    triggered_panel: str | None,
    graph_ids: list[dict] | None,
    click_values: list | None,
) -> list[int]:
    """Map an EXTRA panel's click to its clicked track id(s) (pure, F57).

    Resolves the triggered panel's clickData via :func:`panel_click_payload`, then
    reads ``customdata[0] = track_id`` via :func:`selection_to_track_ids`. A single
    point click yields a one-element list; an empty/unmatched click yields ``[]``.
    Used so clicking a point in ANY extra panel (line/scatter/line+markers/trellis/
    scatter3d) isolates that track (sets ``dv-tracks``), not just box/lasso
    selections.
    """
    payload = panel_click_payload(triggered_panel, graph_ids, click_values)
    return selection_to_track_ids(payload)


def lineage_should_fit(triggered_id) -> bool:
    """Decide whether the lineage view should re-fit its focus ranges (pure, F58).

    The lineage figure forces explicit ``xaxis``/``yaxis`` ranges (the fitted focus
    bounds) ONLY on a GENUINE focus change so the user's manual zoom/pan survives
    incidental reruns and they can freely zoom OUT. Returns ``True`` when the
    callback was triggered by a real focus change — a scene change (``dv-scene``),
    a new track selection (``dv-tracks``), a scatter3d focus (``dv-lineage-focus``),
    "Reset zoom" (``dv-lineage-reset``), or a lineage view-mode switch
    (``dv-lineage-view``) — and ``False`` for incidental reruns
    (``dv-store-rev`` classifier rebuilds, ``dv-panels`` grid rebuilds, the X-units
    relabel, or no/initial trigger). The boolean is threaded into
    :func:`bfs2.analytics.lineage.build_lineage_tree_figure`'s ``fit_focus``.
    """
    return str(triggered_id) in {
        "dv-scene",
        "dv-tracks",
        "dv-lineage-focus",
        "dv-lineage-reset",
        "dv-lineage-view",
    }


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


def y_unit_for_column(column: str | None) -> str:
    """Derive a physical Y-axis unit label from a feature column name (pure, F32).

    Used to report fit slopes in physical units (e.g. ``um^3/min`` for a
    volume-vs-time linear fit). The µm³ volume column (matched by the
    ``gpu_volume_um3`` substring, case-insensitively, regardless of the
    preprocessing suffix — the same rule :func:`pick_default_y` uses) yields
    ``"um^3"``, and the µm² area a 2-D image reports instead (``gpu_area_um2``)
    yields ``"um^2"``; every other column yields ``""`` (dimensionless), so the fit
    just reports a bare slope. Robust to ``None``/empty.
    """
    if column and "gpu_volume_um3" in str(column).lower():
        return "um^3"
    if column and "gpu_area_um2" in str(column).lower():
        return "um^2"
    return ""


def numeric_filters_to_preset(numeric_filters: list[tuple[str, float, float]] | None) -> dict[str, list[float]]:
    """Serialize the per-feature numeric range filters into a preset map (pure, REVIEW-MED3).

    Turns the ``(column, lo, hi)`` tuples (from the pattern-matching
    ``dv-numfilter`` rows) into a JSON-able ``{column: [lo, hi]}`` dict so a saved
    / exported / shared view config reproduces the SAME per-feature numeric
    windows. Malformed entries (missing column or a non-2-element range) are
    skipped; a later duplicate column overwrites an earlier one.
    """
    out: dict[str, list[float]] = {}
    for entry in numeric_filters or []:
        try:
            col, lo, hi = entry
        except (TypeError, ValueError):
            continue
        if not col:
            continue
        out[str(col)] = [float(lo), float(hi)]
    return out


def numeric_filters_from_preset(preset: dict | None) -> dict[str, list[float]]:
    """Restore the per-feature numeric range filters from a view config (pure, REVIEW-MED3).

    Reads the :data:`NUMERIC_FILTERS_KEY` block (written by
    :func:`numeric_filters_to_preset`) back into a ``{column: [lo, hi]}`` map the
    app applies to the matching ``dv-numfilter`` RangeSliders. Tolerates a missing
    block, non-dict values, and malformed ranges (those entries are dropped).
    """
    block = (preset or {}).get(NUMERIC_FILTERS_KEY)
    if not isinstance(block, dict):
        return {}
    out: dict[str, list[float]] = {}
    for col, rng in block.items():
        if not col or not isinstance(rng, (list, tuple)) or len(rng) != 2:
            continue
        try:
            out[str(col)] = [float(rng[0]), float(rng[1])]
        except (TypeError, ValueError):
            continue
    return out


def builtin_default_view_config(tracked: bool = True) -> dict:
    """Built-in MINIMAL default view config used when no default is saved (pure, F30/F45).

    F45: the viewer opens MINIMAL — a SINGLE extra ``line`` panel — instead of a
    large multi-panel set, so the user composes the view with the top "Add panel"
    toolbar. The two PRIMARY singletons (the editable chart + the lineage
    dendrogram) are always present in the unified grid, so this one extra panel
    sits below them. A user-SAVED default (under :data:`DEFAULT_PRESET_NAME`) still
    overrides this built-in one when present. The shape matches
    :func:`serialize_view_config` (a ``layout`` list of
    ``{"i", "type", "x", "y", "w", "h"}`` panels plus an empty ``filters`` block),
    so it round-trips through :func:`panels_from_view_config` /
    :func:`layout_from_view_config` exactly like a user-saved config.

    A project with no tracking results (``tracked=False``) gets an object TABLE
    panel instead of the per-track line panel, which would have nothing to draw.
    """
    ptype = "line" if tracked else "table"
    layout = [
        {"i": "panel-default-1", "type": ptype, "x": 0, "y": PANEL_DEFAULT_H, "w": GRID_COLS, "h": PANEL_DEFAULT_H},
    ]
    return {"layout": layout, "filters": {}}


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


def selection_xy(
    selected_data: dict | None,
    x_field: str | None,
    y_field: str | None,
) -> tuple[list[float], list[float]]:
    """Extract paired ``(x, y)`` arrays from a box/lasso ``selectedData`` payload (pure, F10).

    Each selected Plotly point carries its plotted ``x``/``y`` (and a per-point
    ``customdata`` row). The fit uses the points' ``x``/``y`` directly. Points
    missing either coordinate, or whose values are non-numeric, are skipped so a
    degenerate selection yields shorter (but still paired) arrays rather than
    raising. ``x_field``/``y_field`` are accepted for caller context/labelling but
    the coordinates always come from the point's ``x``/``y`` (what the user sees).
    Returns ``([], [])`` for a missing/empty selection.
    """
    if not selected_data:
        return [], []
    points = selected_data.get("points") or []
    xs: list[float] = []
    ys: list[float] = []
    for pt in points:
        if not isinstance(pt, dict):
            continue
        try:
            x = float(pt.get("x"))
            y = float(pt.get("y"))
        except (TypeError, ValueError):
            continue
        xs.append(x)
        ys.append(y)
    return xs, ys


def _selection_frames(selected_data: dict | None) -> list[float | None]:
    """Per-point FRAME (timepoint = ``customdata[1]``) for the SAME points
    :func:`selection_xy` keeps, so the list aligns 1:1 with the fit xs/ys (F75).

    Each entry is the float frame index, or ``None`` when the point lacks a numeric
    ``customdata[1]``. Used to RESCALE a timepoint X selection into the current
    units (frames/minutes/hours) when the regression is re-fit after a units toggle.
    """
    if not selected_data:
        return []
    out: list[float | None] = []
    for pt in selected_data.get("points") or []:
        if not isinstance(pt, dict):
            continue
        try:
            float(pt.get("x"))
            float(pt.get("y"))
        except (TypeError, ValueError):
            continue
        cd = pt.get("customdata")
        frame: float | None = None
        if isinstance(cd, (list, tuple)) and len(cd) > 1:
            try:
                frame = float(cd[1])
            except (TypeError, ValueError):
                frame = None
        out.append(frame)
    return out


def click_point_xy(click_data: dict | None) -> tuple[float | None, float | None, float | None]:
    """Plotted ``(x, y, z)`` of the clicked point from a ``clickData`` payload (pure).

    Reads the clicked point's plotted coordinates (what the user sees) so a
    highlight marker/annotation can be pinned exactly on it. ``z`` is only present
    for a 3D (``Scatter3d``) point and is ``None`` otherwise. Each coordinate is
    independently ``None`` when missing or non-numeric, so a 2D point yields
    ``(x, y, None)`` and a bad payload yields ``(None, None, None)``.
    """
    points = (click_data or {}).get("points") or []
    pt = points[0] if points and isinstance(points[0], dict) else None
    if pt is None:
        return None, None, None

    def _num(value) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    return _num(pt.get("x")), _num(pt.get("y")), _num(pt.get("z"))


def build_dblclick_highlight(click_data: dict | None, x_field: str | None) -> dict | None:
    """Assemble the persisted double-click highlight payload (pure).

    Combines :func:`click_to_track_and_timepoint` (track id + timepoint) with the
    point's plotted coordinates (:func:`click_point_xy`) into the dict the
    ``dv-dblclick-highlight`` store carries: ``{track_id, timepoint, x, y, z}``.
    Returns ``None`` when the click resolves to no track (nothing to highlight), so
    a stray click never clobbers an existing highlight with an empty marker.
    """
    track_id, timepoint = click_to_track_and_timepoint(click_data, x_field)
    if track_id is None:
        return None
    x, y, z = click_point_xy(click_data)
    return {"track_id": int(track_id), "timepoint": timepoint, "x": x, "y": y, "z": z}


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
    return _num(row.get(xcol)), _num(row.get(ycol)), None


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


def run_regression_fit(
    model: str,
    xs: list[float],
    ys: list[float],
    x_unit: str | None = None,
    y_unit: str | None = None,
) -> dict:
    """Dispatch a regression fit by name over the selected points (pure, F10/F32).

    ``model`` is ``"linear"`` or ``"exponential"``; the matching
    :mod:`bfs2.analytics.regression` fitter is applied to ``(xs, ys)``. Returns the
    fitter's result dict (carrying ``coeffs``/``equation``/``r2``/``rmse``/``n``/
    ``x_fit``/``y_fit`` on success, or ``error`` on degenerate input). An empty
    selection or an unknown model yields an ``error`` dict instead of raising.

    F32: ``x_unit`` (e.g. ``"min"`` when the X axis is plotted in minutes) and
    ``y_unit`` (the Y column's physical unit, e.g. ``"um^3"``) are forwarded so the
    slope is reported in physical units (e.g. ``um^3/min``). Both default to
    ``None`` (dimensionless — a bare slope).
    """
    if not xs or not ys:
        return {"model": model, "error": "Box/lasso-select points first, then choose a fit."}
    if model == "linear":
        return fit_linear(xs, ys, x_unit=x_unit, y_unit=y_unit)
    if model == "exponential":
        return fit_exponential(xs, ys, x_unit=x_unit, y_unit=y_unit)
    return {"model": model, "error": f"Unknown fit model '{model}'."}


def upsert_fit(fits: list[dict] | None, fit: dict | None) -> list[dict]:
    """Add/replace a fit in the stored fit list, keyed by model (pure, F33).

    The dashboard retains a LIST of fits so a linear AND an exponential fit on the
    SAME lasso selection can be overlaid + compared at once. Re-running a model
    REPLACES its prior entry (so re-clicking "Fit linear" updates, not duplicates,
    the linear fit) while leaving the other model's entry in place. A ``None``/
    empty ``fit`` returns the list unchanged. Returns a new list (input not
    mutated).
    """
    out = [f for f in (fits or []) if isinstance(f, dict)]
    if not fit:
        return out
    model = fit.get("model")
    out = [f for f in out if f.get("model") != model]
    out.append(fit)
    return out


def fit_result_text(result: dict | None) -> list[tuple[str, str]]:
    """Format a regression result dict into ``(label, value)`` rows (pure, F10).

    Renders the results panel: the equation, R^2, n, RMSE, and each named
    coefficient. An ``error`` result renders a single ``("Error", msg)`` row; an
    empty/None result renders nothing.
    """
    if not result:
        return []
    if result.get("error"):
        return [("Error", str(result["error"]))]
    rows: list[tuple[str, str]] = []
    if result.get("equation"):
        rows.append(("Equation", str(result["equation"])))
    if result.get("r2") is not None:
        rows.append(("R²", f"{float(result['r2']):.4f}"))
    if result.get("n") is not None:
        rows.append(("n", str(int(result["n"]))))
    if result.get("rmse") is not None:
        rows.append(("RMSE", f"{float(result['rmse']):.4g}"))
    for name, value in (result.get("coeffs") or {}).items():
        rows.append((str(name), f"{float(value):.4g}"))
    return rows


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


def build_filter_spec(
    scene: str | None,
    tracks: list | None,
    classes: list | None,
    tp_range: list | tuple | None,
    numeric_filters: list[tuple[str, float, float]] | None,
    conf_range: list | tuple | None,
    cat_filter: tuple[str, list | None] | None = None,
    outlier_factor: float | None = None,
    outlier_direction: str = "above",
    outlier_col: str | None = None,
    min_track_length: int | None = None,
    qc_invert: bool = False,
) -> FilterSpec:
    """Assemble a :class:`FilterSpec` from raw control values (pure).

    Folds the navbar's filter controls into the declarative ``FilterSpec`` the
    store applies uniformly across the chart, KPI cards, table, and napari push.

    Parameters
    ----------
    scene : str | None
        Selected scene key (``None``/empty = all scenes).
    tracks : list | None
        Selected track ids (empty/``None`` = all tracks).
    classes : list | None
        Included ``predicted_class`` values (empty/``None`` = all classes).
    tp_range : list | tuple | None
        ``[lo, hi]`` timepoint window, or ``None`` for the full range.
    numeric_filters : list[tuple[str, float, float]] | None
        Per-feature ``(column, lo, hi)`` range filters (ANDed). The "merged
        object" filter (F1) is just one of these whose column name contains
        ``merge``; it is auto-offered when such a column exists.
    conf_range : list | tuple | None
        ``[lo, hi]`` confidence window; the ``lo`` bound becomes
        :attr:`FilterSpec.min_confidence` when above 0.
    cat_filter : tuple[str, list | None] | None
        An optional ``(column, values)`` categorical include-filter on ANY
        low-cardinality string column (F1/F3, not just ``predicted_class``).
        When given AND ``classes`` is empty, it drives
        :attr:`FilterSpec.classes`/:attr:`FilterSpec.classes_column`; an explicit
        ``classes`` (the ``predicted_class`` chips) takes precedence. The backend
        ``FilterSpec`` carries a single categorical column, so the two share it
        with ``predicted_class`` winning.
    outlier_factor : float | None
        Median-volume outlier multiplier ``N`` (F14). When given (and positive)
        the outlier rule is active: ``col > N*median`` / ``col < median/N`` per
        ``outlier_direction``. ``None`` (or non-positive) leaves the rule off.
    outlier_direction : str
        ``"above"`` / ``"below"`` / ``"both"`` for the outlier rule (F14).
    outlier_col : str | None
        Discriminator column for the outlier rule; defaults to the µm³ volume
        column via the :data:`VOLUME_SENTINEL` when ``None`` and the rule is on.
    min_track_length : int | None
        Minimum track length in timepoints (F15). ``None`` (or < 1) = no filter.
    qc_invert : bool
        QC mode (F16): ``False`` excludes the flagged (outlier + short-track)
        rows; ``True`` shows ONLY them. Applies to the QC predicates only.
    """
    track_ids = tuple(int(t) for t in (tracks or []))
    class_vals = tuple(str(c) for c in (classes or []))
    class_col = "predicted_class"
    # No predicted_class chips selected but a generalized categorical filter is:
    # apply that column/values instead (single-categorical FilterSpec contract).
    if not class_vals and cat_filter is not None:
        col, vals = cat_filter
        vals = [str(v) for v in (vals or [])]
        if col and vals:
            class_col = str(col)
            class_vals = tuple(vals)
    tp = None
    if tp_range and len(tp_range) == 2 and tp_range[0] is not None and tp_range[1] is not None:
        tp = (float(tp_range[0]), float(tp_range[1]))
    numeric: tuple[tuple[str, float, float], ...] = tuple(
        (str(col), float(lo), float(hi)) for col, lo, hi in (numeric_filters or [])
    )
    min_conf = None
    if conf_range and len(conf_range) == 2 and conf_range[0] is not None:
        lo = float(conf_range[0])
        if lo > 0.0:
            min_conf = lo
    # F14: the outlier rule is active only for a positive factor; default the
    # discriminator column to the volume sentinel so the store resolves the µm³
    # column for us. A non-positive / missing factor leaves the rule off entirely.
    out_factor: float | None = None
    out_col: str | None = None
    if outlier_factor is not None and float(outlier_factor) > 0.0:
        out_factor = float(outlier_factor)
        out_col = outlier_col or VOLUME_SENTINEL
    # F15: only a length >= 1 is a real filter (1 keeps every track).
    min_len: int | None = None
    if min_track_length is not None and int(min_track_length) > 1:
        min_len = int(min_track_length)
    return FilterSpec(
        scene=_normalize_dropdown(scene),
        track_ids=track_ids,
        classes=class_vals,
        classes_column=class_col,
        timepoint_range=tp,
        numeric_ranges=numeric,
        min_confidence=min_conf,
        outlier_col=out_col,
        outlier_factor=out_factor,
        outlier_direction=outlier_direction or "above",
        min_track_length=min_len,
        qc_invert=bool(qc_invert),
    )


def find_merge_column(numeric_cols: list[str]) -> str | None:
    """Return the first numeric column whose name contains ``merge`` (F1), or None.

    The "merged object filter" is a first-class numeric range filter auto-offered
    when the feature schema has a merge/merge-score column (matched
    case-insensitively by substring); when absent it is simply covered by the
    generalized per-feature numeric filters. Pure (no Dash/store).
    """
    for col in numeric_cols or []:
        if "merge" in str(col).lower():
            return col
    return None


def qc_mode_to_invert(mode: str | None) -> bool:
    """Map the QC-mode SegmentedControl value to ``FilterSpec.qc_invert`` (pure, F16).

    ``"show_only"`` inverts the QC predicates (isolate the flagged outlier /
    short-track rows); anything else (``"exclude"`` / ``None``) keeps the default
    exclude behavior (drop the flagged rows). Returns the boolean fed to
    :func:`build_filter_spec`'s ``qc_invert``.
    """
    return str(mode) == "show_only"


def outlier_export_filenames(timestamp: str) -> dict[str, str]:
    """Build the two QC outlier export CSV filenames for a timestamp (pure, F16).

    The "Export outliers (CSV)" action writes two files under
    ``<project_root>/visualizations/exports/``: the SHORT-TRACK list and the
    OUTLIER-RULE track/timepoint rows. Both names embed ``timestamp`` (e.g.
    ``"20260615_120000"``) so repeated exports never clobber each other. Returns a
    ``{"short_tracks": name, "outlier_rows": name}`` map of bare filenames (the
    caller joins them onto the export directory).
    """
    ts = str(timestamp)
    return {
        "short_tracks": f"qc_short_tracks_{ts}.csv",
        "outlier_rows": f"qc_outlier_rows_{ts}.csv",
    }


def _sanitize_filename_token(token: str | None, fallback: str) -> str:
    """Reduce a token to a filesystem-safe stem fragment (pure, F71).

    Replaces any run of characters that aren't alphanumeric / dash / underscore /
    dot with a single ``_`` and strips leading/trailing ``.`` and ``_`` so the
    token can't introduce a path separator or traversal. An empty/blank token (or
    one that sanitizes to nothing) yields ``fallback``.
    """
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(token or "")).strip("._")
    return cleaned or fallback


def track_movie_filename(
    scene: str | None,
    track_id: int,
    feature: str | None,
    source: str | None = None,
) -> str:
    """Build the per-track MP4 filename embedding scene + track id + feature (pure, F71).

    Many projects hold MULTIPLE scenes, so a bare ``track_<id>_<feature>.mp4``
    collides across scenes. This embeds the SCENE (and an optional ``source`` /
    dataset token) so per-scene exports never overwrite each other:
    ``[<source>_]<scene>_track<id>_<feature>.mp4``. Every token is sanitized via
    :func:`_sanitize_filename_token` (path separators / traversal can't escape the
    output directory); a blank scene / feature falls back to a safe placeholder and
    a blank ``source`` is omitted entirely.
    """
    safe_scene = _sanitize_filename_token(scene, "scene")
    safe_feature = _sanitize_filename_token(feature, "feature")
    stem = f"{safe_scene}_track{int(track_id)}_{safe_feature}"
    safe_source = _sanitize_filename_token(source, "") if source else ""
    if safe_source:
        stem = f"{safe_source}_{stem}"
    return f"{stem}.mp4"


def parse_mp4_fps(value: str | float | int | None) -> int:
    """Coerce the FPS NumberInput value into a valid playback rate (pure, F72).

    The ``dv-mp4-fps`` control may hand back ``None`` (empty), a float, an int, or
    a string. This returns an int clamped to ``[MP4_FPS_MIN, MP4_FPS_MAX]``,
    falling back to :data:`MP4_FPS_DEFAULT` for a blank / non-numeric value, so the
    export always gets a sane rate.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return MP4_FPS_DEFAULT
    try:
        fps = int(round(float(value)))
    except (TypeError, ValueError):
        return MP4_FPS_DEFAULT
    return max(MP4_FPS_MIN, min(MP4_FPS_MAX, fps))


def assemble_zone_bounds(
    x_range: list | tuple | None,
    y_range: list | tuple | None,
    z_range: list | tuple | None,
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    """Assemble per-axis ``[lo, hi]`` slider values into a zone-bounds tuple (pure, F17).

    Returns ``(xmin, xmax, ymin, ymax, zmin, zmax)`` for
    :meth:`TrackDataStore.tracks_in_zone`. A missing / malformed axis range
    contributes ``(None, None)`` (unbounded on that axis), so a partially-set zone
    (e.g. only X/Y sliders moved) still selects sensibly. Each present
    ``[lo, hi]`` is coerced to floats and ordered so ``lo <= hi`` regardless of
    how the RangeSlider handed back its two thumbs.
    """

    def _axis(rng) -> tuple[float | None, float | None]:
        if not rng or len(rng) != 2 or rng[0] is None or rng[1] is None:
            return None, None
        lo, hi = float(rng[0]), float(rng[1])
        return (lo, hi) if lo <= hi else (hi, lo)

    xmin, xmax = _axis(x_range)
    ymin, ymax = _axis(y_range)
    zmin, zmax = _axis(z_range)
    return xmin, xmax, ymin, ymax, zmin, zmax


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


def preset_from_controls(values: dict) -> dict:
    """Serialize the current control values into a JSON-able preset dict (F12).

    ``values`` maps each :data:`PRESET_CONTROL_KEYS` key to its control's current
    value. Only known keys are kept (so an unrelated key can't bloat the preset),
    and values are passed through unchanged (all are already JSON-serializable
    scalars/lists). Missing keys are dropped rather than stored as ``None`` so a
    later :func:`preset_to_control_values` leaves those controls untouched.
    """
    return {k: values[k] for k in PRESET_CONTROL_KEYS if k in values and values[k] is not None}


def preset_to_control_values(preset: dict) -> dict:
    """Restore a preset dict to a ``{key: value}`` map for the controls (F12).

    The inverse of :func:`preset_from_controls`: keeps only recognized
    :data:`PRESET_CONTROL_KEYS` so a hand-edited/foreign preset can't inject
    arbitrary control values. Keys absent from the preset are omitted (the caller
    leaves those controls at their current value).
    """
    preset = preset or {}
    return {k: preset[k] for k in PRESET_CONTROL_KEYS if k in preset}


def make_panel_id(seq: int) -> str:
    """Build a stable panel id from a monotonic sequence number (pure, F18).

    Panel ids double as the DashGridLayout ``DraggableWrapper`` ids AND the
    layout items' ``i`` keys, so they must be stable strings. The id is
    ``"panel-<seq>"``; the sequence comes from a server-side counter so ids never
    collide even after panels are removed and re-added.
    """
    return f"panel-{int(seq)}"


def next_panel_origin(layout: list[dict] | None) -> tuple[int, int]:
    """Pick the (x, y) grid origin for a NEW panel given the current layout (pure, F18).

    Places the new panel below the lowest occupied row so it never overlaps an
    existing one (DashGridLayout will compact it upward as space allows). With an
    empty/None layout the origin is ``(0, 0)``. Each layout item is a
    ``{"i", "x", "y", "w", "h"}`` dict; malformed entries are ignored.
    """
    bottom = 0
    for item in layout or []:
        if not isinstance(item, dict):
            continue
        try:
            y = int(item.get("y", 0))
            h = int(item.get("h", 0))
        except (TypeError, ValueError):
            continue
        bottom = max(bottom, y + h)
    return 0, bottom


def add_panel(
    panels: list[dict] | None,
    layout: list[dict] | None,
    plot_type: str,
    panel_id: str,
    defaults: dict | None = None,
) -> tuple[list[dict], list[dict]]:
    """Append a new panel of ``plot_type`` to the panel list + grid layout (pure, F18/F19).

    Returns ``(panels, layout)`` extended with the new panel. ``panels`` carries
    one ``{"id", "type", "x", "y", "color_by", "x_bin", "y_bin"}`` dict per panel
    (the panel MODEL — what each slot renders AND with what axes/color/binning);
    ``layout`` carries the matching DashGridLayout ``{"i", "x", "y", "w", "h"}``
    item (its grid position/size). The new panel is placed below the current
    content via :func:`next_panel_origin`. An unknown ``plot_type`` raises
    :class:`ValueError` so the palette can't inject a type the renderer doesn't
    handle.

    F65: the new panel's per-panel axis config is SEEDED from ``defaults`` (the
    current global X/Y/Color controls, via :func:`global_panel_defaults`) so it
    opens showing the same axes as the main chart; the user then tweaks it in the
    right-click config menu. ``defaults=None`` seeds ``None`` axes (the figure
    callback still defaults them from the live global controls).
    """
    if plot_type not in PANEL_TYPES:
        raise ValueError(f"Unknown panel type {plot_type!r}. Valid types: {', '.join(PANEL_TYPES)}")
    panels = list(panels or [])
    layout = list(layout or [])
    x, y = next_panel_origin(layout)
    panels.append(seed_panel_config({"id": panel_id, "type": plot_type}, defaults))
    layout.append({"i": panel_id, "x": x, "y": y, "w": PANEL_DEFAULT_W, "h": PANEL_DEFAULT_H})
    return panels, layout


def remove_panel(
    panels: list[dict] | None,
    layout: list[dict] | None,
    panel_id: str,
) -> tuple[list[dict], list[dict]]:
    """Drop the panel with ``panel_id`` from the panel list + layout (pure, F18).

    Returns ``(panels, layout)`` with every entry whose id/``i`` equals
    ``panel_id`` removed. Unknown ids are a no-op (return the inputs unchanged).
    """
    panels = [p for p in (panels or []) if p.get("id") != panel_id]
    layout = [item for item in (layout or []) if item.get("i") != panel_id]
    return panels, layout


def default_unified_panels() -> list[dict]:
    """Built-in default panel MODEL for the unified grid (pure, F35).

    The unified grid (F35) drives EVERY panel — including the two primary
    singletons (the editable chart and the lineage dendrogram) — from a single
    ``dv-panels`` store, so they can be dragged/resized anywhere. The default set
    is just those two primaries; the F30 default-view bootstrap then ADDS the
    extra palette panels on top. Returns ``[{"id", "type"}, ...]`` matching the
    panel model the wrapper builder dispatches on.
    """
    return [
        {"id": PRIMARY_CHART_PANEL_ID, "type": PRIMARY_CHART_PANEL_TYPE},
        {"id": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage"},
    ]


def default_unified_layout() -> list[dict]:
    """Built-in default grid geometry for the unified grid's two primaries (pure, F35).

    Lays the editable chart beside the lineage dendrogram across the 12-column
    grid (chart 7 wide, lineage 5 wide, both ``h=9`` tall), matching the panel set
    from :func:`default_unified_panels`. Returns the DashGridLayout
    ``itemLayout`` (``{"i", "x", "y", "w", "h"}`` items).
    """
    return [
        {"i": PRIMARY_CHART_PANEL_ID, "x": 0, "y": 0, "w": 7, "h": 12},
        {"i": PRIMARY_LINEAGE_PANEL_ID, "x": 7, "y": 0, "w": 5, "h": 12},
    ]


def merge_panels_with_primaries(
    extra_panels: list[dict] | None,
    primary_panels: list[dict] | None = None,
) -> list[dict]:
    """Prepend the two PRIMARY panels onto a list of EXTRA panels (pure, F35/F69).

    A saved/built-in view config stores only the EXTRA (palette-added) panels
    (:func:`extra_panels_from_view_config`); the unified grid (F35) needs the FULL
    panel set, with the two primary singletons FIRST so their stable graph ids
    (``dv-chart`` / ``dv-lineage``) render. Any extra that collides with a primary
    id is dropped (the primaries are singletons), preserving extra order
    otherwise.

    F69: ``primary_panels`` (the restored primary entries from
    :func:`panels_from_view_config`, which carry each primary's saved per-panel
    ``classifier``) lets a loaded view restore the PRIMARY chart's classifier too;
    a primary entry's config is folded onto the default primary so its stable id /
    type are kept. With no ``primary_panels`` the plain defaults are used (the
    primary's axes still come from the restored GLOBAL controls).
    """
    by_id = {str(p.get("id")): p for p in (primary_panels or []) if p.get("id") in PRIMARY_PANEL_IDS}
    primaries: list[dict] = []
    for default in default_unified_panels():
        saved = by_id.get(str(default["id"]))
        if saved and saved.get("classifier"):
            primaries.append({**default, "classifier": saved["classifier"]})
        else:
            primaries.append(default)
    extras = [p for p in (extra_panels or []) if p.get("id") not in PRIMARY_PANEL_IDS]
    return [*primaries, *extras]


def toggle_maximized_panel(current: str | None, panel_id: str | None) -> str | None:
    """Compute the next ``dv-maximized`` value for a maximize/restore click (pure, F38).

    Implements the maximize/restore STATE TRANSITION for the per-panel maximize
    control and the maximized-view close (✕) button:

    - Clicking maximize on a panel whose id is NOT currently maximized sets the
      store to that ``panel_id`` (enter full-view).
    - Clicking maximize on the ALREADY-maximized panel — or the close button
      (passed as ``panel_id is None``) — clears the store to ``None`` (restore the
      previously-configured layout).
    - A blank ``panel_id`` ("" ) is treated like ``None`` (restore).

    Returns the new maximized panel id, or ``None`` for the restored (grid) view.
    """
    pid = str(panel_id) if panel_id else None
    if pid is None:
        return None
    return None if str(current) == pid else pid


def maximize_item_layout(
    layout: list[dict] | None,
    maximized_id: str | None,
    cols: int = GRID_COLS,
    full_h: int = MAXIMIZE_FULL_H,
) -> list[dict]:
    """Compute the DashGridLayout ``itemLayout`` for the maximized view (pure, F38).

    When ``maximized_id`` names a panel, that panel is pinned to fill the grid
    (``x=0, y=0, w=cols, h=full_h``) and every OTHER panel is parked on a
    zero-height row far below it (``w=cols, h=0``, stacked) so only the maximized
    panel is visible — WITHOUT removing any item from the grid (so no DOM teardown
    / blank graphs: F35's invariant). When ``maximized_id`` is ``None``/blank or
    names no live panel, the input ``layout`` is returned unchanged (the restored
    view). Geometry is coerced to ints; entries without an ``i`` are dropped.
    """
    items = [item for item in (layout or []) if isinstance(item, dict) and item.get("i")]
    target = str(maximized_id) if maximized_id else None
    ids = {str(item["i"]) for item in items}
    if target is None or target not in ids:
        return [
            {
                "i": str(item["i"]),
                "x": int(item.get("x", 0)),
                "y": int(item.get("y", 0)),
                "w": int(item.get("w", PANEL_DEFAULT_W)),
                "h": int(item.get("h", PANEL_DEFAULT_H)),
            }
            for item in items
        ]
    out: list[dict] = [{"i": target, "x": 0, "y": 0, "w": int(cols), "h": int(full_h)}]
    parked_y = int(full_h)
    for item in items:
        pid = str(item["i"])
        if pid == target:
            continue
        out.append({"i": pid, "x": 0, "y": parked_y, "w": int(cols), "h": 0})
        parked_y += 1
    return out


def even_tile_layout(
    panel_ids: list[str] | None,
    cols: int = GRID_COLS,
    total_rows: int = 12,
) -> list[dict]:
    """Equally tile every panel id into a near-square grid (pure, F64).

    Returns a DashGridLayout ``itemLayout`` (a list of ``{"i", "x", "y", "w", "h"}``)
    that lays ``panel_ids`` out so they evenly share the view (maximizing per-panel
    area): 1 -> full; 2 -> two side-by-side halves; 3 -> a 2-wide row + a full-width
    row (2+1); 4 -> 2x2 quadrants; 5/6 -> 3x2; N -> a ``ceil(sqrt(N))``-column grid.

    The full ``cols`` column budget is used on every row and ``total_rows`` is split
    evenly across the rows, so no two tiles overlap and the widths in each row sum to
    ``cols`` (any column/row remainder is handed to the leftmost/topmost tiles so the
    budget is exhausted exactly). For the common 2/4/6-panel dashboards this yields
    uniform tiles (12/2=6 or 12/3=4 wide; ``total_rows`` split into equal-height
    rows). Ids are coerced to ``str``; duplicates and blanks are dropped.
    """
    ids: list[str] = []
    seen: set[str] = set()
    for pid in panel_ids or []:
        s = str(pid)
        if s and s not in seen:
            seen.add(s)
            ids.append(s)
    n = len(ids)
    if n == 0:
        return []

    n_cols = max(1, math.ceil(math.sqrt(n)))
    n_rows = max(1, math.ceil(n / n_cols))

    # Split total_rows into n_rows bands; hand the remainder to the topmost bands so
    # the heights sum to total_rows (rows never overlap).
    base_h, extra_h = divmod(int(total_rows), n_rows)
    row_heights = [base_h + (1 if r < extra_h else 0) for r in range(n_rows)]
    row_y = [sum(row_heights[:r]) for r in range(n_rows)]

    out: list[dict] = []
    for idx, pid in enumerate(ids):
        row = idx // n_cols
        col = idx % n_cols
        # The LAST row may hold fewer than n_cols tiles; spread cols over exactly
        # the tiles in THIS row so each row's widths still sum to cols (e.g. n=3 ->
        # row 0 has 2 half-width tiles, row 1 has 1 full-width tile).
        tiles_in_row = min(n_cols, n - row * n_cols)
        base_w, extra_w = divmod(int(cols), tiles_in_row)
        widths = [base_w + (1 if c < extra_w else 0) for c in range(tiles_in_row)]
        x = sum(widths[:col])
        out.append(
            {
                "i": pid,
                "x": int(x),
                "y": int(row_y[row]),
                "w": int(widths[col]),
                "h": int(row_heights[row]),
            }
        )
    return out


def panel_is_maximized(maximized_id: str | None, panel_id: str | None) -> bool:
    """Return whether ``panel_id`` is the currently-maximized panel (pure, F60).

    The figure builders thread this so the maximized panel's chart can FILL the
    full-view window — most importantly a trellis, whose figure otherwise keeps its
    fixed ``rows * panel_height`` pixel height and stays small inside the maximized
    panel. A truthy match (both non-empty, equal as strings) sets
    :attr:`bfs2.analytics.track_plots.ChartSpec.fill_height` so the trellis fills
    the viewport. Robust to ``None``/blank on either side (no panel maximized).
    """
    if not maximized_id or not panel_id:
        return False
    return str(maximized_id) == str(panel_id)


def panel_type_map(panels: list[dict] | None) -> dict[str, str]:
    """Map each panel id to its plot type (pure, F18).

    The per-panel render callback looks up a panel's type by its id; this builds
    that ``{id: type}`` lookup from the panel list, skipping entries without a
    usable id.
    """
    out: dict[str, str] = {}
    for panel in panels or []:
        pid = panel.get("id")
        if pid:
            out[str(pid)] = str(panel.get("type", "line"))
    return out


def _normalize_bin(spec) -> dict:
    """Coerce a per-axis bin spec to a clean ``{"mode", "value"}`` dict (pure, F68).

    Returns :data:`NO_BIN` for anything that isn't a recognized binning spec
    (``None``, a non-dict, or an unknown/``"none"`` mode). A ``"percentile"`` /
    ``"absolute"`` spec keeps its ``mode`` and carries ``value`` through (the
    backend :func:`bfs2.analytics.track_plots.compute_bin_edges` validates the
    number and falls back to the unbinned chart on a degenerate one). Always
    returns a fresh dict so callers can mutate it without aliasing the input.
    """
    if not isinstance(spec, dict):
        return dict(NO_BIN)
    mode = spec.get("mode")
    if mode not in BIN_MODES or mode == "none":
        return dict(NO_BIN)
    out: dict = {"mode": mode}
    if "value" in spec:
        out["value"] = spec.get("value")
    return out


def normalize_panel(panel: dict | None, defaults: dict | None = None) -> dict:
    """Normalize ONE panel-model entry to the full per-panel schema (pure, F65/F66/F68/F69).

    The panel model entry grew from ``{"id", "type"}`` to
    ``{"id", "type", "x", "y", "color_by", "x_bin", "y_bin", "classifier"}``. This
    fills any missing per-panel config field, so an OLD ``{"id", "type"}`` entry
    (saved before per-panel axes) loads with its x/y/color_by taken from
    ``defaults`` (the current GLOBAL X/Y/Color controls), unbinned axes
    (:data:`NO_BIN`), and the default classifier sentinel.

    ``defaults`` is a ``{"x", "y", "color_by", "classifier"}`` map (e.g. from
    :func:`global_panel_defaults`); missing keys fall back to ``None`` /
    :data:`PANEL_CLASSIFIER_DEFAULT`. ``y`` may be a single column or a list of
    feature columns (multi-Y) and is carried through unchanged. The ``id`` and
    ``type`` are preserved; an entry with no ``id`` still normalizes (the caller
    decides whether to keep it).
    """
    panel = panel or {}
    defaults = defaults or {}
    out: dict = {
        "id": panel.get("id"),
        "type": panel.get("type", "line"),
    }
    out["x"] = panel.get("x", defaults.get("x"))
    out["y"] = panel.get("y", defaults.get("y"))
    out["color_by"] = panel.get("color_by", defaults.get("color_by"))
    out["x_bin"] = _normalize_bin(panel.get("x_bin"))
    out["y_bin"] = _normalize_bin(panel.get("y_bin"))
    # F69: the per-panel "Color by classifier" choice (precedent: the per-panel
    # classifier control). Persisted in the panel model so a saved/shared view
    # restores each panel's classifier override; defaults to the
    # "(default)" sentinel (the panel uses its own Color-by) when unset.
    out["classifier"] = panel.get("classifier", defaults.get("classifier")) or PANEL_CLASSIFIER_DEFAULT
    return out


def normalize_panels(panels: list[dict] | None, defaults: dict | None = None) -> list[dict]:
    """Normalize EVERY panel-model entry to the full per-panel schema (pure, F65).

    Maps :func:`normalize_panel` over the list, skipping entries with no ``id``
    (so a malformed model never injects an id-less panel). Back-compat: old
    ``{"id", "type"}`` entries gain x/y/color_by from ``defaults`` and unbinned
    axes — the figure callbacks then build each panel's ChartSpec from its OWN
    config rather than the global controls.
    """
    out: list[dict] = []
    for panel in panels or []:
        if not isinstance(panel, dict) or not panel.get("id"):
            continue
        out.append(normalize_panel(panel, defaults))
    return out


def global_panel_defaults(x, y, color_by) -> dict:
    """Bundle the GLOBAL X/Y/Color control values into a panel-defaults dict (pure, F65).

    The global ``dv-x`` / ``dv-y`` / ``dv-color`` controls are now the DEFAULT a
    newly-added panel seeds its per-panel config from (and the fallback an old
    ``{"id", "type"}`` entry loads with). Returns ``{"x", "y", "color_by"}`` for
    :func:`normalize_panel` / :func:`seed_panel_config`.
    """
    return {"x": x, "y": y, "color_by": color_by}


def seed_panel_config(panel: dict | None, defaults: dict | None = None) -> dict:
    """Seed a NEW panel's per-panel config from the global control defaults (pure, F65).

    A panel added from the palette carries only ``{"id", "type"}``; this stamps
    it with the current global X/Y/Color (``defaults`` from
    :func:`global_panel_defaults`) and unbinned axes, so the new panel opens
    showing the same axes as the main chart and the user then tweaks it via the
    right-click config menu. Thin wrapper over :func:`normalize_panel` — kept
    separate so the "seed a new panel" intent reads clearly at the call site.
    """
    return normalize_panel(panel, defaults)


def merge_panel_config(panels: list[dict] | None, panel_id: str | None, edit: dict | None) -> list[dict]:
    """Merge a right-click config edit into ONE panel's model entry (pure, F67/F68).

    Returns a NEW panel list with the entry whose ``id == panel_id`` updated by
    the recognized keys in ``edit`` (``type``, ``x``, ``y``, ``color_by``,
    ``x_bin``, ``y_bin``, ``classifier``); every other panel is returned
    unchanged. Only keys
    PRESENT in ``edit`` are applied (a partial edit — e.g. just ``x_bin`` —
    leaves the other fields alone), so the right-click menu can change a single
    field and auto-replot. Unknown ids / a ``None`` edit / no matching panel are
    a no-op (the input list is returned, entries copied). The two bin fields are
    re-normalized via :func:`_normalize_bin` so a ``{"mode": "none"}`` edit
    clears binning and a bad value collapses to unbinned.
    """
    allowed = ("type", "x", "y", "color_by", "x_bin", "y_bin", "classifier")
    edit = edit or {}
    out: list[dict] = []
    for panel in panels or []:
        if not isinstance(panel, dict):
            continue
        if panel_id is not None and str(panel.get("id")) == str(panel_id):
            merged = dict(panel)
            for key in allowed:
                if key in edit:
                    if key in ("x_bin", "y_bin"):
                        merged[key] = _normalize_bin(edit[key])
                    else:
                        merged[key] = edit[key]
            out.append(merged)
        else:
            out.append(dict(panel))
    return out


def panel_config_map(panels: list[dict] | None) -> dict[str, dict]:
    """Map each panel id to its full normalized per-panel config (pure, F65).

    Builds an ``{id: {"type", "x", "y", "color_by", "x_bin", "y_bin"}}`` lookup
    the figure callbacks read so EACH panel builds its ChartSpec from its OWN
    axes/color/binning rather than the global controls. Entries are normalized
    (so an old ``{"id", "type"}`` entry comes back with defaulted fields, here
    with ``None`` defaults — callers that want global fallbacks pass an already
    normalized list). Id-less entries are skipped.
    """
    out: dict[str, dict] = {}
    for panel in panels or []:
        if not isinstance(panel, dict):
            continue
        pid = panel.get("id")
        if not pid:
            continue
        out[str(pid)] = normalize_panel(panel)
    return out


def merge_panel_classifiers(panels: list[dict] | None, classifier_map: dict[str, str] | None) -> list[dict]:
    """Stamp each panel's "Color by classifier" choice into its model entry (pure, F69).

    The per-panel classifier is held in a SEPARATE ``dv-panel-classifier`` widget
    keyed by panel id (precedent: the per-panel classifier control), so it does
    not naturally live in the ``dv-panels`` model. Before a view is serialized,
    this folds the ``{panel_id: classifier}`` widget values into the panel list so
    :func:`serialize_view_config` captures each panel's classifier alongside its
    axes/color/binning. Returns a NEW list (entries copied); a panel absent from
    ``classifier_map`` keeps its existing ``classifier`` (or none). The empty /
    sentinel value is stored verbatim so a round-trip is exact.
    """
    cmap = classifier_map or {}
    out: list[dict] = []
    for panel in panels or []:
        if not isinstance(panel, dict):
            continue
        merged = dict(panel)
        pid = str(panel.get("id"))
        if pid in cmap:
            merged["classifier"] = cmap[pid]
        out.append(merged)
    return out


def panel_classifiers_from_config(config: dict | None) -> dict[str, str]:
    """Extract the ``{panel_id: classifier}`` map from a view config (pure, F69).

    The mirror of :func:`merge_panel_classifiers`: reads each restored panel's
    ``classifier`` (via :func:`panels_from_view_config`) into a map the Load
    callback drives back into the per-panel ``dv-panel-classifier`` widgets, so a
    loaded/shared view restores each panel's classifier override. Panels with the
    default sentinel are INCLUDED (so the widget is explicitly reset to default on
    load); id-less entries are skipped.
    """
    out: dict[str, str] = {}
    for panel in panels_from_view_config(config):
        pid = panel.get("id")
        if pid:
            out[str(pid)] = panel.get("classifier") or PANEL_CLASSIFIER_DEFAULT
    return out


def sync_layout(panels: list[dict] | None, current_layout: list[dict] | None) -> list[dict]:
    """Fold a DashGridLayout ``currentLayout`` back onto the panel list (pure, F18/F24).

    After the user drags/resizes, ``currentLayout`` carries the up-to-date
    ``{"i", "x", "y", "w", "h"}`` for each panel. This returns a layout list
    aligned to ``panels`` (one entry per existing panel, in panel order), using
    the matching ``currentLayout`` geometry when present and falling back to a
    stacked default for any panel the layout doesn't yet cover. Layout items for
    panels that no longer exist are dropped — so the serialized config only ever
    describes live panels.
    """
    geom: dict[str, dict] = {}
    for item in current_layout or []:
        if isinstance(item, dict) and item.get("i"):
            geom[str(item["i"])] = item
    out: list[dict] = []
    y_cursor = 0
    for panel in panels or []:
        pid = str(panel.get("id"))
        item = geom.get(pid)
        if item is not None:
            entry: dict[str, Any] = {
                "i": pid,
                "x": int(item.get("x", 0)),
                "y": int(item.get("y", 0)),
                "w": int(item.get("w", PANEL_DEFAULT_W)),
                "h": int(item.get("h", PANEL_DEFAULT_H)),
            }
            y_cursor = max(y_cursor, entry["y"] + entry["h"])
        else:
            entry = {"i": pid, "x": 0, "y": y_cursor, "w": PANEL_DEFAULT_W, "h": PANEL_DEFAULT_H}
            y_cursor += PANEL_DEFAULT_H
        out.append(entry)
    return out


def grid_items_match_panels(mounted_ids: list[str] | None, panels: list[dict] | None) -> bool:
    """True when the grid's mounted item ids are exactly the panel ids in ``panels`` (pure).

    A mismatch means the grid is still showing an older panel set: the rebuild
    for the new set was dropped, so the grid has to rebuild its items.
    """
    return {str(i) for i in (mounted_ids or [])} == {str(p.get("id")) for p in (panels or []) if p.get("id")}


def serialize_view_config(
    panels: list[dict] | None,
    current_layout: list[dict] | None,
    controls: dict | None,
    numeric_filters: list[tuple[str, float, float]] | None = None,
) -> dict:
    """Serialize the FULL dashboard view into a shareable config dict (pure, F24).

    The config captures BOTH the panel layout (each panel's plot type and its
    grid position/size) AND the filter/control settings, so a collaborator who
    loads it sees the same panels + filters without re-setting anything::

        {
          "layout": [{"i": "panel-1", "type": "scatter", "x": 0, "y": 0, "w": 6, "h": 8}, ...],
          "filters": {<PRESET_CONTROL_KEYS subset>, "numeric_filters": {col: [lo, hi]}},
        }

    The ``layout`` merges the panel MODEL (id + type) with the live grid geometry
    via :func:`sync_layout` so positions/sizes reflect the user's latest
    drag/resize. ``filters`` keeps only recognized control keys
    (:func:`preset_from_controls`) PLUS — for REVIEW-MED3 — the per-feature
    numeric range filters under :data:`NUMERIC_FILTERS_KEY` (via
    :func:`numeric_filters_to_preset`), so a loaded/shared config reproduces the
    SAME filtered view (category values + QC block live in ``controls``; numeric
    ranges come from ``numeric_filters``). The result is JSON-serializable and
    round-trips through :func:`panels_from_view_config` /
    :func:`layout_from_view_config` / :func:`filters_from_view_config`.
    """
    geom = {item["i"]: item for item in sync_layout(panels, current_layout)}
    type_by_id = panel_type_map(panels)
    cfg_by_id = panel_config_map(panels)
    layout: list[dict] = []
    for panel in panels or []:
        pid = str(panel.get("id"))
        g = geom.get(pid, {"x": 0, "y": 0, "w": PANEL_DEFAULT_W, "h": PANEL_DEFAULT_H})
        # F65/F66/F68/F69: the per-panel AXIS + classifier config
        # (x/y/color/binning/classifier) lives under cfg_* keys so it never collides
        # with the grid GEOMETRY x/y. An old config without these restores with
        # global-defaulted axes and the default classifier sentinel (back-compat).
        pcfg = cfg_by_id.get(pid, {})
        layout.append(
            {
                "i": pid,
                "type": type_by_id.get(pid, "line"),
                "x": int(g.get("x", 0)),
                "y": int(g.get("y", 0)),
                "w": int(g.get("w", PANEL_DEFAULT_W)),
                "h": int(g.get("h", PANEL_DEFAULT_H)),
                "cfg_x": pcfg.get("x"),
                "cfg_y": pcfg.get("y"),
                "cfg_color_by": pcfg.get("color_by"),
                "cfg_classifier": pcfg.get("classifier", PANEL_CLASSIFIER_DEFAULT),
                "x_bin": pcfg.get("x_bin", dict(NO_BIN)),
                "y_bin": pcfg.get("y_bin", dict(NO_BIN)),
            }
        )
    filters = preset_from_controls(controls or {})
    nf = numeric_filters_to_preset(numeric_filters)
    if nf:
        filters[NUMERIC_FILTERS_KEY] = nf
    return {"layout": layout, "filters": filters}


def panels_from_view_config(config: dict | None) -> list[dict]:
    """Restore the panel MODEL list from a view config (pure, F24).

    Reads the config's ``layout`` (written by :func:`serialize_view_config`) into
    the ``[{"id", "type", "x", "y", "color_by", "x_bin", "y_bin"}, ...]`` panel
    list the grid rebuilds from. Entries with no id are skipped and an
    unrecognized type falls back to ``"line"`` so a hand-edited / foreign config
    can never inject a panel the renderer doesn't handle. An older (F12)
    flat-control preset with no ``layout`` yields ``[]``.

    F65/F66/F68/F69: the per-panel AXIS + classifier config is restored from the
    serialized ``cfg_x`` / ``cfg_y`` / ``cfg_color_by`` / ``cfg_classifier`` /
    ``x_bin`` / ``y_bin`` keys (kept distinct from the grid GEOMETRY ``x`` /
    ``y``). An older config without these restores each entry with
    ``x``/``y``/``color_by`` = ``None``, unbinned axes, and the default classifier
    sentinel; the figure callbacks then default those from the global controls via
    :func:`normalize_panels`.
    """
    panels: list[dict] = []
    for item in (config or {}).get("layout") or []:
        if not isinstance(item, dict):
            continue
        pid = item.get("i") or item.get("id")
        if not pid:
            continue
        ptype = item.get("type", "line")
        if ptype not in VALID_PANEL_MODEL_TYPES:
            ptype = "line"
        panels.append(
            {
                "id": str(pid),
                "type": str(ptype),
                "x": item.get("cfg_x"),
                "y": item.get("cfg_y"),
                "color_by": item.get("cfg_color_by"),
                "classifier": item.get("cfg_classifier") or PANEL_CLASSIFIER_DEFAULT,
                "x_bin": _normalize_bin(item.get("x_bin")),
                "y_bin": _normalize_bin(item.get("y_bin")),
            }
        )
    return panels


def extra_panels_from_view_config(config: dict | None) -> list[dict]:
    """Restore only the EXTRA (palette-added) panels from a view config (REVIEW-MED4).

    The two PRIMARY panels live in a static grid and are never stored in the
    ``dv-panels`` model, so loading a saved view must drive ONLY the extras into
    that store. This drops the reserved primary ids (:data:`PRIMARY_PANEL_IDS`)
    from :func:`panels_from_view_config`, preserving order, so a loaded config
    restores the extra panels without ever duplicating a primary singleton.
    """
    return [p for p in panels_from_view_config(config) if p.get("id") not in PRIMARY_PANEL_IDS]


def layout_from_view_config(config: dict | None) -> list[dict]:
    """Restore the DashGridLayout ``itemLayout`` from a view config (pure, F24).

    Maps the config's ``layout`` to the ``{"i", "x", "y", "w", "h"}`` grid items
    the component positions from (dropping the panel ``type``, which lives in the
    panel model). Skips entries with no id; coerces geometry to ints with sane
    defaults so a partial config still lays out.
    """
    out: list[dict] = []
    for item in (config or {}).get("layout") or []:
        if not isinstance(item, dict):
            continue
        pid = item.get("i") or item.get("id")
        if not pid:
            continue
        out.append(
            {
                "i": str(pid),
                "x": int(item.get("x", 0)),
                "y": int(item.get("y", 0)),
                "w": int(item.get("w", PANEL_DEFAULT_W)),
                "h": int(item.get("h", PANEL_DEFAULT_H)),
            }
        )
    return out


def filters_from_view_config(config: dict | None) -> dict:
    """Restore the filter/control values from a view config (pure, F24).

    Reads the config's ``filters`` block back into a ``{key: value}`` control map
    (only recognized :data:`PRESET_CONTROL_KEYS`, via
    :func:`preset_to_control_values`). Falls back to treating the WHOLE config as
    a flat control dict when it has no ``filters`` block — so an older (F12)
    preset (just control values, no layout) still restores its filters.
    """
    config = config or {}
    block = config.get("filters")
    if isinstance(block, dict):
        return preset_to_control_values(block)
    return preset_to_control_values(config)


def numeric_filters_from_view_config(config: dict | None) -> dict[str, list[float]]:
    """Restore the per-feature numeric range filters from a view config (pure, REVIEW-MED3).

    Pulls the :data:`NUMERIC_FILTERS_KEY` block from the config's ``filters``
    section (or the flat config, for an older preset) via
    :func:`numeric_filters_from_preset`, yielding the ``{column: [lo, hi]}`` map
    the app applies to the matching ``dv-numfilter`` RangeSliders so a loaded /
    shared config reproduces the same per-feature windows.
    """
    config = config or {}
    block = config.get("filters")
    source = block if isinstance(block, dict) else config
    return numeric_filters_from_preset(source)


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
    the line chart and the trellis facets respect the same user-set limit.
    """
    cap = int(max_tracks) if max_tracks and max_tracks > 0 else DEFAULT_MAX_TRACKS
    ct = spec.chart_type
    if ct == "stacked_area":
        return store.get_class_proportions(
            class_col=spec.color_by or "predicted_class", x=spec.x, scene=scene, spec=filter_spec
        )
    if ct in ("histogram", "box", "violin"):
        return store.get_feature_distribution(spec.y, scene=scene, track_ids=track_ids or None, spec=filter_spec)
    # Timeseries-like charts (scatter/line/line+markers/trellis/bar). Always carry
    # the metadata columns the figure builder needs for per-point customdata rows
    # (track_id, timepoint, predicted_class) and hover, on TOP of the plotted
    # x/y/color/facet columns. track_id/timepoint are added by get_track_timeseries
    # itself; predicted_class is included only when the project has predictions so
    # the column reference stays valid. de-duped via dict.fromkeys (order-stable).
    ids = track_ids or store.track_ids(scene)[:cap]
    meta = ["predicted_class"] if "predicted_class" in store.all_columns() else []
    cols = [
        c
        for c in dict.fromkeys(
            (spec.x, "timepoint", spec.y, *spec.y_extra, spec.color_by, spec.facet_by, *meta, "object_id")
        )
        if c
    ]
    if not ids:
        # No tracking results for this scene (e.g. a fixed single-timepoint
        # sample): plot every filtered object instead of an empty track set.
        return store.get_object_rows(cols, scene=scene, spec=filter_spec, limit=DEFAULT_MAX_OBJECTS)
    return store.get_track_timeseries(ids, cols, scene=scene, spec=filter_spec)


def slider_bounds(lo: float, hi: float) -> dict:
    """Build well-defined RangeSlider bounds from a raw ``(min, max)`` range.

    Guarantees ``max > min`` (degenerate all-equal columns get a unit span) and
    a sensible step, so the slider is always interactive.
    """
    lo = float(lo)
    hi = float(hi)
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    step = span / 100.0 if span > 0 else 1.0
    return {"min": lo, "max": hi, "step": step, "value": [lo, hi]}


def _fmt_number(value: float | None) -> str:
    """Format a KPI number compactly (None -> em dash)."""
    if value is None:
        return "—"
    av = abs(value)
    if av != 0 and (av >= 1e5 or av < 1e-3):
        return f"{value:.3g}"
    if value == int(value):
        return f"{int(value):,}"
    return f"{value:,.3f}"


def kpi_cards_data(stats: dict, primary_y: str | None) -> list[dict]:
    """Build the KPI card descriptors from :meth:`TrackDataStore.summary_stats`.

    Returns a list of ``{"label", "value", "icon"}`` dicts the layout renders as
    cards: object/track/timepoint counts plus mean/median of the primary Y.
    """
    y_label = primary_y or "Y"
    return [
        {"label": "Objects", "value": f"{stats.get('n_objects', 0):,}", "icon": "tabler:circles"},
        {"label": "Tracks", "value": f"{stats.get('n_tracks', 0):,}", "icon": "tabler:route"},
        {"label": "Timepoints", "value": f"{stats.get('n_timepoints', 0):,}", "icon": "tabler:clock"},
        {"label": f"Mean {y_label}", "value": _fmt_number(stats.get("mean")), "icon": "tabler:chart-dots"},
        {"label": f"Median {y_label}", "value": _fmt_number(stats.get("median")), "icon": "tabler:chart-line"},
    ]


def plotted_track_count(df, fallback: int) -> int:
    """Count distinct tracks present in a chart DataFrame (pure).

    Uses the ``track_id`` column when present (the timeseries/trellis case);
    otherwise returns ``fallback`` (distribution/stacked-area frames carry no
    per-track column, so the caller's requested cap is the best estimate).
    """
    cols = getattr(df, "columns", [])
    if "track_id" in cols:
        return int(df["track_id"].nunique())
    return int(fallback)


def track_count_text(shown: int, total: int, explicit_selection: bool = False) -> str:
    """Build the "Showing N of M tracks" badge text (pure).

    ``shown`` is the number of tracks actually plotted, ``total`` the number of
    tracks in the scene. When fewer than all are shown and the user has not picked
    specific tracks, append a hint to raise "Max tracks to plot" or select tracks.
    ``explicit_selection`` flags that the count reflects a user track selection
    (so we don't nag them to raise the cap).
    """
    shown = max(int(shown), 0)
    total = max(int(total), 0)
    base = f"Showing {shown:,} of {total:,} tracks"
    if shown < total and not explicit_selection:
        return f"{base} — raise “Max tracks to plot” or pick specific tracks to see more"
    return base


def object_count_text(shown: int | None) -> str:
    """Build the chart badge text for a scene with no tracking results (pure).

    ``shown`` is the number of objects plotted, or ``None`` when the chart's frame
    is aggregated (histogram/box/stacked area) and has no per-object rows.
    """
    if shown is None:
        return "Showing objects (no tracking results)"
    shown = max(int(shown), 0)
    base = f"Showing {shown:,} objects (no tracking results)"
    if shown >= DEFAULT_MAX_OBJECTS:
        return f"{base} — capped at {DEFAULT_MAX_OBJECTS:,}; filter to narrow"
    return base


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


def table_column_defs(columns: list[str]) -> list[dict]:
    """Build dash-ag-grid ``columnDefs`` for the given columns (pure).

    Numeric-looking key columns get right alignment; everything is sortable and
    filterable (the grid applies its own type-aware filter UI).
    """
    numeric_like = {"timepoint", "object_id", "track_id", "parent_id", "confidence"}
    defs: list[dict] = []
    for col in columns:
        cdef: dict = {"field": col, "headerName": col, "sortable": True, "filter": True, "resizable": True}
        if col in numeric_like or col.startswith(("gpu_", "cp_")):
            cdef["type"] = "numericColumn"
        defs.append(cdef)
    return defs


def table_row_limit(track_ids: list[int] | None, tracked: bool = True) -> int:
    """Pick the data-table fetch limit for a track selection (pure).

    When the user has narrowed to a small set of tracks (<=
    :data:`TABLE_NARROW_TRACK_THRESHOLD`, e.g. an isolated single track), return a
    very large limit so EVERY timepoint row of those tracks is returned (a single
    track is bounded — a few hundred frames). With no / a broad selection, return
    :data:`TABLE_DEFAULT_LIMIT` and let ag-grid pagination page through the fetched
    rows. Fixes the bug where isolating a track truncated its timeseries at 500.

    A project with no tracking results (``tracked=False``) has no tracks to narrow
    to, and the table is its main view, so it fetches up to
    :data:`DEFAULT_MAX_OBJECTS` objects (the same cap the charts use).
    """
    if not tracked:
        return DEFAULT_MAX_OBJECTS
    n = len(track_ids or [])
    if 0 < n <= TABLE_NARROW_TRACK_THRESHOLD:
        return TABLE_NARROW_LIMIT
    return TABLE_DEFAULT_LIMIT


def parse_table_page_size(value: str | int | None) -> int:
    """Coerce the "Rows per page" control value to a positive page size (pure, F29).

    The control's values are strings (the numeric options plus an "All" mapped to
    :data:`TABLE_PAGE_SIZE_ALL`). Returns the parsed positive int, or
    :data:`TABLE_PAGE_SIZE` for a missing / blank / non-numeric / non-positive
    value so the grid always has a usable page size.
    """
    if value is None or value == "":
        return TABLE_PAGE_SIZE
    try:
        n = int(value)
    except (TypeError, ValueError):
        return TABLE_PAGE_SIZE
    return n if n > 0 else TABLE_PAGE_SIZE


def table_columns_for(store, primary_y: str | None, extra_y: tuple[str, ...] = (), tracked: bool = True) -> list[str]:
    """Pick the table's display columns: id/scene/time/track keys + selected Ys.

    ``track_id`` is left out for a scene with no tracking results (``tracked=False``),
    where it would be an empty column on every row.
    """
    keys = ["scene_key", "timepoint", "object_id", "track_id", "predicted_class"]
    if not tracked:
        keys.remove("track_id")
    base = [c for c in keys if c in store.all_columns()]
    ys = [c for c in (primary_y, *extra_y) if c and c not in base]
    return [*base, *ys]


def _dropdown_options(values: list[str], include_none: bool = False) -> list[dict]:
    opts = [{"label": "(none)", "value": NONE_OPTION}] if include_none else []
    opts.extend({"label": str(v), "value": str(v)} for v in values)
    return opts


def build_dash_app(store, cfg: DashboardConfig | None = None):  # noqa: PLR0915 - one cohesive layout/callback builder
    """Build the Dash application for ``store``.

    Imports Dash + DMC + iconify + ag-grid lazily so importing this module (and
    the pure helpers above) never requires those packages.
    """
    import dash_ag_grid as dag
    import dash_mantine_components as dmc
    from dash import ALL, MATCH, Dash, Input, Output, State, callback, clientside_callback, ctx, dcc, html, no_update
    from dash_iconify import DashIconify

    cfg = cfg or DashboardConfig()

    numeric_cols = store.numeric_feature_columns()
    categorical_cols = store.categorical_columns()
    all_cols = store.all_columns()
    scenes = store.scenes()
    has_predictions = "predicted_class" in categorical_cols
    has_confidence = "confidence" in store.all_columns()
    # F39/F40: the selectable classifier prediction runs (name + timestamp, newest
    # first). The first is the default PRIMARY run the store discovers; the active
    # selection comes from the store's resolved sources (which run drives
    # predicted_class / which extras are merged for comparison).
    classifier_opts = classifier_options(cfg.project_root)
    sources = getattr(store, "sources", None)
    active_primary = getattr(sources, "predictions_name", None)
    active_extras = [s.name for s in getattr(sources, "extra_predictions", ()) or ()]
    has_classifier_choice = len(classifier_opts) > 1 or bool(active_primary)
    default_color = "predicted_class" if has_predictions else None
    color_map = make_color_map(store.category_values(default_color)) if default_color else {}
    class_values = store.category_values("predicted_class") if has_predictions else []

    default_scene = scenes[0] if scenes else None
    # F4: default Y is the nuclear-volume column (matched by the gpu_volume_um3
    # substring, regardless of preprocessing suffix), falling back to the first
    # numeric column.
    default_primary_y = pick_default_y(numeric_cols)
    default_y = [default_primary_y] if default_primary_y else []
    # A scene with no tracking results (e.g. fixed single-timepoint samples with only
    # segmentation + features + classifications) opens on an object scatter and an
    # object table instead of per-track plots that would have nothing to draw. Judged
    # on the scene the viewer opens on, so a partly tracked project still fits it.
    tracked = bool(store.track_ids(default_scene))
    default_chart_type, default_x = default_chart_controls(all_cols, numeric_cols, default_primary_y, tracked)
    # F1: a "merged object" numeric filter is auto-offered when a merge-named
    # column exists; otherwise the generalized per-feature filters cover it.
    merge_col = find_merge_column(numeric_cols)
    # F3: categorical include-filters can target ANY low-cardinality string
    # column, not just predicted_class.
    cat_filter_cols = list(categorical_cols)
    presets_root = cfg.project_root or "."
    # F32: the timelapse interval (minutes/frame) seeds the in-dashboard control,
    # read from the project's persisted analysis param (else 1.0 = per-frame). The
    # X-units toggle scales the timepoint axis by it when set to Minutes.
    default_interval_min = read_frame_interval_min(cfg.project_root)
    tp_lo, tp_hi = store.column_range("timepoint") if "timepoint" in all_cols else (0.0, 0.0)
    tp_b = slider_bounds(tp_lo, tp_hi)
    tp_min = int(tp_lo)
    tp_max = int(tp_hi) if tp_hi > tp_lo else tp_min
    # F14: discriminator column for the median-volume outlier rule (the µm³ volume
    # column when present); the control is hidden when no volume column exists.
    volume_col = store.volume_column()
    # F17: 3D zone-selection bounds come from the per-track centroid ranges.
    # tracks_in_zone reuses get_track_centroids_3d, whose output axis columns are
    # named centroid_{x,y,z}; derive each axis' slider bounds from that frame so
    # the zone box spans the actual centroid extent.
    centroids_df = store.get_track_centroids_3d()
    zone_axes: dict[str, dict] = {}
    for axis in ("x", "y", "z"):
        acol = f"centroid_{axis}"
        cols = getattr(centroids_df, "columns", [])
        if acol in cols and len(centroids_df):
            series = centroids_df[acol].dropna()
            if len(series):
                zone_axes[axis] = slider_bounds(float(series.min()), float(series.max()))

    app = Dash(__name__, title="BFS Data Viewer")

    # ----------------------------------------------------------- navbar pieces
    # Wrap full control/header labels so long names are never truncated: normal
    # white-space + break-word, and explicitly clear any line clamp/ellipsis.
    _WRAP_STYLE = {
        "whiteSpace": "normal",
        "wordBreak": "break-word",
        "overflowWrap": "anywhere",
        "textOverflow": "clip",
        "overflow": "visible",
    }

    def _label(text: str):
        return dmc.Text(text, size="xs", fw=600, c="dimmed", tt="uppercase", style=_WRAP_STYLE)

    def _field(text: str, control):
        return dmc.Stack([_label(text), control], gap=4)

    def _section(title: str, children: list):
        return dmc.Stack(
            [dmc.Text(title, size="sm", fw=700, style=_WRAP_STYLE), dmc.Divider(), *children],
            gap="sm",
        )

    def _numeric_filter_rows(cols: list[str], values: dict[str, list[float]] | None = None) -> list:
        """Build one labelled RangeSlider row per numeric column (shared layout).

        Used both to seed the merge-named "merged object" filter at build time and
        by ``_manage_numeric_filters`` when the user adds a feature, so the seeded
        and the dynamically-added rows are identical pattern-matching components.
        REVIEW-MED3: ``values`` (a ``{col: [lo, hi]}`` map from a restored view
        config) sets each slider's initial value to the saved window (clamped to
        the column's bounds) so a loaded preset reproduces the same numeric filter.
        """
        values = values or {}
        rows = []
        for col in cols:
            b = slider_bounds(*store.column_range(col))
            saved = values.get(col)
            if isinstance(saved, (list, tuple)) and len(saved) == 2:
                lo = max(b["min"], min(float(saved[0]), b["max"]))
                hi = max(b["min"], min(float(saved[1]), b["max"]))
                value = [lo, hi] if lo <= hi else [hi, lo]
            else:
                value = b["value"]
            rows.append(
                dmc.Stack(
                    [
                        _label(col),
                        dmc.RangeSlider(
                            id={"type": "dv-numfilter", "col": col},
                            min=b["min"],
                            max=b["max"],
                            step=b["step"],
                            value=value,
                        ),
                    ],
                    gap=4,
                )
            )
        return rows

    data_section = _section(
        "Data",
        [
            _field(
                "Scene",
                dmc.Select(
                    id="dv-scene",
                    data=_dropdown_options(scenes),
                    value=default_scene,
                    searchable=True,
                    clearable=False,
                    placeholder="Scene",
                ),
            ),
            _field(
                "Max tracks to plot",
                dmc.NumberInput(
                    id="dv-max-tracks",
                    value=DEFAULT_MAX_TRACKS,
                    min=1,
                    step=25,
                    max=500,
                    clampBehavior="strict",
                    description="Cap on line traces / trellis facets — raise to see more tracks",
                ),
            ),
            _field(
                "Tracks",
                dmc.MultiSelect(
                    id="dv-tracks",
                    data=[],
                    value=[],
                    searchable=True,
                    clearable=True,
                    placeholder="All tracks — type a track id to find one",
                    description="Search any of the scene's tracks by id; pick one or more to isolate them",
                ),
            ),
            # F39: choose WHICH classifier run drives predicted_class / confidence.
            # The list is the project's prediction runs (name + timestamp, newest
            # first); changing it rebuilds the store source. Hidden when the project
            # has no predictions. The active run is surfaced below.
            html.Div(
                _field(
                    "Classifier",
                    dmc.Select(
                        id="dv-classifier",
                        data=classifier_opts,
                        value=active_primary,
                        searchable=True,
                        clearable=False,
                        placeholder="Prediction run",
                        description="Which classifier run drives predicted_class / confidence",
                    ),
                ),
                style={} if has_classifier_choice else {"display": "none"},
            ),
            # F40: compare classifiers side-by-side. Selecting additional runs merges
            # each as a per-run class column (class__<run>) so a panel's "Color by
            # classifier" can color/facet by a chosen run. Hidden when fewer than two
            # runs exist (nothing to compare against the primary).
            html.Div(
                _field(
                    "Compare classifiers",
                    dmc.MultiSelect(
                        id="dv-compare-classifiers",
                        data=classifier_opts,
                        value=active_extras,
                        searchable=True,
                        clearable=True,
                        placeholder="Add runs to compare",
                        description="Merge other runs for side-by-side per-panel coloring",
                    ),
                ),
                style={} if len(classifier_opts) > 1 else {"display": "none"},
            ),
            dmc.Text(
                active_classifier_text(active_primary, active_extras),
                id="dv-classifier-status",
                size="xs",
                c="dimmed",
                style=_WRAP_STYLE if has_classifier_choice else {"display": "none"},
            ),
        ],
    )

    chart_section = _section(
        "Chart",
        [
            # F23: a 10-item vertical SegmentedControl overflowed the narrow rail and
            # clipped the last options (scatter3d among them), so scatter3d was
            # effectively unselectable. A searchable Select shows every chart type
            # (and lets the user type to find one) regardless of rail width.
            _field(
                "Type",
                dmc.Select(
                    id="dv-chart-type",
                    data=[{"label": ct, "value": ct} for ct in CHART_TYPES],
                    value=default_chart_type,
                    searchable=True,
                    clearable=False,
                ),
            ),
            _field(
                "X axis",
                dmc.Select(
                    id="dv-x",
                    data=_dropdown_options(all_cols),
                    value=default_x,
                    searchable=True,
                    clearable=False,
                ),
            ),
            _field(
                "Y (features)",
                dmc.MultiSelect(
                    id="dv-y",
                    data=_dropdown_options(numeric_cols),
                    value=default_y,
                    searchable=True,
                    clearable=False,
                    placeholder="Pick one or more features",
                ),
            ),
            _field(
                "Color by",
                dmc.Select(
                    id="dv-color",
                    # track_id is numeric (not in categorical_cols) but is a valid
                    # discrete color-by — offer it like the Facet-by control does.
                    data=_dropdown_options(["track_id", *categorical_cols], include_none=True),
                    value=default_color or NONE_OPTION,
                    searchable=True,
                    clearable=False,
                ),
            ),
            _field(
                "Facet by",
                dmc.Select(
                    id="dv-facet",
                    data=_dropdown_options(["track_id", *categorical_cols], include_none=True),
                    value="track_id",
                    searchable=True,
                    clearable=False,
                ),
            ),
            _field(
                "Marker size",
                dmc.Slider(
                    id="dv-marker-size",
                    min=2,
                    max=20,
                    step=1,
                    value=6,
                    marks=[
                        {"value": 2, "label": "2"},
                        {"value": 6, "label": "6"},
                        {"value": 12, "label": "12"},
                        {"value": 20, "label": "20"},
                    ],
                ),
            ),
            # F13: fixed trellis column count. Panels keep a constant size; extra
            # facets extend the figure DOWNWARD and the right-pane scroll reveals
            # them (default 6 cols, ~8 rows per view).
            _field(
                "Trellis columns",
                dmc.NumberInput(
                    id="dv-trellis-cols",
                    value=ChartSpec().trellis_cols,
                    min=1,
                    max=12,
                    step=1,
                    clampBehavior="strict",
                    description="Fixed grid columns — panels keep their size; scroll for more rows",
                ),
            ),
            # F32: timelapse interval (min/frame) + X-units toggle. Seeded from the
            # project's persisted analysis param; switching X-units to Minutes scales
            # the timepoint axis by the interval (label "Time (min)") and reports fit
            # slopes in physical units (e.g. um^3/min).
            _field(
                "Timelapse interval (min/frame)",
                dmc.NumberInput(
                    id="dv-interval-min",
                    value=default_interval_min,
                    min=0.0,
                    step=0.1,
                    decimalScale=4,
                    description="Minutes per frame — used when X-units is Minutes or Hours",
                ),
            ),
            _field(
                "X units (timepoint)",
                dmc.SegmentedControl(
                    id="dv-x-units",
                    data=[
                        {"label": "Frames", "value": "frames"},
                        {"label": "Minutes", "value": "minutes"},
                        {"label": "Hours", "value": "hours"},
                    ],
                    value="frames",
                    fullWidth=True,
                    size="xs",
                ),
            ),
            # F6: 3D spatial selection — clicking a scatter3d point selects that
            # track; "Add neighbours" expands the selection to the K spatially
            # nearest tracks (KNN on per-track centroids) and cross-filters all
            # plots + pushes to napari.
            _field(
                "± N nearest neighbours",
                dmc.Group(
                    [
                        dmc.NumberInput(
                            id="dv-nn-k",
                            value=5,
                            min=1,
                            max=50,
                            step=1,
                            clampBehavior="strict",
                            style={"flex": 1},
                        ),
                        dmc.Button(
                            "Add",
                            id="dv-nn-add",
                            n_clicks=0,
                            size="sm",
                            variant="light",
                            leftSection=DashIconify(icon="tabler:affiliate"),
                        ),
                    ],
                    gap="xs",
                    wrap="nowrap",
                ),
            ),
            # F26/F17: 3D mode. "Trajectory" (the DEFAULT) plots one continuous path
            # per track — its centroids connected over timepoints — so a track's
            # spatial trajectory is visible (fetched in trajectory mode, with a
            # timepoint column, anim_timepoint=None). "Mean" plots one point per track
            # at its mean centroid (the spatial summary); "Time" plots per-object
            # centroids at the selected timepoint so the slider/Play animate through
            # time (single frame, anim_timepoint set).
            _field(
                "3D mode",
                dmc.SegmentedControl(
                    id="dv-3d-mode",
                    data=[
                        {"label": "Trajectory", "value": "trajectory"},
                        {"label": "Mean", "value": "mean"},
                        {"label": "Time", "value": "time"},
                    ],
                    value="trajectory",
                    fullWidth=True,
                ),
            ),
            # F17: 3D playback. In Time mode, a timepoint slider plus a Play toggle
            # (driving a dcc.Interval) steps the per-object centroids through time so
            # the spatial scatter animates; click-select + NN still work. These only
            # affect the scatter3d chart type.
            _field(
                "3D timepoint",
                dmc.Group(
                    [
                        dmc.Slider(
                            id="dv-3d-timepoint",
                            min=tp_min,
                            max=tp_max,
                            step=1,
                            value=tp_min,
                            style={"flex": 1},
                        ),
                        dmc.Switch(
                            id="dv-3d-play",
                            checked=False,
                            onLabel=DashIconify(icon="tabler:player-pause", width=14),
                            offLabel=DashIconify(icon="tabler:player-play", width=14),
                            size="md",
                            color="indigo",
                        ),
                    ],
                    gap="xs",
                    wrap="nowrap",
                ),
            ),
            # Show the centroids of the UNSELECTED tracks as grey, semi-transparent
            # context dots behind the colored selection (most useful in scatter3d
            # when filtered to a subset). Off by default; opacity from the slider.
            _field(
                "Unselected centroids (3D)",
                dmc.Stack(
                    [
                        dmc.Checkbox(
                            id="dv-3d-show-unselected",
                            checked=False,
                            label="Grey context dots",
                            size="xs",
                        ),
                        dmc.Slider(
                            id="dv-3d-unselected-opacity",
                            min=0.05,
                            max=1.0,
                            step=0.05,
                            value=0.3,
                            marks=[{"value": 0.3, "label": "0.3"}, {"value": 1.0, "label": "1"}],
                        ),
                    ],
                    gap=4,
                ),
            ),
            # F17: zone selection. Plotly 3D has no box/lasso, so x/y/z RangeSliders
            # define a 3D bounding box; tracks whose centroid falls inside it become
            # the selection (store.tracks_in_zone) and cross-filter every plot +
            # napari. Bounds come from the centroid ranges. All three sliders ALWAYS
            # exist (stable callback States); an axis with no centroid data is
            # rendered hidden (contributes an unbounded None/None to the zone).
            *(
                html.Div(
                    _field(
                        f"Zone {axis.upper()}",
                        dmc.RangeSlider(
                            id=f"dv-zone-{axis}",
                            min=zone_axes.get(axis, {}).get("min", 0.0),
                            max=zone_axes.get(axis, {}).get("max", 1.0),
                            step=zone_axes.get(axis, {}).get("step", 1.0),
                            value=zone_axes.get(axis, {}).get("value", [0.0, 1.0]),
                        ),
                    ),
                    style={} if axis in zone_axes else {"display": "none"},
                )
                for axis in ("x", "y", "z")
            ),
            dmc.Button(
                "Select zone",
                id="dv-zone-select",
                n_clicks=0,
                size="sm",
                variant="light",
                leftSection=DashIconify(icon="tabler:box"),
                fullWidth=True,
                style={} if zone_axes else {"display": "none"},
            ),
        ],
    )

    # The class and confidence controls always exist (so their ids are stable
    # callback Inputs), but are hidden when the project lacks predictions /
    # confidence. Hidden empty values map to "no filter" in build_filter_spec.
    class_field = _field(
        "Class",
        dmc.MultiSelect(
            id="dv-class-filter",
            data=_dropdown_options(class_values),
            value=[],
            searchable=True,
            clearable=True,
            placeholder="All classes",
        ),
    )
    conf_field = _field(
        "Confidence",
        dmc.RangeSlider(id="dv-conf-filter", min=0.0, max=1.0, step=0.01, value=[0.0, 1.0]),
    )
    filter_children: list = [
        html.Div(class_field, style={} if has_predictions else {"display": "none"}),
        _field(
            "Timepoint",
            dmc.RangeSlider(
                id="dv-tp-filter",
                min=tp_b["min"],
                max=tp_b["max"],
                step=tp_b["step"],
                value=tp_b["value"],
            ),
        ),
        _field(
            "Add numeric filter",
            dmc.Select(
                id="dv-add-numfilter",
                data=_dropdown_options(numeric_cols),
                value=None,
                searchable=True,
                clearable=True,
                placeholder="Pick a feature to filter",
            ),
        ),
        # F1: the "merged object" filter is auto-seeded as a numeric range filter
        # for the merge-named column when present (otherwise the generalized
        # per-feature numeric filters above cover it). Other numeric filters are
        # appended by _manage_numeric_filters.
        dmc.Stack(
            id="dv-numfilter-container", gap="sm", children=_numeric_filter_rows([merge_col] if merge_col else [])
        ),
        # F1/F3: a generalized categorical include-filter on ANY low-cardinality
        # string column (not just predicted_class). Picking a column shows a
        # MultiSelect of its distinct values; an empty selection = no filter.
        # The merge-named numeric filter (F1 "merged object") is pre-offered in
        # the numeric list above when present.
        _field(
            "Category filter column",
            dmc.Select(
                id="dv-cat-filter-col",
                data=_dropdown_options(cat_filter_cols, include_none=True),
                value=NONE_OPTION,
                searchable=True,
                clearable=False,
                placeholder="Pick a category column to filter",
            ),
        ),
        dmc.MultiSelect(
            id="dv-cat-filter-vals",
            data=[],
            value=[],
            searchable=True,
            clearable=True,
            placeholder="All values",
            style={} if cat_filter_cols else {"display": "none"},
        ),
        html.Div(conf_field, style={} if has_confidence else {"display": "none"}),
        # F14/F15/F16: QC / outlier filtering. The outlier rule flags objects whose
        # volume is an outlier vs the median volume (N x median); the min-track-length
        # slider drops short tracks; the QC mode toggles between EXCLUDING the flagged
        # rows and showing ONLY them. The outlier controls are hidden when no volume
        # column exists (the rule has nothing to discriminate on).
        dmc.Divider(label="Quality control", labelPosition="center"),
        html.Div(
            _field(
                "Outlier rule (× median volume)",
                dmc.Slider(
                    id="dv-outlier-factor",
                    min=1.5,
                    max=10.0,
                    step=0.1,
                    value=2.5,
                    marks=[
                        {"value": 1.5, "label": "1.5"},
                        {"value": 2.5, "label": "2.5"},
                        {"value": 5.0, "label": "5"},
                        {"value": 10.0, "label": "10"},
                    ],
                ),
            ),
            style={} if volume_col else {"display": "none"},
        ),
        html.Div(
            _field(
                "Outlier direction",
                dmc.SegmentedControl(
                    id="dv-outlier-direction",
                    data=[
                        {"label": "Above", "value": "above"},
                        {"label": "Below", "value": "below"},
                        {"label": "Both", "value": "both"},
                    ],
                    value="above",
                    fullWidth=True,
                    size="xs",
                ),
            ),
            style={} if volume_col else {"display": "none"},
        ),
        _field(
            "Min track length",
            dmc.Slider(
                id="dv-min-track-length",
                min=1,
                max=max(2, tp_max - tp_min + 1),
                step=1,
                value=1,
                marks=[{"value": 1, "label": "1"}],
            ),
        ),
        _field(
            "QC mode",
            dmc.SegmentedControl(
                id="dv-qc-mode",
                data=[
                    {"label": "Exclude", "value": "exclude"},
                    {"label": "Show only", "value": "show_only"},
                ],
                # F48: default to "Show only" on open (isolate the flagged rows).
                value="show_only",
                fullWidth=True,
                size="xs",
            ),
        ),
        dmc.Button(
            "Export outliers (CSV)",
            id="dv-export-outliers-btn",
            n_clicks=0,
            variant="light",
            color="orange",
            leftSection=DashIconify(icon="tabler:alert-triangle"),
            fullWidth=True,
        ),
        dmc.Text(id="dv-export-outliers-status", size="xs", c="dimmed"),
        dmc.Button(
            "Reset filters",
            id="dv-reset-filters",
            variant="light",
            color="gray",
            leftSection=DashIconify(icon="tabler:filter-off"),
            fullWidth=True,
        ),
    ]
    filters_section = _section("Filters", filter_children)

    actions_section = _section(
        "Actions",
        [
            dmc.Button(
                "Visualize in napari",
                id="dv-napari-btn",
                n_clicks=0,
                leftSection=DashIconify(icon="tabler:eye"),
                fullWidth=True,
            ),
            # F11: export the current chart. HTML always works; PNG/SVG need the
            # optional kaleido backend and degrade with a clear status message.
            # Every export writes into <project_root>/visualizations/exports/ AND
            # triggers a browser download; the status line reports the written path.
            dmc.Group(
                [
                    dmc.Button(
                        "HTML",
                        id="dv-export-btn",
                        n_clicks=0,
                        variant="default",
                        leftSection=DashIconify(icon="tabler:file-code"),
                        style={"flex": 1},
                    ),
                    dmc.Button(
                        "PNG",
                        id="dv-export-png-btn",
                        n_clicks=0,
                        variant="default",
                        leftSection=DashIconify(icon="tabler:photo"),
                        style={"flex": 1},
                    ),
                    dmc.Button(
                        "SVG",
                        id="dv-export-svg-btn",
                        n_clicks=0,
                        variant="default",
                        leftSection=DashIconify(icon="tabler:vector"),
                        style={"flex": 1},
                    ),
                ],
                grow=True,
                gap="xs",
            ),
            dmc.Text(id="dv-export-status", size="xs", c="dimmed"),
            # F72: MP4 playback rate. Default a SLOW rate so per-track movies don't
            # race past in presentations; the user can bump it up to MP4_FPS_MAX.
            dmc.Group(
                [
                    dmc.Button(
                        "Export MP4 (selected track)",
                        id="dv-mp4-btn",
                        n_clicks=0,
                        variant="default",
                        leftSection=DashIconify(icon="tabler:movie"),
                        style={"flex": 1},
                    ),
                    dmc.NumberInput(
                        id="dv-mp4-fps",
                        label="FPS",
                        value=MP4_FPS_DEFAULT,
                        min=MP4_FPS_MIN,
                        max=MP4_FPS_MAX,
                        step=1,
                        size="xs",
                        style={"width": 80},
                    ),
                ],
                gap="xs",
                align="flex-end",
                wrap="nowrap",
            ),
            dmc.Text(id="dv-mp4-status", size="xs", c="dimmed"),
        ],
    )

    # F12/F24/F69: top-bar preset control. The two pairs are intentionally distinct:
    #  - Save preset / Load preset = NAMED presets persisted IN the project (picked
    #    by name) at presets_store_path(project_root).
    #  - Export to file / Import from file = a SINGLE shareable .json under
    #    exports_dir(project_root) to hand to a collaborator.
    # Each captures/restores the FULL view: per-panel config (type, x, y, color_by,
    # x_bin, y_bin, classifier) + layout + filters. The reserved DEFAULT_PRESET_NAME
    # (F30) is hidden from the user-facing preset list.
    preset_names = [n for n in sorted(load_presets(presets_root).keys()) if n != DEFAULT_PRESET_NAME]
    _presets_file = str(presets_store_path(presets_root or "."))
    _exports_folder = str(exports_dir(presets_root or "."))
    preset_control = dmc.Stack(
        [
            dmc.Group(
                [
                    dmc.Select(
                        id="dv-preset-select",
                        data=_dropdown_options(preset_names),
                        value=None,
                        placeholder="Presets",
                        searchable=True,
                        clearable=True,
                        size="xs",
                        style={"width": 180},
                    ),
                    dmc.TextInput(id="dv-preset-name", placeholder="Name", size="xs", style={"width": 120}),
                    dmc.Tooltip(
                        dmc.Button("Save preset", id="dv-preset-save", size="xs", variant="light"),
                        label=f"Named, in-project preset → {_presets_file}",
                        withArrow=True,
                    ),
                    dmc.Tooltip(
                        dmc.Button("Load preset", id="dv-preset-load", size="xs", variant="light"),
                        label="Restore a named in-project preset (panels + axes/color/binning + filters)",
                        withArrow=True,
                    ),
                    dmc.Button("Delete", id="dv-preset-delete", size="xs", variant="light", color="red"),
                    # F30: store the CURRENT view (panels + layout + filters) as the
                    # DEFAULT, auto-loaded on the next launch so the layout isn't
                    # rebuilt each session.
                    dmc.Button(
                        "Set as default",
                        id="dv-set-default",
                        size="xs",
                        variant="light",
                        color="teal",
                        leftSection=DashIconify(icon="tabler:star", width=12),
                    ),
                    # F24/F69: share a configured view as a standalone file. Export
                    # writes the selected preset's full config (per-panel config +
                    # layout + filters) as JSON under exports_dir; Import reads such a
                    # file back so a collaborator sees the exact same view.
                    dmc.Tooltip(
                        dmc.Button(
                            "Export to file",
                            id="dv-preset-export",
                            size="xs",
                            variant="subtle",
                            leftSection=DashIconify(icon="tabler:download", width=12),
                        ),
                        label=f"Shareable .json → {_exports_folder}",
                        withArrow=True,
                    ),
                    dcc.Upload(
                        id="dv-preset-import",
                        children=dmc.Tooltip(
                            dmc.Button(
                                "Import from file",
                                size="xs",
                                variant="subtle",
                                leftSection=DashIconify(icon="tabler:upload", width=12),
                            ),
                            label="Load a shared .json view config from a collaborator",
                            withArrow=True,
                        ),
                    ),
                ],
                gap="xs",
                wrap="nowrap",
            ),
            # F69: surface exactly where each kind of file is written so the user
            # knows where named presets vs. shareable exports live.
            dmc.Text(
                f"Presets saved in {_presets_file} · Exports written to {_exports_folder}",
                id="dv-preset-paths",
                size="xs",
                c="dimmed",
            ),
        ],
        gap=4,
    )

    # Rail width control: the SegmentedControl (Narrow/Wide/Wider) gives quick
    # PRESET widths, and F70 adds a thin drag handle on the rail's RIGHT EDGE for
    # continuous resize. Both feed one px store (``dv-navbar-px``) that the
    # server-side ``_toggle_navbar`` callback maps to the AppShell navbar width
    # (single owner of dv-appshell.navbar — Dash forbids two writers).
    width_control = _field(
        "Rail width",
        dmc.SegmentedControl(
            id="dv-navbar-width",
            data=[
                {"label": "Narrow", "value": "narrow"},
                {"label": "Wide", "value": "wide"},
                {"label": "Wider", "value": "wider"},
            ],
            value="wide",
            fullWidth=True,
            size="xs",
        ),
    )

    # F70: a thin draggable handle pinned to the navbar's right edge. The clientside
    # drag callback (below) updates the AppShell navbar CSS var live while dragging
    # (clamped NAVBAR_MIN_PX..NAVBAR_MAX_PX) and writes the final px into
    # dv-navbar-px on release so the server reconciles dv-appshell.navbar.
    rail_resizer = html.Div(
        id="dv-rail-resizer",
        title="Drag to resize the rail",
        style={
            "position": "absolute",
            "top": 0,
            "right": 0,
            "width": "6px",
            "height": "100%",
            "cursor": "col-resize",
            "zIndex": 200,
            # A faint hairline so the handle is discoverable without dominating.
            "background": "linear-gradient(to right, transparent, var(--mantine-color-default-border))",
        },
    )

    navbar = dmc.AppShellNavbar(
        id="dv-navbar",
        p="md",
        # F73: do NOT override the navbar's position. Mantine's AppShell gives the
        # navbar ``position: fixed`` so it sits BESIDE the main area (which gets a
        # matching padding-left). Forcing ``position: relative`` here (a v7 attempt
        # to anchor the rail-resizer handle) put the navbar back into normal flow, so
        # it STACKED above <main> and shoved the whole plot area ~one viewport down,
        # leaving a tall empty band. ``position: fixed`` is itself a valid containing
        # block for the absolutely-positioned resizer, so the handle still pins to
        # the navbar's right edge without the override.
        children=dmc.Stack(
            [
                width_control,
                # Scrollable section grows to fill the rail so all filter rows are
                # reachable by scrolling instead of being clipped.
                dmc.ScrollArea(
                    dmc.Stack(
                        [data_section, chart_section, filters_section, actions_section],
                        gap="lg",
                    ),
                    type="hover",
                    style={"flex": "1 1 auto", "minHeight": 0},
                ),
                rail_resizer,
                # F70: px width store fed by the SegmentedControl (preset) and the
                # drag handle; the single Input the server _toggle_navbar reconciles.
                dcc.Store(id="dv-navbar-px", data=NAVBAR_WIDTHS["wide"]),
            ],
            gap="sm",
            style={"height": "100%", "overflowY": "auto"},
        ),
    )

    theme_toggle = dmc.Switch(
        id="dv-color-scheme-toggle",
        checked=True,
        onLabel=DashIconify(icon="radix-icons:moon", width=14),
        offLabel=DashIconify(icon="radix-icons:sun", width=14),
        size="md",
        color="indigo",
        persistence=True,
    )

    header = dmc.AppShellHeader(
        dmc.Group(
            [
                dmc.Group(
                    [
                        dmc.Burger(id="dv-burger", size="sm", opened=True),
                        DashIconify(icon="tabler:chart-histogram", width=26, color="var(--mantine-color-indigo-4)"),
                        dmc.Stack(
                            [
                                dmc.Title("BFS Data Viewer", order=4, m=0),
                                dmc.Text("Interactive track analysis", size="xs", c="dimmed"),
                            ],
                            gap=0,
                        ),
                    ],
                    gap="sm",
                ),
                dmc.Group(
                    [
                        preset_control,
                        dmc.Badge(
                            "● live",
                            id="dv-status",
                            color="teal",
                            variant="light",
                        ),
                        theme_toggle,
                    ],
                    gap="md",
                ),
            ],
            justify="space-between",
            h="100%",
            px="md",
        ),
    )

    import dash_dynamic_grid_layout as dgl

    kpi_grid = dmc.SimpleGrid(id="dv-kpis", cols={"base": 2, "sm": 3, "lg": 5}, spacing="md")

    # F18/F25: every panel's Graph uses scrollZoom (mouse wheel zooms 2D plots; 3D
    # already does) and a non-logo modebar. ``responsive`` lets the figure fill its
    # (resizable) panel; the lineage figure overrides this (it self-sizes by node
    # count and lives in a scroll box).
    _PANEL_GRAPH_CONFIG = {"displaylogo": False, "responsive": True, "scrollZoom": True}

    # F35: EVERY panel lives in ONE unified ``dv-grid`` so any panel — the lineage
    # included — can be dragged/resized anywhere. The two PRIMARY panels keep the
    # singleton graph ids the rest of the app's callbacks bind to: the editable main
    # chart (``dv-chart``: fit overlay, click-isolate, export, napari send,
    # right-click metadata) and the lineage dendrogram (``dv-lineage``: F21 selection
    # driver). Palette-added panels are EXTRA, read-only views with pattern-matching
    # graph ids. ``"chart"`` / ``"lineage"`` are the two reserved primary panel ids.
    PRIMARY_CHART_PANEL = PRIMARY_CHART_PANEL_ID
    PRIMARY_LINEAGE_PANEL = PRIMARY_LINEAGE_PANEL_ID

    def _maximize_control(panel_id: str):
        """A per-panel maximize toggle button (F38).

        The pattern-matching id ``{"type": "dv-maximize", "panel": id}`` lets one
        callback flip the ``dv-maximized`` store for ANY panel. ``className`` marks
        it ``dv-no-drag`` so clicking it doesn't start a grid drag.
        """
        return dmc.ActionIcon(
            DashIconify(icon="tabler:maximize", width=14),
            id={"type": "dv-maximize", "panel": panel_id},
            n_clicks=0,
            size="sm",
            variant="subtle",
            color="gray",
            className="dv-no-drag",
        )

    # F40: the build-time "Color by classifier" options (the default sentinel plus
    # the primary + compared runs). Per-panel controls seed from this; the option
    # list is refreshed live when the compare selection changes.
    _panel_clf_opts = panel_classifier_options(active_primary, active_extras)
    _has_clf_compare = len(_panel_clf_opts) > 1

    def _panel_classifier_control(panel_id: str, value: str | None = None):
        """A per-panel "Color by classifier" Select (F40/F69).

        Lets a panel be colored/faceted by a CHOSEN classifier run's class column
        (overriding the shared Color-by) so two trellis panels can compare two
        runs. The pattern-matching id ``{"type": "dv-panel-classifier", "panel":
        id}`` keeps it a stable callback Input for any panel (the primary chart
        uses ``panel == PRIMARY_CHART_PANEL_ID``). Hidden when no comparison runs
        exist (nothing to override with); ``className`` marks it ``dv-no-drag`` so
        interacting with it never starts a grid drag. F69: ``value`` seeds the
        Select from the panel model's stored ``classifier`` so a loaded/shared view
        rebuilds the widget with each panel's saved classifier override (the grid
        is rebuilt from ``dv-panels`` on load, so seeding at construction restores
        it without a separate callback). Falls back to the default sentinel.
        """
        style: dict[str, object] = {"width": 150} if _has_clf_compare else {"display": "none"}
        return dmc.Select(
            id={"type": "dv-panel-classifier", "panel": panel_id},
            data=_panel_clf_opts,
            value=value or PANEL_CLASSIFIER_DEFAULT,
            clearable=False,
            size="xs",
            className="dv-no-drag",
            style=style,
        )

    def _primary_chart_body(classifier: str | None = None):
        return dmc.Stack(
            [
                dmc.Group(
                    [
                        dmc.Text("Main chart", fw=600, size="sm"),
                        dmc.Group(
                            [
                                dmc.Badge(
                                    id="dv-track-count",
                                    children="Showing 0 of 0 tracks",
                                    color="indigo",
                                    variant="light",
                                    leftSection=DashIconify(icon="tabler:route", width=12),
                                ),
                                _panel_classifier_control(PRIMARY_CHART_PANEL, classifier),
                                _maximize_control(PRIMARY_CHART_PANEL),
                            ],
                            gap="xs",
                        ),
                    ],
                    justify="space-between",
                    px="xs",
                ),
                # F63: the graph FILLS its grid cell — height/width 100% +
                # responsive (config) — so the figure autosizes to the cell instead
                # of leaving grey bars. The container is full-height (flex 1 1 auto)
                # and the figure (line/scatter/etc.) carries no fixed pixel height,
                # so it stretches to the cell.
                html.Div(
                    dcc.Graph(
                        id="dv-chart",
                        style={"height": "100%", "width": "100%", "minHeight": 320},
                        config=_PANEL_GRAPH_CONFIG,
                    ),
                    style={"flex": "1 1 auto", "minHeight": 0, "height": "100%", "overflow": "auto"},
                ),
            ],
            gap=4,
            style={"height": "100%"},
        )

    def _primary_lineage_body():
        # F20: the dendrogram self-sizes by node count, so its Graph is NOT
        # responsive (else it would shrink the sized figure) and lives in a
        # both-axes scroll box.
        return dmc.Stack(
            [
                dmc.Group(
                    [
                        dmc.Text("Lineage", fw=600, size="sm"),
                        dmc.Group(
                            [
                                # What a lineage click selects: the clicked track with
                                # its parent + daughters (default), or its whole tree.
                                dmc.SegmentedControl(
                                    id="dv-lineage-view",
                                    data=list(LINEAGE_VIEW_OPTIONS),
                                    value=LINEAGE_VIEW_PARENT_DAUGHTERS,
                                    size="xs",
                                ),
                                # F37: re-fit the lineage view to the current filtered
                                # tracks' subtrees (or the full tree when unfiltered).
                                # Mouse-wheel scrollZoom is enabled on the graph below.
                                dmc.Button(
                                    "Reset zoom",
                                    id="dv-lineage-reset",
                                    n_clicks=0,
                                    size="xs",
                                    variant="subtle",
                                    color="gray",
                                    leftSection=DashIconify(icon="tabler:zoom-reset"),
                                ),
                                dmc.Button(
                                    "Clear lineage",
                                    id="dv-lineage-clear",
                                    n_clicks=0,
                                    size="xs",
                                    variant="subtle",
                                    color="gray",
                                    leftSection=DashIconify(icon="tabler:circle-x"),
                                ),
                                # Export tracking-QC anomalies (continuation-relabel
                                # chains + volume-conservation violations) + the LLM-grade
                                # per-instance diagnostics + a labeled lineage SVG for the
                                # current scene to <project>/lineage_qc/ (JSON+MD+CSV+SVG).
                                dmc.Button(
                                    "Export QC",
                                    id="dv-lineage-qc-export-btn",
                                    n_clicks=0,
                                    size="xs",
                                    variant="subtle",
                                    color="gray",
                                    leftSection=DashIconify(icon="tabler:file-export"),
                                ),
                                # Opt-in true voxel IoU (loads consecutive *_tracked.tif
                                # masks). Off = the fast proxy IoU (no mask I/O).
                                dmc.Switch(
                                    id="dv-lineage-qc-trueiou",
                                    checked=False,
                                    label="True IoU",
                                    size="xs",
                                    color="gray",
                                ),
                                _maximize_control(PRIMARY_LINEAGE_PANEL),
                            ],
                            gap="xs",
                        ),
                    ],
                    justify="space-between",
                    px="xs",
                ),
                # F63: the dendrogram keeps its fixed self-sized figure (responsive
                # False) and scrolls inside its container, but the container FILLS
                # the cell (full width/height, flex 1 1 auto) so there is no
                # surrounding grey — the scroll box stretches to the cell.
                html.Div(
                    dcc.Graph(
                        id="dv-lineage",
                        style={"width": "100%", "height": "100%"},
                        # F20/F64: the UNFOCUSED tree is self-sized (the figure carries
                        # its own width/height) so a dense 2000+ track tree keeps its
                        # per-track spacing and SCROLLS in the box; a FOCUSED subtree is
                        # autosized to FIT the box (fig autosize) so it fills/centers.
                        # responsive True lets the autosized focus view track the cell;
                        # displayModeBar True keeps the pan/zoom/autoscale buttons (the
                        # explicit width/height of the unfocused figure overrides
                        # autosize, so responsive doesn't compress the dense tree).
                        config={
                            "displaylogo": False,
                            "responsive": True,
                            "scrollZoom": True,
                            "displayModeBar": True,
                        },
                    ),
                    style={"flex": "1 1 auto", "minHeight": 0, "height": "100%", "overflow": "auto"},
                ),
                dmc.Text(id="dv-lineage-qc-status", size="xs", c="dimmed", px="xs"),
            ],
            gap=4,
            style={"height": "100%"},
        )

    def _table_panel_body(panel_id: str):
        """Body for a palette-added TABLE panel: a header + the filtered-objects grid (F46).

        F46: the data table is an ADDABLE panel (not an always-on bottom card). It
        binds the SAME shared filters as every other panel and carries its own
        rows-per-page control. The AgGrid's pattern-matching id
        ``{"type": "dv-panel-table", "panel": id}`` lets one callback fill every
        table panel from the shared filter state; the rows-per-page Select id
        ``{"type": "dv-panel-table-page", "panel": id}`` drives its pagination.
        V5-REVIEW-MED3: an "Export CSV" button (id
        ``{"type": "dv-panel-table-export", "panel": id}``) restores the table's CSV
        export — a clientside callback flips the matching grid's ``exportDataAsCsv``
        so it downloads using the grid's ``csvExportParams``.
        """
        return dmc.Stack(
            [
                dmc.Group(
                    [
                        dmc.Text("Filtered objects", fw=600, size="sm"),
                        dmc.Group(
                            [
                                _field(
                                    "Rows per page",
                                    dmc.Select(
                                        id={"type": "dv-panel-table-page", "panel": panel_id},
                                        data=[
                                            *({"label": str(n), "value": str(n)} for n in TABLE_PAGE_SIZE_OPTIONS),
                                            {"label": "All", "value": str(TABLE_PAGE_SIZE_ALL)},
                                        ],
                                        value=str(TABLE_PAGE_SIZE),
                                        clearable=False,
                                        size="xs",
                                        className="dv-no-drag",
                                        style={"width": 110},
                                    ),
                                ),
                                dmc.Button(
                                    "Export CSV",
                                    id={"type": "dv-panel-table-export", "panel": panel_id},
                                    n_clicks=0,
                                    size="xs",
                                    variant="light",
                                    className="dv-no-drag",
                                    leftSection=DashIconify(icon="tabler:file-download"),
                                ),
                                _maximize_control(panel_id),
                            ],
                            gap="xs",
                        ),
                    ],
                    justify="space-between",
                    px="xs",
                ),
                html.Div(
                    dag.AgGrid(
                        id={"type": "dv-panel-table", "panel": panel_id},
                        className="ag-theme-quartz-dark dv-no-drag",
                        columnDefs=[],
                        rowData=[],
                        defaultColDef={"filter": True, "sortable": True, "resizable": True},
                        columnSize="sizeToFit",
                        dashGridOptions={
                            "pagination": True,
                            "paginationPageSize": TABLE_PAGE_SIZE,
                            "animateRows": False,
                        },
                        csvExportParams={"fileName": "bfs_data_viewer.csv"},
                        style={"height": "100%", "width": "100%", "minHeight": 200},
                    ),
                    # F63: the grid fills the cell (full width/height) so the table
                    # panel has no surrounding grey; it scrolls inside the cell.
                    style={"flex": "1 1 auto", "minHeight": 0, "height": "100%", "overflow": "auto"},
                ),
            ],
            gap=4,
            style={"height": "100%"},
        )

    def _extra_panel_body(panel_id: str, ptype: str, classifier: str | None = None):
        """Body for a palette-added EXTRA panel: a header + a read-only Graph (or a table).

        The Graph's pattern-matching id ``{"type": "dv-panel-graph", "panel": id}``
        lets one callback render every extra panel from the shared filter state.
        REVIEW-LOW5: a ``lineage`` extra panel uses ``responsive=False`` (like the
        primary lineage graph) so its fixed-size dendrogram is not compressed to
        the container; every other extra type stays responsive to fill its panel.
        F46: a ``table`` panel renders the filtered-objects AgGrid instead of a
        Graph (:func:`_table_panel_body`). F38: a per-panel maximize control sits in
        the header.
        """
        if ptype == "table":
            return _table_panel_body(panel_id)
        if ptype == "lineage":
            graph_config = {"displaylogo": False, "responsive": False, "scrollZoom": True}
        else:
            graph_config = _PANEL_GRAPH_CONFIG
        return dmc.Stack(
            [
                dmc.Group(
                    [
                        dmc.Text(ptype, fw=600, size="sm", tt="capitalize"),
                        dmc.Group(
                            [
                                dmc.Badge(ptype, color="grape", variant="light", size="sm"),
                                # F40: a lineage panel has no color-by, so it gets no
                                # per-panel classifier control; every other type does.
                                *([] if ptype == "lineage" else [_panel_classifier_control(panel_id, classifier)]),
                                _maximize_control(panel_id),
                            ],
                            gap="xs",
                        ),
                    ],
                    justify="space-between",
                    px="xs",
                ),
                # F63: the panel graph FILLS its grid cell — height/width 100% +
                # responsive (config, except the fixed-size lineage) — so the figure
                # autosizes to the cell instead of leaving grey bars. The container
                # is full-height (flex 1 1 auto) so the graph stretches to the cell;
                # the F61 min-height is a floor (axis-title room), not a ceiling.
                html.Div(
                    dcc.Graph(
                        id={"type": "dv-panel-graph", "panel": panel_id},
                        # F61: a min-height so the X-axis title (automargin) isn't
                        # clipped in the small multi-panel grid.
                        style={"height": "100%", "width": "100%", "minHeight": PANEL_GRAPH_MIN_HEIGHT},
                        config=graph_config,
                    ),
                    style={"flex": "1 1 auto", "minHeight": 0, "height": "100%", "overflow": "auto"},
                ),
            ],
            gap=4,
            style={"height": "100%"},
        )

    def _panel_wrapper(panel: dict):
        """Build the DraggableWrapper for ANY panel in the unified grid (F35).

        Dispatches on the stable panel id: the two PRIMARY ids render their
        singleton-graph bodies (``dv-chart`` / ``dv-lineage``); every other id is a
        read-only EXTRA panel. Keeping ONE wrapper builder for every panel is what
        lets the lineage (or any panel) be dragged/resized anywhere in the single
        grid.
        """
        pid = str(panel["id"])
        # F69: seed the per-panel classifier Select from the panel model so a loaded
        # view (which rebuilds the grid from dv-panels) restores each panel's saved
        # "Color by classifier" choice at construction.
        clf = panel.get("classifier") or PANEL_CLASSIFIER_DEFAULT
        if pid == PRIMARY_CHART_PANEL:
            body = _primary_chart_body(clf)
        elif pid == PRIMARY_LINEAGE_PANEL:
            body = _primary_lineage_body()
        else:
            body = _extra_panel_body(pid, str(panel.get("type", "line")), clf)
        return dgl.DraggableWrapper(
            id=pid,
            children=dmc.Card(body, withBorder=True, radius="md", p="xs", style={"height": "100%"}),
            handleText="Drag",
        )

    # F35: the default unified panel set (the two primaries) + their geometry. The
    # F30 bootstrap ADDS the extra palette panels on top of these.
    _default_panels = default_unified_panels()
    # Seed the mount itemLayout with the SAME even tile the callbacks produce so the
    # very first paint already spans 12 rows and fills the card (mount == _render_grid
    # == "Even split" geometry — no compressed-then-jump).
    _default_layout = even_tile_layout([p["id"] for p in _default_panels])

    # F36: a clean TOP toolbar — an "Add ▾" menu (one item per plot type) instead of
    # opening with every panel option expanded. Clicking an item ADDS an extra panel
    # of that type to the unified grid. ``chart``/``lineage`` are the primary
    # singletons (already present), so the menu offers the read-only EXTRA types.
    toolbar = dmc.Group(
        [
            dmc.Menu(
                [
                    dmc.MenuTarget(
                        dmc.Button(
                            "Add panel",
                            id="dv-add-menu-target",
                            size="xs",
                            variant="light",
                            leftSection=DashIconify(icon="tabler:plus", width=14),
                            rightSection=DashIconify(icon="tabler:chevron-down", width=14),
                        )
                    ),
                    dmc.MenuDropdown(
                        [
                            dmc.MenuItem(
                                ptype,
                                id={"type": "dv-palette-add", "ptype": ptype},
                                n_clicks=0,
                                leftSection=DashIconify(icon="tabler:chart-dots", width=14),
                            )
                            for ptype in PANEL_TYPES
                        ]
                    ),
                ],
                trigger="click",
                position="bottom-start",
            ),
            # F64: equally tile ALL currently-configured panels (maximize per-panel
            # area). The callback sets the grid's itemLayout (and currentLayout) to
            # even_tile_layout(current panel ids).
            dmc.Button(
                "Even split",
                id="dv-even-split",
                n_clicks=0,
                size="xs",
                variant="light",
                color="indigo",
                leftSection=DashIconify(icon="tabler:layout-grid", width=14),
            ),
            dmc.Text("Drag a panel's handle to move it; use a corner to resize.", size="xs", c="dimmed"),
            # F38: shown only while a panel is maximized — a clear "Restore layout"
            # (✕) control that clears dv-maximized back to the configured grid view.
            dmc.Button(
                "Restore layout",
                id="dv-maximize-close",
                n_clicks=0,
                size="xs",
                variant="filled",
                color="indigo",
                leftSection=DashIconify(icon="tabler:minimize", width=14),
                style={"display": "none"},
            ),
        ],
        gap="sm",
        px="xs",
        justify="space-between",
    )

    # F35: ONE unified grid holding every panel (primaries + extras), rebuilt from
    # dv-panels by _render_grid. The singleton dv-chart / dv-lineage graphs survive
    # the rebuild because the chart/lineage figure callbacks re-fire on the
    # dv-panels change (so a panel add/move/remove never blanks them). The grid's
    # own remove button drops a panel; removing a primary is instead via its Clear
    # control, so the remove callback ignores primary ids.
    def _build_grid(panels: list[dict], item_layout: list[dict]):
        """Construct the unified DashGridLayout for ``panels`` at ``item_layout``.

        The grid is a PERSISTENT component (id ``dv-grid``): the render callback
        updates its ``items``/``itemLayout`` props in place rather than remounting it.
        That keeps add/remove/maximize cheap — only the changed panel re-renders — and,
        critically, every layout uses a constant 12-column grid (``cols`` below) so an
        even-tile / maximize geometry is applied in BOTH x and y without the wrapping
        that a responsive (10/6/4-col) grid caused. (A previous keyed-wrapper REMOUNT
        approach blanked every plot for seconds on each add; the 12-col pin was the
        real even-split fix, so the remount is gone.)
        """
        return dgl.DashGridLayout(
            id="dv-grid",
            items=[_panel_wrapper(p) for p in panels],
            itemLayout=item_layout,
            rowHeight=48,
            # F64: pin to GRID_COLS (12) at EVERY breakpoint. All layout math
            # (even_tile_layout, default/maximize geometry) assumes 12 columns; when
            # the responsive grid dropped to 10/6/4 cols at narrower container widths,
            # an even-tile entry like lineage (x=6, w=6) overflowed the column budget
            # and WRAPPED to the next row — the "splits in x but not y" symptom. A
            # constant 12-col grid keeps every computed layout valid at any width.
            cols={"lg": GRID_COLS, "md": GRID_COLS, "sm": GRID_COLS, "xs": GRID_COLS, "xxs": GRID_COLS},
            showRemoveButton=True,
            showResizeHandles=True,
            # F63: the per-item content wrapper FILLS its grid cell. The default
            # draggableChildStyle caps content at maxHeight 95% with 10px padding,
            # which is exactly the grey band/edge left around each panel; pin it to
            # full height/width with no padding so the (height-100%) panel Card —
            # and the responsive graph inside it — stretches edge-to-edge.
            draggableChildStyle={
                "height": "100%",
                "width": "100%",
                "maxHeight": "100%",
                "maxWidth": "100%",
                "padding": 0,
                "overflow": "hidden",
            },
            # F73: fill the card (which itself flex-grows to fill the main column),
            # so the draggable panels occupy the whole canvas right of the rail. The
            # DashGridLayout still autosizes its rows to rowHeight*h; height/width
            # 100% lets it span the grown card instead of collapsing to content.
            style={"minHeight": 360, "height": "100%", "width": "100%"},
        )

    grid_card = dmc.Card(
        _build_grid(_default_panels, _default_layout),
        id="dv-grid-card",
        withBorder=True,
        radius="md",
        p="sm",
        # F73: grow to consume the main column's vertical space so the plot grid is
        # the dominant element (no empty dark band); panels sit at the top. F74:
        # overflow auto (not hidden) so a tall maximized panel scrolls within the
        # card on short viewports instead of being clipped.
        style={"flex": "1 1 auto", "minHeight": 420, "overflow": "auto"},
    )

    # F34: the fit metrics now render INSIDE the chart as a corner annotation (via
    # track_plots.add_fit_overlay), so the stretched below-chart results box is
    # gone. Only the slim fit controls remain — "Fit linear" / "Fit exponential"
    # operate on the RETAINED lasso selection (F33) and a "Clear fit" removes the
    # overlay + retained selection. A short status line surfaces fit errors (e.g.
    # "select points first") since there is no longer a results panel for them.
    fit_controls = dmc.Card(
        [
            dmc.Group(
                [
                    dmc.Text("Regression fit", fw=600),
                    dmc.Group(
                        [
                            dmc.Button(
                                "Fit linear",
                                id="dv-fit-linear",
                                n_clicks=0,
                                size="xs",
                                variant="light",
                                leftSection=DashIconify(icon="tabler:trending-up"),
                            ),
                            dmc.Button(
                                "Fit exponential",
                                id="dv-fit-exp",
                                n_clicks=0,
                                size="xs",
                                variant="light",
                                leftSection=DashIconify(icon="tabler:chart-line"),
                            ),
                            dmc.Button(
                                "Clear fit",
                                id="dv-fit-clear",
                                n_clicks=0,
                                size="xs",
                                variant="subtle",
                                color="gray",
                            ),
                        ],
                        gap="xs",
                    ),
                ],
                justify="space-between",
            ),
            dmc.Text(
                "Box/lasso-select points on the chart, then fit a curve (linear and "
                "exponential can be compared on the SAME selection).",
                id="dv-fit-status",
                size="xs",
                c="dimmed",
            ),
        ],
        withBorder=True,
        radius="md",
        p="sm",
    )

    # F73: every NON-visual component (intervals, stores, downloads) lives in a
    # single display:none container so it never becomes a zero-height flex item
    # (with gap/padding) in the main column — they only need to exist in the DOM
    # for the callbacks to bind. Previously these sat inside the visible Stack.
    hidden_state = html.Div(
        [
            # F78: 4 s heartbeat — still well inside ipc.is_alive's 6 s staleness
            # window, but fewer POSTs. (The Flask access log for these is silenced in
            # launch.py so they no longer spam the console.)
            dcc.Interval(id="dv-heartbeat", interval=4000, n_intervals=0),
            # F6: poll selection.json so a selection made in the napari 3D viewer
            # drives the dashboard plots (the reverse channel). F78: 5 s (was 1 s,
            # then 3 s) — this only sets reverse-channel cross-filter latency (no
            # liveness impact), and 5 s is imperceptible for a manual workflow while
            # roughly halving the poll rate.
            dcc.Interval(id="dv-napari-poll", interval=5000, n_intervals=0),
            # F17: drives 3D timepoint playback when the Play toggle is on;
            # disabled otherwise so it doesn't tick when not playing.
            dcc.Interval(id="dv-3d-interval", interval=800, n_intervals=0, disabled=True),
            dcc.Download(id="dv-download"),
            dcc.Download(id="dv-download-mp4"),
            dcc.Download(id="dv-download-outliers"),
            # F62: polls the per-session MP4 export status file while a
            # background export job runs (enabled by the export button,
            # disabled again on completion/error).
            dcc.Interval(
                id="dv-mp4-poll",
                interval=MP4_POLL_INTERVAL_MS,
                n_intervals=0,
                disabled=True,
            ),
            dcc.Store(id="dv-filter-store", data={}),
            # Tracks the last hovered point's customdata so a right-click can
            # show that point's metadata (the contextmenu clientside handler).
            dcc.Store(id="dv-last-hover", data=None),
            # F67: the id of the panel the right-click config menu currently
            # targets. The clientside contextmenu handler sets it (via
            # set_props) to the panel under the cursor when the menu opens;
            # the config-control callbacks edit THAT panel's dv-panels entry.
            dcc.Store(id="dv-ctx-panel", data=None),
            # F6: last applied napari->dashboard selection seq (ignore stale).
            dcc.Store(id="dv-napari-seq", data=0),
            # F10/F33/F34: the LIST of regression fit result dicts (linear and
            # exponential can be overlaid together) the chart callback renders
            # as in-plot fit-stat annotations + dashed curves.
            dcc.Store(id="dv-fit-store", data=[]),
            # F33: the RETAINED lasso-selected (x, y) points, captured the
            # moment a box/lasso selection is made so BOTH fit buttons operate
            # on the SAME points even after the figure re-renders (which clears
            # selectedData). {"xs": [...], "ys": [...]}.
            dcc.Store(id="dv-fit-selection", data={"xs": [], "ys": []}),
            # F28: the scatter3d-clicked track id the lineage panel focuses on
            # (zooms to that track's parent/daughter subtree). Persisted even
            # when the lineage panel isn't shown, so it applies once it is.
            dcc.Store(id="dv-lineage-focus", data=None),
            # The last lineage click/lasso: {"seeds": [clicked track ids], "tracks":
            # [the dv-tracks selection it set]}, so a dv-lineage-view switch can
            # regroup the same clicked track (lineage_reselect) and the full-tree
            # view can highlight its ancestry (lineage_path_tracks).
            dcc.Store(id="dv-lineage-clicked", data=None),
            # REVIEW-MED3: category-filter VALUES pending restore from a loaded
            # view config. The cat-vals options are repopulated when the column
            # changes (clearing values), so a restore stashes the values here
            # and _update_cat_filter_values re-applies the valid ones.
            dcc.Store(id="dv-cat-vals-pending", data=None),
            # REVIEW-MED3: the per-feature numeric range filters ({col:[lo,hi]})
            # to restore from a loaded view config. _manage_numeric_filters
            # rebuilds the numfilter rows from this so a loaded preset
            # reproduces the same numeric windows.
            dcc.Store(id="dv-restore-numfilters", data=None),
            # F35: the FULL unified panel MODEL — an ordered list of
            # {"id", "type"} dicts covering EVERY panel (the two primary
            # singletons FIRST, then palette-added extras). The single
            # dv-grid is rebuilt from this; save/load round-trips it into a
            # view config. Seeded with the two primaries so the default view
            # renders the editable chart + lineage.
            dcc.Store(id="dv-panels", data=_default_panels),
            # The panel ids whose items dv-grid actually has mounted. Written by
            # _render_grid together with dv-grid.items, so Dash keeps or drops both
            # as one response (see the launch race noted in _render_grid).
            dcc.Store(id="dv-grid-item-ids", data=[p["id"] for p in _default_panels]),
            # F38: the id of the currently MAXIMIZED panel (full-view), or
            # None for the normal grid view. Toggled by the per-panel
            # maximize control / the maximized-view close (✕) button; drives
            # the grid's itemLayout (maximize_item_layout) so the chosen
            # panel fills the grid and the others are parked out of view —
            # WITHOUT tearing down any panel's DOM (no blank graphs).
            dcc.Store(id="dv-maximized", data=None),
            # Monotonic counter giving each NEW palette panel a stable id.
            dcc.Store(id="dv-panel-seq", data=0),
            # F39/F40: bumped whenever the classifier selection rebuilds the
            # backing store (new primary run / compared runs → new merged
            # class columns). The chart / extra-panel / KPI / table / lineage
            # callbacks take this as an Input so they re-query the NEW store
            # AFTER the swap completes (avoids racing the rebuild).
            dcc.Store(id="dv-store-rev", data=0),
            # F24: download target for the "Export" preset button.
            dcc.Download(id="dv-config-download"),
            # F30: fires once on launch to apply the saved DEFAULT view config
            # (if any) so the user doesn't rebuild the layout each session.
            dcc.Interval(id="dv-bootstrap", interval=300, n_intervals=0, max_intervals=1),
            # Fires once shortly AFTER the bootstrap has settled the panel set, to
            # trigger an even-split layout so the grid fills the card vertically on
            # first load (writing itemLayout — the render-driving prop — exactly as
            # the "Even split" button does). 600ms > the 300ms bootstrap so dv-panels
            # is the full set by the time _even_split reads it.
            dcc.Interval(id="dv-fill-on-load", interval=600, n_intervals=0, max_intervals=1),
            # A clientside dblclick listener writes {panel, n} here on a double-click
            # inside a plot; a server callback then launches/focuses napari for the
            # double-clicked point (single clicks only filter — see _napari_on_dblclick).
            dcc.Store(id="dv-napari-dblclick"),
            dcc.Store(id="dv-napari-dblclick-sink"),
            # The double-clicked point persisted as {track_id, timepoint, x, y, z};
            # _update_chart draws a distinct highlight marker + a pinned annotation
            # for it so the user can compare against napari. Persists until the next
            # double-click rewrites it (see _napari_on_dblclick / apply_dblclick_highlight).
            dcc.Store(id="dv-dblclick-highlight"),
        ],
        style={"display": "none"},
    )

    # F73: the main content is an explicit TOP-ALIGNED flex column that fills the
    # viewport below the 64px header (less the AppShell md padding). The Add-panel
    # toolbar + the plot GRID come FIRST, and the grid flex-grows, so the draggable
    # panels occupy the whole canvas to the right of the filter rail. The compact KPI
    # stats and regression Fit controls sit BENEATH the grid. Previously a dmc.Stack
    # inside a fixed-height dmc.ScrollArea bottom-aligned the whole block, leaving a
    # tall empty dark band above the figures with the plots crushed at the bottom.
    main = dmc.AppShellMain(
        html.Div(
            [
                toolbar,
                grid_card,
                kpi_grid,
                fit_controls,
                hidden_state,
            ],
            style={
                "display": "flex",
                "flexDirection": "column",
                "gap": "var(--mantine-spacing-md)",
                "height": "calc(100vh - 96px)",
                "overflowY": "auto",
                "overflowX": "hidden",
            },
        )
    )

    # Floating right-click config + metadata panel (F5/F67/F68). A point-accurate
    # native DMC Menu anchored to an arbitrary cursor position is impractical (DMC
    # Menu anchors to a target element, not a cursor x/y), so we use a position:fixed
    # Paper that a clientside contextmenu handler positions at the cursor and toggles.
    # The GUARANTEED baseline is still the figure's rich hovertemplate
    # (track/timepoint/class/value); this menu adds the hovered point's metadata AND
    # per-panel CONFIG controls (chart type, X, Y, Color-by, axis binning) that edit
    # the panel under the cursor (tracked in dv-ctx-panel) and auto-replot.
    _ctx_bin_mode_data = [
        {"label": "None", "value": "none"},
        {"label": "Percentile", "value": "percentile"},
        {"label": "Absolute", "value": "absolute"},
    ]

    def _ctx_bin_row(axis: str):
        """A 'Bin <axis> by' mode SegmentedControl + bins/width NumberInput (F68)."""
        return dmc.Stack(
            [
                dmc.Text(f"Bin {axis.upper()} by", size="xs", c="dimmed", fw=600),
                dmc.SegmentedControl(
                    id=f"dv-ctx-{axis}bin-mode",
                    data=_ctx_bin_mode_data,
                    value="none",
                    size="xs",
                    fullWidth=True,
                ),
                dmc.NumberInput(
                    id=f"dv-ctx-{axis}bin-val",
                    placeholder="bins / width",
                    size="xs",
                    min=0,
                    step=1,
                ),
            ],
            gap=2,
        )

    context_menu = dmc.Paper(
        id="dv-context-menu",
        children=[
            # F5: the hovered point's metadata (populated by _render_context_menu).
            html.Div(id="dv-context-meta"),
            dmc.Divider(my="xs"),
            # F67: per-panel config — these edit the panel under the cursor.
            dmc.Stack(
                [
                    dmc.Text("Panel config", size="xs", fw=700),
                    # The menu Paper below is position:fixed zIndex:5000. Mantine
                    # comboboxes portal their option list to <body> at the default
                    # popover z-index (300), so without an override the dropdown
                    # paints BEHIND the menu and option clicks hit the menu instead
                    # of the option (the dropdown never applies). comboboxProps
                    # zIndex must exceed the Paper's 5000 so options are clickable.
                    dmc.Select(
                        id="dv-ctx-type",
                        label="Chart type",
                        data=_dropdown_options(list(CHART_TYPES)),
                        size="xs",
                        clearable=False,
                        comboboxProps={"zIndex": 6000},
                    ),
                    dmc.Select(
                        id="dv-ctx-x",
                        label="X",
                        data=_dropdown_options(all_cols),
                        size="xs",
                        searchable=True,
                        comboboxProps={"zIndex": 6000},
                    ),
                    dmc.MultiSelect(
                        id="dv-ctx-y",
                        label="Y",
                        data=_dropdown_options(numeric_cols),
                        size="xs",
                        searchable=True,
                        comboboxProps={"zIndex": 6000},
                    ),
                    dmc.Select(
                        id="dv-ctx-color",
                        label="Color by",
                        data=_dropdown_options(["track_id", *categorical_cols], include_none=True),
                        size="xs",
                        clearable=True,
                        comboboxProps={"zIndex": 6000},
                    ),
                    _ctx_bin_row("x"),
                    _ctx_bin_row("y"),
                    # 3D-only: the grey unselected-centroid overlay (mirrors the rail
                    # control) so it can be toggled from the scatter3d plot's own menu.
                    dmc.Text("Unselected centroids (3D)", size="xs", c="dimmed", fw=600),
                    dmc.Checkbox(
                        id="dv-ctx-show-unselected",
                        checked=False,
                        label="Grey context dots",
                        size="xs",
                    ),
                    dmc.Slider(
                        id="dv-ctx-unselected-opacity",
                        min=0.05,
                        max=1.0,
                        step=0.05,
                        value=0.3,
                        marks=[{"value": 0.3, "label": "0.3"}, {"value": 1.0, "label": "1"}],
                    ),
                ],
                gap="xs",
                className="dv-no-drag",
            ),
        ],
        withBorder=True,
        shadow="md",
        p="sm",
        radius="sm",
        style={
            "position": "fixed",
            "display": "none",
            "zIndex": 5000,
            "minWidth": 220,
            "maxWidth": 280,
            "maxHeight": "70vh",
            "overflowY": "auto",
            # F67: the config controls are interactive, so the menu accepts pointer
            # events (the old metadata-only menu used pointerEvents:none).
            "pointerEvents": "auto",
        },
    )

    app.layout = dmc.MantineProvider(
        # defaultColorScheme (not forceColorScheme) so the header light/dark
        # toggle's clientside callback can actually switch schemes; dark is the
        # initial value.
        defaultColorScheme="dark",
        theme=BFS_THEME,
        children=[
            dmc.AppShell(
                [header, navbar, main],
                header={"height": 64},
                # Widened default (was 330) so long control/header labels aren't
                # truncated and more filter rows fit; the Rail width control adjusts it.
                navbar={"width": NAVBAR_WIDTHS["wide"], "breakpoint": "sm", "collapsed": {"mobile": False}},
                padding="md",
                id="dv-appshell",
            ),
            context_menu,
        ],
    )
    # Stash pure context for tests/introspection. ``_bfs_panel_wrapper`` lets a test
    # build a single panel of any type (e.g. the F46 "table" panel) the same way
    # ``_render_grid`` does, so its component construction is exercised without a
    # running server (the callbacks register on the global dash registry, not the
    # app, so they can't be invoked directly here).
    app._bfs_color_map = color_map  # type: ignore[attr-defined]
    app._bfs_panel_wrapper = _panel_wrapper  # type: ignore[attr-defined]

    # ----------------------------------------------------------------- helpers
    def _collect_numeric_filters(num_cols, num_vals):
        """Zip pattern-matching numeric-filter ids+values into (col, lo, hi)."""
        out: list[tuple[str, float, float]] = []
        for cid, val in zip(num_cols or [], num_vals or [], strict=False):
            if not val or len(val) != 2:
                continue
            out.append((cid["col"], val[0], val[1]))
        return out

    def _filter_spec(
        scene,
        tracks,
        classes,
        tp_range,
        num_ids,
        num_vals,
        conf,
        cat_col,
        cat_vals,
        outlier_factor=None,
        outlier_direction="above",
        min_track_length=None,
        qc_mode="exclude",
    ):
        """Build the shared FilterSpec from every navbar filter control.

        Threads the generalized categorical include-filter (F1/F3), the merge
        numeric filter (F1), and the QC controls — the median-volume outlier rule
        (F14), the min-track-length filter (F15), and the QC exclude/show-only mode
        (F16) — so the chart, KPI cards, table, and napari push all narrow
        identically.
        """
        track_ids = [int(t) for t in (tracks or [])]
        cat = (_normalize_dropdown(cat_col), cat_vals)
        return build_filter_spec(
            scene,
            track_ids or None,
            classes,
            tp_range,
            _collect_numeric_filters(num_ids, num_vals),
            conf if has_confidence else None,
            cat_filter=cat if cat[0] else None,
            outlier_factor=outlier_factor if volume_col else None,
            outlier_direction=outlier_direction,
            min_track_length=min_track_length,
            qc_invert=qc_mode_to_invert(qc_mode),
        )

    def _overlay_fits(fig, fits) -> None:
        """Overlay the stored regression fit(s) on ``fig`` in place (F10/F33/F34).

        ``fits`` is the LIST in ``dv-fit-store`` (linear and/or exponential can be
        compared together). Each successful fit carries an ``x_fit``/``y_fit`` grid
        and is drawn as a dashed curve via :func:`track_plots.add_fit_overlay`;
        its stats (R^2, equation, coefficients with physical units) render as an
        in-plot corner annotation (F34) — stacked when multiple fits are present.
        Error/empty fits are skipped so the chart renders unchanged.
        """
        from bfs2.analytics.track_plots import add_fit_overlay

        for fit in fits or []:
            if not fit or fit.get("error") or "y_fit" not in fit:
                continue
            r2 = fit.get("r2")
            label = f"{fit.get('model', 'fit')} fit"
            if r2 is not None:
                label += f" R²={float(r2):.3f}"
            # The Y unit drives the slope's physical unit in the annotation.
            unit = (fit.get("coeff_units") or {}).get("slope") or (fit.get("coeff_units") or {}).get("b")
            add_fit_overlay(fig, fit.get("x_fit", []), fit.get("y_fit", []), label, fit=fit, unit=unit)

    def _panel_figure(
        ptype,
        scene,
        x,
        y,
        color_by,
        facet_by,
        fspec,
        track_ids,
        cap,
        marker_size,
        trellis_cols,
        interval_min=None,
        x_time_unit="frames",
        fill_height=False,
        x_bin=None,
        y_bin=None,
        show_unselected=False,
        unselected_opacity=0.3,
        dblclick_highlight=None,
        lineage_view=LINEAGE_VIEW_PARENT_DAUGHTERS,
        lineage_click=None,
    ):
        """Build the figure for an EXTRA palette panel of ``ptype`` (F18/F19).

        Shares the same data path as the main chart (:func:`query_for_spec` /
        :func:`build_figure`, or the centroid path for ``scatter3d``, or the lineage
        dendrogram for ``lineage``) so every panel is bound to the SAME scene /
        track selection / filter state. The ``lineage`` panel type renders a
        read-only dendrogram highlighting the shared selection (the PRIMARY lineage
        panel is the one that drives the selection — F21). ``interval_min`` (F32)
        plus ``x_time_unit`` (F49) scale a ``timepoint`` X axis to minutes/hours.
        ``fill_height`` (F60) makes a trellis fill its container (used when the panel
        is MAXIMIZED) instead of its fixed ``rows * panel_height`` pixel height.
        ``x_bin`` / ``y_bin`` (F68) are this panel's per-axis binning specs
        (``{"mode", "value"}``), threaded into the ChartSpec so ``build_figure``
        renders the binned aggregate; ``None``/``{"mode": "none"}`` = unbinned.
        ``lineage_view`` / ``lineage_click`` (the ``dv-lineage-view`` mode and the
        ``dv-lineage-clicked`` store) make a lineage panel follow the primary
        lineage's full-tree / parent → daughters mode.
        """
        if ptype == "lineage":
            from bfs2.analytics.lineage import build_lineage_tree_figure, load_lineage, load_track_time_spans

            graph = load_lineage(cfg.project_root or ".", scene)
            spans = load_track_time_spans(cfg.project_root or ".", scene)
            # V5-REVIEW-MED1: route the extra lineage panel through the SAME
            # focus rule as the primary _update_lineage (F41) — an explicit track
            # filter frames that subtree, NO filter => None so the FULL tree fits
            # (the old `track_ids or store.track_ids(scene)[:cap]` re-introduced the
            # F41 bug, framing the whole tree when nothing was filtered). F50/F51
            # volume + conservation feed the tooltips; F54 the time-unit Y axis.
            focus_tracks = lineage_focus_tracks(track_ids or None)
            path_tracks = lineage_path_tracks(lineage_view, lineage_click, track_ids, graph)
            graph = lineage_render_graph(lineage_view, graph, focus_tracks)
            # A track's volume is an intrinsic per-track property, so the lineage
            # tooltip must show the same value regardless of active filters and
            # match the primary lineage panel (which calls track_volumes(scene)
            # with no spec) — don't pass fspec here.
            volumes = store.track_volumes(scene)
            conservation = store.division_volume_conservation(graph, scene)
            # F59: parent pre-division volume for the dividing parent node tooltip,
            # matching the primary lineage panel.
            predivision = store.parent_predivision_volumes(graph, scene)
            return build_lineage_tree_figure(
                graph,
                highlight=track_ids or None,
                title=None,
                time_spans=spans,
                focus_tracks=focus_tracks,
                volumes=volumes,
                conservation=conservation,
                predivision_volumes=predivision,
                x_time_unit=x_time_unit,
                x_time_interval_min=interval_min,
                path_tracks=path_tracks,
                # F64: fit to the panel when focused on a subtree (fills/centers),
                # self-sized + scrollable for the full dense tree.
                fill=bool(focus_tracks),
            )
        norm_color = _normalize_dropdown(color_by)
        cmap = make_color_map(store.category_values(norm_color)) if norm_color else {}
        spec = build_chart_spec(
            ptype,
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
            x_time_interval_min=interval_min,
            x_time_unit=x_time_unit,
            # F68: this panel's own per-axis binning.
            x_bin=x_bin,
            y_bin=y_bin,
        )
        # F60: a MAXIMIZED trellis panel fills the full-view window instead of its
        # fixed rows*panel_height pixel height.
        if fill_height:
            spec.fill_height = True
        if ptype == "scatter3d":
            # F26: extra scatter3d panels default to the TRAJECTORY view (per-(track,
            # timepoint) rows with a timepoint column) so build_scatter3d draws each
            # track's connected path, matching the primary 3D view's default.
            df = store.get_track_centroids_3d(scene=scene, spec=fspec, trajectory=True)
            if show_unselected:
                # Mirror the primary chart's grey context overlay (see _update_chart):
                # the WHOLE scene's OTHER tracks (excludes the colored ids, spec=None
                # so filters are dropped), drawn as grey dots behind the selection.
                tcol = spec.track_col
                colored_ids = (
                    sorted({int(t) for t in df[tcol].dropna().unique()}) if tcol in getattr(df, "columns", []) else []
                )
                # Grey context as connecting LINES (trajectory rows -> one capped
                # NaN-separated line trace in build_scatter3d, fast zoom).
                spec.unselected_df = store.get_unselected_centroids_3d(
                    colored_ids, scene=scene, spec=None, trajectory=True
                )
                spec.unselected_opacity = float(unselected_opacity) if unselected_opacity else 0.3
            fig = build_figure(df, spec)
            apply_dblclick_highlight(fig, dblclick_highlight, df, spec, is_3d=True)
            return fig
        df = query_for_spec(store, spec, scene, track_ids or None, filter_spec=fspec, max_tracks=cap)
        fig = build_figure(df, spec)
        apply_dblclick_highlight(fig, dblclick_highlight, df, spec, is_3d=False)
        return fig

    # ------------------------------------------------------------- callbacks
    # DMC Burger is a controlled component: clicking only bumps n_clicks, it never
    # flips its own `opened`. This clientside callback toggles dv-burger.opened on
    # each click so the burger actually collapses/expands the rail (the n_clicks
    # parity gives the open/closed state without needing the prior `opened` value).
    clientside_callback(
        "(n) => (n || 0) % 2 === 0",
        Output("dv-burger", "opened"),
        Input("dv-burger", "n_clicks"),
    )

    # V5-REVIEW-MED3: the table panel's "Export CSV" button triggers the matching
    # grid's CSV download. dash-ag-grid exports when its `exportDataAsCsv` prop is
    # set truthy; MATCH keys each button to ITS OWN panel's grid so a multi-table
    # layout exports the right one, using that grid's csvExportParams (filename).
    clientside_callback(
        "(n) => (n && n > 0) ? true : window.dash_clientside.no_update",
        Output({"type": "dv-panel-table", "panel": MATCH}, "exportDataAsCsv"),
        Input({"type": "dv-panel-table-export", "panel": MATCH}, "n_clicks"),
        prevent_initial_call=True,
    )

    # One server callback owns the AppShell navbar config (collapse + width) since
    # Dash forbids two callbacks writing the same Output. The burger toggles
    # collapse; F70: the px width comes from dv-navbar-px (fed by BOTH the Rail-width
    # SegmentedControl preset and the right-edge drag handle), clamped server-side.
    @callback(
        Output("dv-appshell", "navbar"),
        Input("dv-burger", "opened"),
        Input("dv-navbar-px", "data"),
        State("dv-appshell", "navbar"),
    )
    def _toggle_navbar(opened, width_px, navbar_cfg):
        navbar_cfg["collapsed"] = {"desktop": not opened, "mobile": not opened}
        navbar_cfg["width"] = clamp_navbar_width(width_px)
        return navbar_cfg

    # F70: the Rail-width SegmentedControl preset maps to a px width in the shared
    # store (NAVBAR_WIDTHS); a clientside callback keeps it instant.
    clientside_callback(
        f"""
        (key) => {{
            const widths = {{"narrow": {NAVBAR_WIDTHS["narrow"]}, "wide": {NAVBAR_WIDTHS["wide"]}, "wider": {NAVBAR_WIDTHS["wider"]}}};
            return widths[key] || {NAVBAR_WIDTHS["wide"]};
        }}
        """,
        Output("dv-navbar-px", "data", allow_duplicate=True),
        Input("dv-navbar-width", "value"),
        prevent_initial_call=True,
    )

    # F70: drag the navbar's right-edge handle to resize the rail. On mousedown the
    # handler attaches mousemove/mouseup listeners; mousemove sets the AppShell
    # navbar CSS var live (clamped NAVBAR_MIN_PX..NAVBAR_MAX_PX) for a smooth drag,
    # and mouseup writes the final px into dv-navbar-px so the server reconciles
    # dv-appshell.navbar. Guarded so the listeners are wired only once.
    clientside_callback(
        f"""
        (handleId) => {{
            const MIN = {NAVBAR_MIN_PX}, MAX = {NAVBAR_MAX_PX};
            const handle = document.getElementById('dv-rail-resizer');
            const navbar = document.getElementById('dv-navbar');
            if (!handle || !navbar || handle.dataset.bfsResizeWired) {{
                return window.dash_clientside.no_update;
            }}
            handle.dataset.bfsResizeWired = '1';
            const clamp = (v) => Math.max(MIN, Math.min(MAX, Math.round(v)));
            const setVar = (px) => document.documentElement.style.setProperty('--app-shell-navbar-width', px + 'px');
            let dragging = false;
            const onMove = (e) => {{
                if (!dragging) return;
                const left = navbar.getBoundingClientRect().left;
                setVar(clamp(e.clientX - left));
                e.preventDefault();
            }};
            const onUp = (e) => {{
                if (!dragging) return;
                dragging = false;
                document.body.style.userSelect = '';
                const left = navbar.getBoundingClientRect().left;
                const px = clamp(e.clientX - left);
                const store = window.dash_clientside.set_props;
                if (store) {{ store('dv-navbar-px', {{data: px}}); }}
            }};
            handle.addEventListener('mousedown', (e) => {{
                dragging = true;
                document.body.style.userSelect = 'none';
                e.preventDefault();
            }});
            document.addEventListener('mousemove', onMove);
            document.addEventListener('mouseup', onUp);
            return window.dash_clientside.no_update;
        }}
        """,
        Output("dv-rail-resizer", "title"),
        Input("dv-rail-resizer", "id"),
    )

    clientside_callback(
        """
        (switchOn) => {
           document.documentElement.setAttribute(
               'data-mantine-color-scheme', switchOn ? 'dark' : 'light');
           return window.dash_clientside.no_update
        }
        """,
        Output("dv-color-scheme-toggle", "id"),
        Input("dv-color-scheme-toggle", "checked"),
    )

    @callback(Output("dv-tracks", "data"), Input("dv-scene", "value"))
    def _update_track_options(scene):
        return _dropdown_options([str(t) for t in store.track_ids(scene)])

    def _rebuild_store_source(primary_name, extra_names):
        """Rebuild the backing store for a new classifier selection (F39/F40).

        Re-discovers the project's artifacts with ``predictions_name`` (the PRIMARY
        run driving ``predicted_class``/``confidence``) and
        ``extra_predictions_names`` (additional runs merged as
        ``class__<run>`` comparison columns), builds a fresh
        :class:`TrackDataStore`, and swaps it into the proxy in place so every
        callback sees the new merged columns. Returns ``True`` on a successful
        swap. A store without ``swap`` (e.g. a plain test store) or a missing
        project root is a no-op (``False``) — the selection still drives the
        per-panel coloring, but the merge isn't rebuilt.
        """
        swap = getattr(store, "swap", None)
        if not callable(swap) or not cfg.project_root:
            return False
        from bfs2.analytics.track_data import TrackDataStore, discover_sources

        sources = discover_sources(
            cfg.project_root,
            predictions_name=_normalize_dropdown(primary_name),
            extra_predictions_names=list(extra_names or []),
        )
        swap(TrackDataStore(sources))
        return True

    # F39/F40: changing the PRIMARY classifier or the COMPARE set rebuilds the
    # backing store (re-merging predictions → new class__<run> columns) and bumps
    # dv-store-rev so the figure/table/KPI/lineage callbacks re-query the new store.
    # The status text reports the active run(s). The rebuild runs BEFORE the rev
    # bump is read by downstream callbacks (they depend on dv-store-rev), so they
    # never race the swap.
    @callback(
        Output("dv-store-rev", "data"),
        Output("dv-classifier-status", "children"),
        Input("dv-classifier", "value"),
        Input("dv-compare-classifiers", "value"),
        State("dv-store-rev", "data"),
        prevent_initial_call=True,
    )
    def _select_classifier(primary_name, extra_names, rev):
        _rebuild_store_source(primary_name, extra_names)
        return int(rev or 0) + 1, active_classifier_text(primary_name, extra_names)

    # F40: refresh every per-panel "Color by classifier" Select's options when the
    # compare set changes (the newly-merged runs become colorable). The primary
    # chart's control shares the same pattern id, so one callback covers them all.
    @callback(
        Output({"type": "dv-panel-classifier", "panel": ALL}, "data"),
        Input("dv-classifier", "value"),
        Input("dv-compare-classifiers", "value"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "id"),
    )
    def _refresh_panel_classifier_options(primary_name, extra_names, ids):
        opts = panel_classifier_options(_normalize_dropdown(primary_name), extra_names)
        return [opts for _ in ids or []]

    # REVIEW-MED2: switching scene must clear the PREVIOUS scene's selected track
    # ids from dv-tracks — they don't exist in the new scene, so leaving them would
    # gate every plot to "No data" (an empty intersection). Clearing to [] shows ALL
    # tracks in the new scene. Runs on a genuine scene change only.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _clear_tracks_on_scene_change(_scene):
        return []

    # M2 (v3.1-review): the scatter3d->lineage zoom focus (dv-lineage-focus) is
    # scoped to the CURRENT scene's lineage. A stale focus from another scene — or
    # one left over after the user explicitly clears the lineage selection — would
    # silently keep zooming the lineage to an unrelated/irrelevant subtree. Clear it
    # to None on a genuine scene change AND on "Clear lineage" so the lineage view
    # returns to the full tree until a new scatter3d point is clicked.
    @callback(
        Output("dv-lineage-focus", "data", allow_duplicate=True),
        Input("dv-scene", "value"),
        Input("dv-lineage-clear", "n_clicks"),
        prevent_initial_call=True,
    )
    def _clear_lineage_focus(_scene, _clear):
        return None

    # F1/F3: when a category-filter COLUMN is chosen, populate its value
    # MultiSelect with that column's distinct values (and reveal it); clearing the
    # column hides + empties the value picker so it contributes no filter.
    # REVIEW-MED3: when a view config is being restored, the column change carries a
    # pending set of category VALUES (dv-cat-vals-pending); re-apply those that are
    # valid for the column so a loaded preset reproduces the category filter (the
    # pending store is consumed/cleared so a later manual column change clears as
    # usual).
    @callback(
        Output("dv-cat-filter-vals", "data"),
        Output("dv-cat-filter-vals", "value"),
        Output("dv-cat-filter-vals", "style"),
        Output("dv-cat-vals-pending", "data"),
        Input("dv-cat-filter-col", "value"),
        State("dv-cat-vals-pending", "data"),
        prevent_initial_call=True,
    )
    def _update_cat_filter_values(col, pending):
        norm = _normalize_dropdown(col)
        if not norm:
            return [], [], {"display": "none"}, None
        valid = [str(v) for v in store.category_values(norm)]
        restored = [str(v) for v in (pending or []) if str(v) in valid]
        return _dropdown_options(valid), restored, {}, None

    @callback(
        Output("dv-numfilter-container", "children"),
        Input("dv-add-numfilter", "value"),
        Input("dv-reset-filters", "n_clicks"),
        Input("dv-restore-numfilters", "data"),
        State("dv-numfilter-container", "children"),
        State({"type": "dv-numfilter", "col": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _manage_numeric_filters(add_col, _reset, restore, existing, existing_ids):
        # Reset restores ONLY the auto-seeded merge filter (F1); user-added rows are
        # cleared so re-picking a feature re-adds it.
        if ctx.triggered_id == "dv-reset-filters":
            return _numeric_filter_rows([merge_col] if merge_col else [])
        # REVIEW-MED3: a loaded view config rebuilds the rows from its saved
        # {col:[lo,hi]} map (each slider seeded to the saved window). An empty map
        # falls back to just the auto-seeded merge filter so the view is clean.
        if ctx.triggered_id == "dv-restore-numfilters":
            cols = list((restore or {}).keys()) or ([merge_col] if merge_col else [])
            return _numeric_filter_rows(cols, values=restore or {})
        children = list(existing or [])
        present = {i["col"] for i in (existing_ids or [])}
        if add_col and add_col not in present:
            children.extend(_numeric_filter_rows([add_col]))
        return children

    @callback(
        Output("dv-class-filter", "value"),
        Output("dv-tp-filter", "value"),
        Output("dv-conf-filter", "value"),
        Output("dv-add-numfilter", "value"),
        Output("dv-tracks", "value"),
        Output("dv-cat-filter-col", "value"),
        Output("dv-outlier-factor", "value"),
        Output("dv-outlier-direction", "value"),
        Output("dv-min-track-length", "value"),
        Output("dv-qc-mode", "value"),
        Input("dv-reset-filters", "n_clicks"),
        prevent_initial_call=True,
    )
    def _reset_filters(_n):
        # Clear class chips + restore the timepoint/confidence sliders to their
        # full ranges, clear the "add numeric filter" Select so re-picking the same
        # feature re-adds it, clear dv-tracks so a prior click-isolation is released
        # (reset returns to ALL tracks, not the one isolated track), clear the
        # generalized category filter column (its values clear via the cascade), and
        # restore the QC controls (F14-F16) to their defaults — F48: QC mode resets
        # to "show_only" (the open default). The numeric sliders themselves are reset
        # by _manage_numeric_filters.
        return [], tp_b["value"], [0.0, 1.0], None, [], NONE_OPTION, 2.5, "above", 1, "show_only"

    @callback(
        Output("dv-chart", "figure"),
        Output("dv-track-count", "children"),
        Input("dv-scene", "value"),
        Input("dv-chart-type", "value"),
        Input("dv-x", "value"),
        Input("dv-y", "value"),
        Input("dv-color", "value"),
        Input("dv-facet", "value"),
        Input("dv-tracks", "value"),
        Input("dv-max-tracks", "value"),
        Input("dv-class-filter", "value"),
        Input("dv-tp-filter", "value"),
        Input({"type": "dv-numfilter", "col": ALL}, "value"),
        Input("dv-conf-filter", "value"),
        Input("dv-marker-size", "value"),
        Input("dv-trellis-cols", "value"),
        Input("dv-cat-filter-col", "value"),
        Input("dv-cat-filter-vals", "value"),
        Input("dv-fit-store", "data"),
        Input("dv-outlier-factor", "value"),
        Input("dv-outlier-direction", "value"),
        Input("dv-min-track-length", "value"),
        Input("dv-qc-mode", "value"),
        Input("dv-3d-timepoint", "value"),
        Input("dv-3d-mode", "value"),
        Input("dv-3d-show-unselected", "checked"),
        Input("dv-3d-unselected-opacity", "value"),
        Input("dv-x-units", "value"),
        Input("dv-interval-min", "value"),
        # F35: re-fire when the unified grid is rebuilt (panel add/move/remove) so
        # the singleton dv-chart graph re-seeds after its DOM node is recreated and
        # never goes blank.
        Input("dv-panels", "data"),
        # F40: the primary chart's per-panel "Color by classifier" override.
        Input({"type": "dv-panel-classifier", "panel": PRIMARY_CHART_PANEL_ID}, "value"),
        # F39/F40: re-fire after a classifier rebuild swaps the store (new columns).
        Input("dv-store-rev", "data"),
        # F60: re-fire when a panel is maximized so a maximized trellis fills the
        # full-view window (fill_height) instead of its fixed small height.
        Input("dv-maximized", "data"),
        # Re-fire when a double-click persists a new highlighted point so the
        # distinct marker + pinned annotation are (re)drawn on the chart.
        Input("dv-dblclick-highlight", "data"),
        State("dv-classifier", "value"),
        State({"type": "dv-numfilter", "col": ALL}, "id"),
    )
    def _update_chart(
        scene,
        chart_type,
        x,
        y,
        color_by,
        facet_by,
        tracks,
        max_tracks,
        classes,
        tp_range,
        num_vals,
        conf,
        marker_size,
        trellis_cols,
        cat_col,
        cat_vals,
        fits,
        outlier_factor,
        outlier_direction,
        min_track_length,
        qc_mode,
        anim_tp,
        three_d_mode,
        show_unselected,
        unselected_opacity,
        x_units,
        interval_min,
        panels,
        panel_classifier,
        _store_rev,
        maximized,
        dblclick_highlight,
        primary_classifier,
        num_ids,
    ):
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
        color_by = resolve_panel_color_by(panel_classifier, color_by, _normalize_dropdown(primary_classifier))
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
        track_ids = [int(t) for t in (tracks or [])]
        if dv_verbose():
            try:
                _trig = ctx.triggered_id
            except Exception:  # noqa: BLE001 - diagnostics must never crash the callback
                _trig = None
            log.debug(
                "[DV chart] trigger=%s type=%s x=%s y=%s color=%s n_selected=%d classes=%s "
                "tp=%s num_ids=%s show_unselected=%s opacity=%s mode=%s",
                _trig,
                chart_type,
                x,
                y,
                color_by,
                len(track_ids),
                classes,
                tp_range,
                num_ids,
                show_unselected,
                unselected_opacity,
                three_d_mode,
            )
        fspec = _filter_spec(
            scene,
            tracks,
            classes,
            tp_range,
            num_ids,
            num_vals,
            conf,
            cat_col,
            cat_vals,
            outlier_factor=outlier_factor,
            outlier_direction=outlier_direction,
            min_track_length=min_track_length,
            qc_mode=qc_mode,
        )
        total = len(store.track_ids(scene))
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
            df = store.get_track_centroids_3d(scene=scene, spec=fspec, at_timepoint=at_tp, trajectory=trajectory)
            spec.anim_timepoint = at_tp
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
                tcol = spec.track_col
                colored_ids = (
                    sorted({int(t) for t in df[tcol].dropna().unique()}) if tcol in getattr(df, "columns", []) else []
                )
                # Grey context = the WHOLE scene's OTHER tracks as connecting LINES
                # (trajectory rows; build_scatter3d draws ONE NaN-separated line trace
                # capped to ~4000 points so zoom stays fast). spec=None drops the
                # selection filters; excluding the colored ids makes grey "everything
                # not currently shown".
                spec.unselected_df = store.get_unselected_centroids_3d(
                    colored_ids, scene=scene, spec=None, trajectory=True
                )
                spec.unselected_opacity = float(unselected_opacity) if unselected_opacity else 0.3
                if dv_verbose():
                    _udf = spec.unselected_df
                    log.debug(
                        "[DV grey] chart=scatter3d n_colored=%d df_rows=%d grey_rows=%s opacity=%s",
                        len(colored_ids),
                        len(getattr(df, "index", [])),
                        (len(getattr(_udf, "index", [])) if _udf is not None else None),
                        spec.unselected_opacity,
                    )
            shown = plotted_track_count(df, fallback=len(track_ids) or min(cap, total))
            fig = build_figure(df, spec)
            # Persisted double-click highlight: distinct marker + pinned annotation
            # on the spatial scatter (uses the point's stored x/y/z).
            apply_dblclick_highlight(fig, dblclick_highlight, df, spec, is_3d=True)
            return fig, track_count_text(shown, total, explicit_selection=bool(track_ids))
        df = query_for_spec(store, spec, scene, track_ids or None, filter_spec=fspec, max_tracks=cap)
        if total:
            badge = track_count_text(
                plotted_track_count(df, fallback=len(track_ids) or min(cap, total)),
                total,
                explicit_selection=bool(track_ids),
            )
        else:
            # Only per-object frames (scatter/line fallback) have one row per object;
            # distribution/stacked-area frames are aggregated or feature-only.
            per_object = "object_id" in getattr(df, "columns", [])
            badge = object_count_text(len(df) if per_object else None)
        fig = build_figure(df, spec)
        # F10/F33/F34: overlay the stored regression fit(s) — linear and/or
        # exponential, with in-plot stat annotations — on the chart. F33: keep the
        # user's lasso selection visible across fits by pinning uirevision so the
        # figure re-render doesn't clear selectedData / the selection box.
        _overlay_fits(fig, fits)
        fig.update_layout(uirevision="dv-chart-selection")
        # Persisted double-click highlight: distinct marker + pinned annotation on
        # the just-double-clicked point so it stays visible to compare with napari.
        apply_dblclick_highlight(fig, dblclick_highlight, df, spec, is_3d=False)
        return fig, badge

    # F36: choosing a type from the top "Add panel" menu appends an EXTRA panel of
    # that plot type to the unified panel model (and bumps the id counter). The
    # single dv-grid is rebuilt from dv-panels by _render_grid below; the panel's
    # graph is drawn by _render_extra_panels. The primaries stay in place — the new
    # panel lands below current content.
    @callback(
        Output("dv-panels", "data", allow_duplicate=True),
        Output("dv-panel-seq", "data"),
        Input({"type": "dv-palette-add", "ptype": ALL}, "n_clicks"),
        State("dv-panels", "data"),
        State("dv-panel-seq", "data"),
        State("dv-grid", "currentLayout"),
        # F65: seed the new panel's per-panel axes from the current global controls.
        State("dv-x", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        prevent_initial_call=True,
    )
    def _add_palette_panel(_clicks, panels, seq, current_layout, gx, gy, gcolor):
        trig = ctx.triggered_id
        if not isinstance(trig, dict) or trig.get("type") != "dv-palette-add":
            return no_update, no_update
        ptype = trig.get("ptype")
        if ptype not in PANEL_TYPES:
            return no_update, no_update
        seq = int(seq or 0) + 1
        # Fold the live geometry back first so the new panel lands below current
        # content (and the model keeps the user's drag/resize positions).
        layout = sync_layout(panels, current_layout)
        # F65/F64: DON'T freeze the panel's axes at add time. Leaving x/y/color unset
        # makes the panel TRACK the live rail X/Y/Color (via _render_extra_panels'
        # `pcfg.get("x") or x` fallback) so it opens showing the same data as the main
        # chart and keeps following the rail until the user overrides an axis in the
        # right-click menu (which then stamps that one field). Freezing the rail values
        # here left a panel blank/stale when the rail was empty at add or changed after.
        _ = (gx, gy, gcolor)
        new_panels, _ = add_panel(panels, layout, ptype, make_panel_id(seq), None)
        return new_panels, seq

    # F35: the unified grid's remove button fires itemToRemove with the removed
    # DraggableWrapper id; drop that panel from the model. A PRIMARY (chart/lineage)
    # id is IGNORED — the singletons back core callbacks and are cleared via their
    # own controls, not removed from the grid — so a stray remove can't tear down
    # the dv-chart / dv-lineage graphs.
    @callback(
        Output("dv-panels", "data", allow_duplicate=True),
        Input("dv-grid", "itemToRemove"),
        State("dv-panels", "data"),
        prevent_initial_call=True,
    )
    def _remove_grid_panel(removed_id, panels):
        if not removed_id or str(removed_id) in PRIMARY_PANEL_IDS:
            return no_update
        new_panels, _ = remove_panel(panels, None, str(removed_id))
        return new_panels

    # F35: ONE owner of the PERSISTENT unified grid — it updates the grid's
    # items/itemLayout props IN PLACE (no remount). A panel add/remove rebuilds items
    # (the singleton dv-chart/dv-lineage graphs re-seed because their figure callbacks
    # re-fire on dv-panels); a maximize/restore changes ONLY the itemLayout (items
    # no_update) so the existing graphs are NOT torn down and keep their filtered
    # figures (this is why maximize no longer drops the filtered view). The grid uses a
    # constant 12-col layout (see _build_grid) so even-tile / maximize geometry applies
    # in both axes without a remount.
    @callback(
        Output("dv-grid", "items"),
        Output("dv-grid", "itemLayout"),
        Output("dv-grid-item-ids", "data"),
        Input("dv-panels", "data"),
        Input("dv-maximized", "data"),
        State("dv-grid", "currentLayout"),
        State("dv-grid-item-ids", "data"),
    )
    def _render_grid(panels, maximized, current_layout, mounted_ids):
        panels = panels or []
        # A maximize/restore changes ONLY the layout — do NOT rebuild items, or the
        # panel graphs remount as figure-less dcc.Graphs and drop their (filtered)
        # figures (the reported "maximize drops the filtered tracks"). Rebuild items
        # only when the panel SET changed (dv-panels), where the figure callbacks
        # re-fire and re-seed.
        # At launch the dv-fill-on-load even split resets dv-maximized while the
        # dv-panels rebuild may still be in flight; Dash then drops that rebuild, and
        # the default view's extra panel (e.g. the table) never mounted. itemLayout
        # cannot tell (the even split writes it for whichever panel set it read), so
        # the mounted ids travel in dv-grid-item-ids with the items themselves, and a
        # grid whose mounted set is not the current one is rebuilt here instead.
        if ctx.triggered_id == "dv-maximized" and grid_items_match_panels(mounted_ids, panels):
            if maximized:
                layout = maximize_item_layout(sync_layout(panels, current_layout), maximized)
            else:
                # RESTORE: re-tile evenly — currentLayout now reflects the maximized
                # (parked) state, so re-tile cleanly rather than restore the parked
                # layout. The constant 12-col grid applies it in both axes.
                layout = even_tile_layout([str(p["id"]) for p in panels if p.get("id")])
            return no_update, layout, no_update
        if current_layout and ctx.triggered_id != "dv-maximized":
            # The user has dragged/resized — preserve their geometry. (A stale-grid
            # rebuild above even-tiles instead: its currentLayout is the old set's.)
            layout = sync_layout(panels, current_layout)
        else:
            # No live geometry yet (initial mount — this callback has NO
            # prevent_initial_call and fires with currentLayout=[] — or right after a
            # panel-set change). sync_layout's empty fallback STACKS panels at
            # PANEL_DEFAULT_H, summing to >12 rows, which renders Y-compressed (the
            # grid draws from itemLayout; currentLayout is output-only). Even-tile
            # instead so the first paint fills the card exactly like "Even split".
            layout = even_tile_layout([str(p["id"]) for p in panels if p.get("id")])
        layout = maximize_item_layout(layout, maximized)
        items = [_panel_wrapper(p) for p in panels]
        return items, layout, [str(p["id"]) for p in panels if p.get("id")]

    # F64: size the grid ROWS to fill the card vertically. Every layout sums to 12
    # rows (default_unified_layout h=12, even_tile_layout total_rows=12), so a FIXED
    # rowHeight left a big empty band below the tiles on tall viewports. The grid card
    # flex-grows to fill the column, so measure it and set rowHeight =
    # (cardHeight - margins) / 12 — the 12-row tile then spans the full card on any
    # screen. Re-runs whenever itemLayout changes (add / even-split / maximize) and on
    # initial load; clientside (no server round-trip) and never loops (writes
    # rowHeight, reads itemLayout).
    clientside_callback(
        """
        function(_itemLayout, _bootN) {
            function measure() {
                var card = document.getElementById('dv-grid-card');
                if (!card) { return null; }
                var h = card.clientHeight;
                // Treat the un-grown CSS minHeight (420) as not-yet-settled so a
                // later frame recomputes against the flex-grown card height. Without
                // this the FIRST paint (before the calc()/flex chain resolves) reads
                // 48*12 / the min height and the grid loads Y-compressed until the
                // user changes the layout (e.g. clicks Even split) and re-fires this.
                if (!h || h < 120 || h <= 430) { return null; }
                // 12 grid rows; subtract react-grid-layout's inter-row + container
                // margins (~13 * 10px) so the rows span the card without overflowing.
                return Math.max(36, Math.floor((h - 140) / 12));
            }
            var rh = measure();
            if (rh !== null) { return rh; }
            // Card not settled yet: defer and re-measure, writing rowHeight
            // imperatively (set_props) once the flex height resolves — so the FIRST
            // render fills the card exactly like a post-Even-split layout does.
            var tries = 0;
            function retry() {
                tries += 1;
                var v = measure();
                if (v !== null) {
                    if (window.dash_clientside && window.dash_clientside.set_props) {
                        window.dash_clientside.set_props('dv-grid', {rowHeight: v});
                    }
                    return;
                }
                if (tries < 8) { requestAnimationFrame(retry); }
            }
            requestAnimationFrame(function() { requestAnimationFrame(retry); });
            setTimeout(retry, 450);  // belt: past the 300ms bootstrap settle
            return window.dash_clientside.no_update;
        }
        """,
        Output("dv-grid", "rowHeight"),
        Input("dv-grid", "itemLayout"),
        Input("dv-bootstrap", "n_intervals"),
    )

    # F64: "Even split" evenly tiles ALL configured panels (equal X and Y). It reads
    # the panel ids from dv-panels, computes even_tile_layout, and writes the grid's
    # itemLayout (allow_duplicate — _render_grid also owns it) AND currentLayout (so a
    # later sync_layout State read reflects the even split). The constant 12-col grid
    # makes the tiling apply in both axes without any remount. dv-maximized is cleared
    # so the Restore ✕ / Add-panel chrome resyncs.
    @callback(
        Output("dv-grid", "itemLayout", allow_duplicate=True),
        Output("dv-grid", "currentLayout", allow_duplicate=True),
        Output("dv-maximized", "data", allow_duplicate=True),
        Input("dv-even-split", "n_clicks"),
        # Also fire once on launch (dv-fill-on-load) so the grid opens evenly tiled +
        # filling the card, same as a manual Even-split click.
        Input("dv-fill-on-load", "n_intervals"),
        State("dv-panels", "data"),
        prevent_initial_call=True,
    )
    def _even_split(_n, _fill_n, panels):
        ids = [str(p.get("id")) for p in (panels or []) if p.get("id")]
        if not ids:
            return no_update, no_update, no_update
        layout = even_tile_layout(ids)
        return layout, layout, None

    # F38: a per-panel maximize control toggles that panel's full-view; the
    # "Restore layout" (✕) button clears the maximized state. One callback owns
    # dv-maximized: a maximize click sets/toggles via toggle_maximized_panel, the
    # close button always restores (panel_id=None). _render_grid then re-lays-out
    # the grid for the new maximized state.
    @callback(
        Output("dv-maximized", "data"),
        Input({"type": "dv-maximize", "panel": ALL}, "n_clicks"),
        Input("dv-maximize-close", "n_clicks"),
        State("dv-maximized", "data"),
        prevent_initial_call=True,
    )
    def _toggle_maximize(_clicks, _close, current):
        trig = ctx.triggered_id
        # Ignore a zero/None trigger value: when a panel add/remove rebuilds the grid
        # items, the per-panel maximize ActionIcons are recreated with n_clicks=0,
        # which Dash fires as a pattern-matching change. Only a REAL click (n_clicks >=
        # 1) should toggle, else a panel would spuriously maximize itself on a rebuild.
        triggered = ctx.triggered[0] if ctx.triggered else {}
        if not triggered.get("value"):
            return no_update
        if trig == "dv-maximize-close":
            return toggle_maximized_panel(current, None)
        if isinstance(trig, dict) and trig.get("type") == "dv-maximize":
            return toggle_maximized_panel(current, str(trig.get("panel")))
        return no_update

    # F38: show the "Restore layout" (✕) button only while a panel is maximized;
    # hide the top "Add panel" menu target then (you can't add panels in full-view).
    @callback(
        Output("dv-maximize-close", "style"),
        Output("dv-add-menu-target", "style"),
        Input("dv-maximized", "data"),
    )
    def _toggle_maximize_chrome(maximized):
        if maximized:
            return {}, {"display": "none"}
        return {"display": "none"}, {}

    # F18/F19: render every EXTRA palette panel's graph from the shared filter
    # state (pattern-matching). Each panel's plot type is looked up by its id in the
    # panel model, so they all track the same scene / selection / filters.
    @callback(
        Output({"type": "dv-panel-graph", "panel": ALL}, "figure"),
        Input("dv-scene", "value"),
        Input("dv-x", "value"),
        Input("dv-y", "value"),
        Input("dv-color", "value"),
        Input("dv-facet", "value"),
        Input("dv-tracks", "value"),
        Input("dv-max-tracks", "value"),
        Input("dv-class-filter", "value"),
        Input("dv-tp-filter", "value"),
        Input({"type": "dv-numfilter", "col": ALL}, "value"),
        Input("dv-conf-filter", "value"),
        Input("dv-marker-size", "value"),
        Input("dv-trellis-cols", "value"),
        Input("dv-cat-filter-col", "value"),
        Input("dv-cat-filter-vals", "value"),
        Input("dv-outlier-factor", "value"),
        Input("dv-outlier-direction", "value"),
        Input("dv-min-track-length", "value"),
        Input("dv-qc-mode", "value"),
        Input("dv-x-units", "value"),
        Input("dv-interval-min", "value"),
        Input("dv-panels", "data"),
        # F40: each panel's "Color by classifier" override + F39/F40 store rebuild.
        Input({"type": "dv-panel-classifier", "panel": ALL}, "value"),
        Input("dv-store-rev", "data"),
        # F60: re-fire when a panel is maximized so a maximized trellis panel fills
        # the full-view window (fill_height) instead of its fixed small height.
        Input("dv-maximized", "data"),
        # Grey "unselected centroids" overlay also applies to EXTRA scatter3d panels
        # (not only the primary chart) — re-fire when the toggle / opacity change.
        Input("dv-3d-show-unselected", "checked"),
        Input("dv-3d-unselected-opacity", "value"),
        # Cast the double-click highlight to every panel (re-render on a new selection).
        Input("dv-dblclick-highlight", "data"),
        # Lineage panels follow the primary lineage's full-tree / parent → daughters mode.
        Input("dv-lineage-view", "value"),
        State("dv-lineage-clicked", "data"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "id"),
        State("dv-classifier", "value"),
        State({"type": "dv-panel-graph", "panel": ALL}, "id"),
        State({"type": "dv-numfilter", "col": ALL}, "id"),
    )
    def _render_extra_panels(
        scene,
        x,
        y,
        color_by,
        facet_by,
        tracks,
        max_tracks,
        classes,
        tp_range,
        num_vals,
        conf,
        marker_size,
        trellis_cols,
        cat_col,
        cat_vals,
        outlier_factor,
        outlier_direction,
        min_track_length,
        qc_mode,
        x_units,
        interval_min,
        panels,
        panel_classifier_vals,
        _store_rev,
        maximized,
        show_unselected,
        unselected_opacity,
        dblclick_highlight,
        lineage_view,
        lineage_click,
        panel_classifier_ids,
        primary_classifier,
        graph_ids,
        num_ids,
    ):
        if not graph_ids:
            return []
        cap = int(max_tracks) if max_tracks and max_tracks > 0 else DEFAULT_MAX_TRACKS
        x_interval = chart_interval_min(x_units, interval_min)
        x_time_unit, _ = x_units_to_chart(x_units)
        track_ids = [int(t) for t in (tracks or [])]
        fspec = _filter_spec(
            scene,
            tracks,
            classes,
            tp_range,
            num_ids,
            num_vals,
            conf,
            cat_col,
            cat_vals,
            outlier_factor=outlier_factor,
            outlier_direction=outlier_direction,
            min_track_length=min_track_length,
            qc_mode=qc_mode,
        )
        # F40: map each panel id to its "Color by classifier" choice so a panel can
        # override the shared Color-by with a chosen run's class column.
        clf_by_panel = {
            str(cid.get("panel")): val
            for cid, val in zip(panel_classifier_ids or [], panel_classifier_vals or [], strict=False)
        }
        norm_primary = _normalize_dropdown(primary_classifier)
        # F65/F66/F68: each panel carries its OWN x/y/color_by/x_bin/y_bin. Normalize
        # the model with the global controls as the DEFAULT for fields an old
        # {id,type} entry never stored, then look up each panel's config by id.
        defaults = global_panel_defaults(x, y, color_by)
        cfg_by_panel = panel_config_map(normalize_panels(panels, defaults))
        figures = []
        for gid in graph_ids:
            panel_id = str(gid.get("panel"))
            pcfg = cfg_by_panel.get(panel_id, {})
            # Coalesce a missing/None/sentinel type to a valid default. The
            # `.get(..., "line")` default only fires when the KEY is absent — a panel
            # carrying an explicit type=None (or the primary "chart" sentinel) slipped
            # through and crashed build_figure with "Unknown chart_type 'None'".
            ptype = pcfg.get("type") or "line"
            # A lineage panel is not a ChartSpec type but _panel_figure renders it.
            if ptype not in CHART_TYPES and ptype != "lineage":
                ptype = "line"
            # F65/F66: a panel uses its OWN x/y/color when set, but falls back to the
            # LIVE global controls (the left rail) when unset/empty — so a newly added
            # panel (or one whose per-panel axis was never overridden via the right-
            # click menu) tracks the rail X/Y instead of rendering blank. `or` (not a
            # dict default) is deliberate: an empty Y list / None must fall back too.
            panel_x = pcfg.get("x") or x
            panel_y = pcfg.get("y") or y
            # The panel's own Color-by (F66); the per-panel classifier override (F40)
            # still takes precedence when a comparison run is chosen.
            panel_color = resolve_panel_color_by(
                clf_by_panel.get(panel_id), pcfg.get("color_by") or color_by, norm_primary
            )
            figures.append(
                _panel_figure(
                    ptype,
                    scene,
                    panel_x,
                    panel_y,
                    panel_color,
                    facet_by,
                    fspec,
                    track_ids,
                    cap,
                    marker_size,
                    trellis_cols,
                    interval_min=x_interval,
                    x_time_unit=x_time_unit,
                    # F60: a MAXIMIZED panel's trellis fills the full-view window.
                    fill_height=panel_is_maximized(maximized, panel_id),
                    # F68: this panel's own per-axis binning.
                    x_bin=pcfg.get("x_bin"),
                    y_bin=pcfg.get("y_bin"),
                    # Grey context overlay also on extra scatter3d panels.
                    show_unselected=show_unselected,
                    unselected_opacity=unselected_opacity,
                    # Cast the double-click highlight to this panel.
                    dblclick_highlight=dblclick_highlight,
                    lineage_view=lineage_view,
                    lineage_click=lineage_click,
                )
            )
        return figures

    @callback(
        Output("dv-kpis", "children"),
        Input("dv-scene", "value"),
        Input("dv-y", "value"),
        Input("dv-tracks", "value"),
        Input("dv-class-filter", "value"),
        Input("dv-tp-filter", "value"),
        Input({"type": "dv-numfilter", "col": ALL}, "value"),
        Input("dv-conf-filter", "value"),
        Input("dv-cat-filter-col", "value"),
        Input("dv-cat-filter-vals", "value"),
        Input("dv-outlier-factor", "value"),
        Input("dv-outlier-direction", "value"),
        Input("dv-min-track-length", "value"),
        Input("dv-qc-mode", "value"),
        # F39/F40: re-fire after a classifier rebuild swaps the store.
        Input("dv-store-rev", "data"),
        State({"type": "dv-numfilter", "col": ALL}, "id"),
    )
    def _update_kpis(
        scene,
        y,
        tracks,
        classes,
        tp_range,
        num_vals,
        conf,
        cat_col,
        cat_vals,
        outlier_factor,
        outlier_direction,
        min_track_length,
        qc_mode,
        _store_rev,
        num_ids,
    ):
        primary = (y or [None])[0] if isinstance(y, list) else y
        fspec = _filter_spec(
            scene,
            tracks,
            classes,
            tp_range,
            num_ids,
            num_vals,
            conf,
            cat_col,
            cat_vals,
            outlier_factor=outlier_factor,
            outlier_direction=outlier_direction,
            min_track_length=min_track_length,
            qc_mode=qc_mode,
        )
        stats = store.summary_stats(primary or "timepoint", spec=fspec)
        cards = []
        for card in kpi_cards_data(stats, primary):
            cards.append(
                dmc.Card(
                    dmc.Stack(
                        [
                            dmc.Group(
                                [
                                    DashIconify(icon=card["icon"], width=18),
                                    dmc.Text(card["label"], size="xs", c="dimmed"),
                                ],
                                gap="xs",
                            ),
                            dmc.Text(card["value"], size="xl", fw=700),
                        ],
                        gap=4,
                    ),
                    withBorder=True,
                    radius="md",
                    p="md",
                )
            )
        return cards

    # F46: render EVERY "table" panel's filtered-objects grid from the shared filter
    # state (pattern-matching). The table is now an ADDABLE panel rather than an
    # always-on bottom card, so a table panel appears only when the user adds one;
    # each binds the SAME scene / selection / filters as the charts. AgGrid sorts /
    # filters client-side on the fetched rows; the fetch is capped by
    # table_row_limit (lifted when a few tracks are isolated). Re-fires on a
    # classifier rebuild (new columns) and on the panel-set change (a freshly-added
    # table panel re-seeds after its DOM node mounts).
    @callback(
        Output({"type": "dv-panel-table", "panel": ALL}, "columnDefs"),
        Output({"type": "dv-panel-table", "panel": ALL}, "rowData"),
        Input("dv-scene", "value"),
        Input("dv-y", "value"),
        Input("dv-tracks", "value"),
        Input("dv-class-filter", "value"),
        Input("dv-tp-filter", "value"),
        Input({"type": "dv-numfilter", "col": ALL}, "value"),
        Input("dv-conf-filter", "value"),
        Input("dv-cat-filter-col", "value"),
        Input("dv-cat-filter-vals", "value"),
        Input("dv-outlier-factor", "value"),
        Input("dv-outlier-direction", "value"),
        Input("dv-min-track-length", "value"),
        Input("dv-qc-mode", "value"),
        Input("dv-panels", "data"),
        # F39/F40: re-fire after a classifier rebuild swaps the store (new columns).
        Input("dv-store-rev", "data"),
        State({"type": "dv-panel-table", "panel": ALL}, "id"),
        State({"type": "dv-numfilter", "col": ALL}, "id"),
    )
    def _render_table_panels(
        scene,
        y,
        tracks,
        classes,
        tp_range,
        num_vals,
        conf,
        cat_col,
        cat_vals,
        outlier_factor,
        outlier_direction,
        min_track_length,
        qc_mode,
        _panels,
        _store_rev,
        table_ids,
        num_ids,
    ):
        if not table_ids:
            return [], []
        y_cols = y if isinstance(y, list) else ([y] if y else [])
        primary = y_cols[0] if y_cols else None
        extra = tuple(y_cols[1:])
        # Per scene, like the charts: an untracked scene of a partly tracked project
        # gets the object-table columns and limit.
        scene_tracked = bool(store.track_ids(_normalize_dropdown(scene)))
        columns = table_columns_for(store, primary, extra, tracked=scene_tracked)
        track_ids = [int(t) for t in (tracks or [])]
        fspec = _filter_spec(
            scene,
            tracks,
            classes,
            tp_range,
            num_ids,
            num_vals,
            conf,
            cat_col,
            cat_vals,
            outlier_factor=outlier_factor,
            outlier_direction=outlier_direction,
            min_track_length=min_track_length,
            qc_mode=qc_mode,
        )
        df = store.get_table_page(columns, spec=fspec, limit=table_row_limit(track_ids, scene_tracked))
        col_defs = table_column_defs(columns)
        rows = df.to_dict("records")
        return [col_defs for _ in table_ids], [rows for _ in table_ids]

    # F46: each table panel's "Rows per page" Select sets that grid's pagination page
    # size (pattern-matching). The fetch already returns the full filtered/selected
    # set (table_row_limit), so this is a pure display change — the grid pages
    # through the fetched rows at the chosen size ("All" → the whole fetch on one
    # page). One callback covers every table panel.
    @callback(
        Output({"type": "dv-panel-table", "panel": ALL}, "dashGridOptions"),
        Input({"type": "dv-panel-table-page", "panel": ALL}, "value"),
        State({"type": "dv-panel-table", "panel": ALL}, "dashGridOptions"),
        prevent_initial_call=True,
    )
    def _set_table_panel_page_size(page_values, options_list):
        out = []
        for value, options in zip(page_values or [], options_list or [], strict=False):
            options = dict(options or {})
            options["pagination"] = True
            options["paginationPageSize"] = parse_table_page_size(value)
            out.append(options)
        return out

    # F16: "Export outliers (CSV)" writes two timestamped CSVs under
    # <project_root>/visualizations/exports/: the SHORT-TRACK list (store.short_tracks)
    # and the OUTLIER-RULE track/timepoint rows (store.export_outlier_rows, NOT
    # inverted — always the flagged rows regardless of the QC show/exclude mode). The
    # status line reports the written paths; nothing is written when the rule is off.
    @callback(
        Output("dv-export-outliers-status", "children"),
        Input("dv-export-outliers-btn", "n_clicks"),
        State("dv-scene", "value"),
        State("dv-outlier-factor", "value"),
        State("dv-outlier-direction", "value"),
        State("dv-min-track-length", "value"),
        prevent_initial_call=True,
    )
    def _export_outliers(_n, scene, outlier_factor, outlier_direction, min_track_length):
        import time

        out_dir = default_export_dir(cfg.project_root or ".")
        out_dir.mkdir(parents=True, exist_ok=True)
        names = outlier_export_filenames(time.strftime("%Y%m%d_%H%M%S"))
        scene_norm = _normalize_dropdown(scene)
        written: list[str] = []
        # Short-track list: tracks shorter than the min-track-length slider.
        min_len = int(min_track_length) if min_track_length else 1
        if min_len > 1:
            short_df = store.short_tracks(min_len, scene=scene_norm)
            short_path = out_dir / names["short_tracks"]
            short_df.to_csv(short_path, index=False)
            written.append(str(short_path))
        # Outlier-rule rows: only when the rule is active AND a volume column exists.
        if volume_col and outlier_factor and float(outlier_factor) > 0.0:
            rows_df = store.export_outlier_rows(
                VOLUME_SENTINEL,
                float(outlier_factor),
                direction=outlier_direction or "above",
                scene=scene_norm,
            )
            rows_path = out_dir / names["outlier_rows"]
            rows_df.to_csv(rows_path, index=False)
            written.append(str(rows_path))
        if not written:
            return "Nothing to export — set the outlier rule (× median) and/or min track length first."
        return "Wrote " + "; ".join(written)

    def _lineage_qc_export(scene, trueiou):
        # Export likely tracking errors for the current scene so they can be pasted
        # into Claude: continuation-relabel chains (a parent with a single child) +
        # volume-conservation violations (daughter-sum outside 0.85-1.15x of the
        # parent's pre-division volume, given the 5-min frame interval), PLUS the
        # LLM-grade per-instance diagnostics (cost terms, candidates, failure-mode
        # labels), a self-identifying provenance block (scene + classifier version +
        # git/config-hash reproducibility stamp), and the full lineage tree as a
        # labeled SVG. The True-IoU toggle loads consecutive *_tracked.tif masks for
        # a voxel IoU; off uses the fast proxy IoU (no mask I/O).
        import pandas as pd

        from bfs2.analytics import lineage_qc
        from bfs2.analytics.lineage import (
            lineage_layout,
            load_frame_statistics,
            load_lineage,
            load_track_time_spans,
        )
        from bfs2.analytics.lineage_svg import class_color_map, failure_mode_color_map, render_lineage_qc_svg
        from bfs2.analytics.track_diagnostics import build_instance_diagnostics
        from bfs2.analytics.track_diagnostics_io import (
            classifier_provenance,
            load_link_diagnostics_dump,
            load_tracking_config_snapshot,
            make_true_iou_fn,
            reproducibility_stamp,
        )

        graph = load_lineage(cfg.project_root, scene)
        if not graph:
            return "No lineage data for this scene."
        spans = load_track_time_spans(cfg.project_root, scene)
        if volume_col:
            first_vol, last_vol = store.track_first_last_volumes(scene)
            cons = store.division_volume_conservation(graph, scene)
        else:
            first_vol, last_vol, cons = {}, {}, {}
        links = lineage_qc.find_continuation_links(graph, spans, first_vol, last_vol)
        chains = lineage_qc.collapse_continuation_chains(links)
        viols = lineage_qc.find_conservation_violations(
            cons, graph=graph, first_volumes=first_vol, last_volumes=last_vol, time_spans=spans
        )
        # Full track accounting (why the unique-track count is what it is) + the
        # tracker's authoritative per-frame merge/split/lost counts from
        # frame_statistics.csv, so the QC md surfaces segmentation-stability errors.
        track_accounting = lineage_qc.compute_track_accounting(graph, spans)
        frame_statistics = lineage_qc.summarize_frame_statistics(load_frame_statistics(cfg.project_root, scene))

        # Provenance gathered in this impure layer and passed into the pure report
        # builder: tracking config snapshot, classifier version, git/config-hash stamp.
        cfg_snap = load_tracking_config_snapshot(cfg.project_root)
        clf = classifier_provenance(store)
        repro = reproducibility_stamp(cfg.project_root, cfg_snap)

        # Per-(track, t) records -> per-instance diagnostics. The frame's volume /
        # class columns are NULL when absent (graceful); pandas surfaces those as
        # NaN, so coerce every missing value to None for the pure core (which treats
        # None as missing but would choke on a NaN centroid). A violation's direction
        # is stamped onto its parent's rows so the failure classifier can see it.
        frame = store.get_instance_diagnostics_frame(scene)
        if dv_verbose():
            log.debug(
                "[DV qc-export] scene=%s graph_nodes=%d frame_rows=%d trueiou=%s",
                scene,
                len(graph),
                len(getattr(frame, "index", [])),
                bool(trueiou),
            )
        viol_direction = {int(v.parent_track_id): v.direction for v in viols}
        rows: list[dict] = []
        for rec in frame.to_dict("records"):
            rec = {k: (None if pd.isna(v) else v) for k, v in rec.items()}
            tid = rec.get("track_id")
            if tid is None:
                continue
            if int(tid) in viol_direction:
                rec["conservation_direction"] = viol_direction[int(tid)]
            rows.append(rec)

        iou_fn = make_true_iou_fn(cfg.project_root, scene, store) if trueiou else None
        dump = load_link_diagnostics_dump(cfg.project_root, scene)
        diags = build_instance_diagnostics(rows, graph, spans, cfg_snap, iou_fn=iou_fn, dump=dump)

        # Labeled lineage SVG from the analytics layout: nodes labeled track + class +
        # volume, stroked by predicted class (or failure-mode color when flagged),
        # badged by failure mode. Diags are ordered by (track_id, timepoint) so the
        # last write per track keeps the most-derived class / mode.
        layout = lineage_layout(graph)
        class_by_track: dict[int, str | None] = {}
        mode_by_track: dict[int, str] = {}
        for d in diags:
            class_by_track[d.track_id] = d.predicted_class
            mode_by_track[d.track_id] = d.failure_mode
        flags = {tid: m for tid, m in mode_by_track.items() if m and m != "none"}
        class_colors = class_color_map([c for c in class_by_track.values() if c])
        fm_colors = failure_mode_color_map()
        colors: dict[int, str] = {}
        labels: dict[int, str] = {}
        for tid in class_by_track:
            cls = class_by_track[tid]
            mode = mode_by_track.get(tid, "none")
            if mode in fm_colors:
                colors[tid] = fm_colors[mode]
            elif cls in class_colors:
                colors[tid] = class_colors[cls]
            vol = first_vol.get(tid)
            label = str(tid)
            if cls:
                label += f" {cls}"
            if vol is not None:
                label += f" {float(vol):.0f}"
            labels[tid] = label
        svg = render_lineage_qc_svg(graph, layout, spans, labels=labels, colors=colors, flags=flags)

        report = lineage_qc.build_lineage_qc_report(
            scene or "all",
            links,
            chains,
            viols,
            config_snapshot=cfg_snap,
            instance_diagnostics=diags,
            classifier=clf,
            reproducibility=repro,
            track_accounting=track_accounting,
            frame_statistics=frame_statistics,
        )
        paths = lineage_qc.write_lineage_qc_report(report, Path(cfg.project_root) / "lineage_qc", svg=svg)
        return "Wrote " + "; ".join(str(p) for p in paths)

    # The export is synchronous and slow (per-instance diagnostics over tens of
    # thousands of frame rows + a full lineage SVG render), so the server callback
    # returns nothing until it finishes and a successful-but-slow run reads as
    # broken. This clientside callback fires the instant the button is clicked to
    # show progress text + a button spinner immediately; the server callback below
    # overwrites both once the work completes.
    clientside_callback(
        "(n) => (n && n > 0) ? ['Generating QC report…', true] : "
        "[window.dash_clientside.no_update, window.dash_clientside.no_update]",
        Output("dv-lineage-qc-status", "children", allow_duplicate=True),
        Output("dv-lineage-qc-export-btn", "loading", allow_duplicate=True),
        Input("dv-lineage-qc-export-btn", "n_clicks"),
        prevent_initial_call=True,
    )

    @callback(
        Output("dv-lineage-qc-status", "children"),
        Output("dv-lineage-qc-export-btn", "loading"),
        Input("dv-lineage-qc-export-btn", "n_clicks"),
        State("dv-scene", "value"),
        State("dv-lineage-qc-trueiou", "checked"),
        prevent_initial_call=True,
    )
    def _export_lineage_qc(_n, scene, trueiou):
        # Surface ANY failure to the status text (and the log) instead of silently
        # doing nothing — the export used to fail with no message when something
        # downstream raised. The actual traceback lands in the JSONL via log.exception.
        # The second return value clears the button spinner set by the clientside
        # callback above, whether the export succeeds or raises.
        if not cfg.project_root:
            return "Open a project first.", False
        try:
            return _lineage_qc_export(scene, trueiou), False
        except Exception as exc:  # report to the user, never silently fail
            log.exception("[DV] lineage QC export failed")
            return f"Export failed: {type(exc).__name__}: {exc}", False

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

    # F17: "Select zone" reads the x/y/z RangeSliders into a 3D bounding box and sets
    # dv-tracks to the tracks whose centroid falls inside it (store.tracks_in_zone),
    # cross-filtering every plot; the selection is also pushed to napari.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input("dv-zone-select", "n_clicks"),
        State("dv-zone-x", "value"),
        State("dv-zone-y", "value"),
        State("dv-zone-z", "value"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _select_zone(_n, x_range, y_range, z_range, scene):
        bounds = assemble_zone_bounds(x_range, y_range, z_range)
        ids = store.tracks_in_zone(bounds, scene=_normalize_dropdown(scene))
        if not ids:
            return no_update
        # Cross-filter only — the zone selection no longer launches napari.
        return [str(t) for t in ids]

    @callback(
        Output("dv-napari-btn", "n_clicks"),
        Input("dv-napari-btn", "n_clicks"),
        State("dv-chart", "selectedData"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _send_to_napari(_n, selected, scene):
        _cb_log("_send_to_napari")
        track_ids = selection_to_track_ids(selected)
        _push_to_napari(cfg, scene, track_ids)
        return 0

    # A DOUBLE-click on a data point launches/focuses napari for THAT point (single
    # clicks only filter). The clientside dblclick listener writes {panel, n} to
    # dv-napari-dblclick; the panel's clickData (set by the preceding click) gives
    # the point. Primary chart vs an extra panel are resolved by the panel id.
    @callback(
        Output("dv-napari-dblclick-sink", "data"),
        Output("dv-dblclick-highlight", "data"),
        Input("dv-napari-dblclick", "data"),
        State("dv-chart", "clickData"),
        State("dv-x", "value"),
        State({"type": "dv-panel-graph", "panel": ALL}, "clickData"),
        State({"type": "dv-panel-graph", "panel": ALL}, "id"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _napari_on_dblclick(sig, chart_click, x_field, panel_clicks, panel_ids, scene):
        _dblclick_diag(cfg, f"_napari_on_dblclick FIRED: sig={sig} chart_clickData_is_None={chart_click is None}")
        if not sig:
            return no_update, no_update
        panel = sig.get("panel")
        # Resolve the clicked point from whichever panel fired. The highlight is the
        # SAME {track_id, timepoint} regardless of which plot was double-clicked — it
        # is cast to EVERY plot by apply_dblclick_highlight, which re-locates the
        # point in each plot's own axes. (x_field=None for an extra panel: its
        # timepoint comes from the point's customdata[1].)
        if panel == PRIMARY_CHART_PANEL_ID:
            click, xf = chart_click, x_field
        else:
            click, xf = panel_click_payload(panel, panel_ids, panel_clicks), None
        track_id, timepoint = click_to_track_and_timepoint(click, xf)
        highlight = build_dblclick_highlight(click, xf)
        _dblclick_diag(cfg, f"_napari_on_dblclick resolved: panel={panel} track={track_id} tp={timepoint}")
        if track_id is None:
            return no_update, no_update
        _push_to_napari(cfg, scene, [int(track_id)], timepoint=timepoint, zoom=True, select_cell=True)
        return no_update, highlight

    # F31: a box/lasso selection on the MAIN chart cross-filters every panel — set
    # the shared dv-tracks to the lassoed track(s) and push them to napari. With
    # dragmode="select" a single point CLICK also fires selectedData, so we act
    # only on a GENUINE multi-track box/lasso (>1 distinct track); a single-point
    # focus is left to _isolate_on_click (which adds the clicked timepoint + zoom).
    # An empty lasso is guarded (no_update) so it never blanks every plot.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input("dv-chart", "selectedData"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _on_select(selected, scene):
        _cb_log("_on_select")
        track_ids = selection_to_track_ids(selected)
        if len(track_ids) <= 1:
            return no_update
        # Cross-filter only — a lasso/box selection no longer launches napari.
        return [str(t) for t in track_ids]

    # F31: a box/lasso selection on ANY EXTRA palette panel (scatter/line/trellis/
    # scatter3d/lineage) cross-filters every panel — its lassoed track(s) become the
    # shared dv-tracks and are pushed to napari. Empty selections are guarded so a
    # stray empty lasso never blanks all the plots.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input({"type": "dv-panel-graph", "panel": ALL}, "selectedData"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _on_panel_select(selections, scene):
        _cb_log("_on_panel_select")
        trigger = ctx.triggered[0] if ctx.triggered else None
        selected = trigger.get("value") if isinstance(trigger, dict) else None
        track_ids = selection_to_track_ids(selected)
        if not track_ids:
            return no_update
        # Cross-filter only — napari is driven by a double-click.
        return [str(t) for t in track_ids]

    # F57: clicking a single POINT in ANY extra palette panel (line / scatter /
    # line+markers / trellis / scatter3d) isolates that track — set the shared
    # dv-tracks to the clicked track id and push it to napari (the backend
    # clickmode="event+select" fix makes trellis/scatter3d single clicks emit
    # clickData). Extra panels are read-only, so unlike the main chart this maps
    # straight to the clicked track without the click-timepoint zoom; the scatter3d
    # focus is handled separately by _focus_lineage_from_panel. An empty/unmatched
    # click is guarded (no_update) so it never blanks every plot.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input({"type": "dv-panel-graph", "panel": ALL}, "clickData"),
        State("dv-scene", "value"),
        State({"type": "dv-panel-graph", "panel": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _isolate_on_panel_click(clicks, scene, graph_ids):
        _cb_log("_isolate_on_panel_click")
        trigger = ctx.triggered_id
        panel = trigger.get("panel") if isinstance(trigger, dict) else None
        track_ids = panel_click_to_track_ids(panel, graph_ids, clicks)
        if not track_ids:
            return no_update
        # Filter only — napari is driven by a double-click (not a single click).
        return [str(t) for t in track_ids]

    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input("dv-chart", "clickData"),
        State("dv-scene", "value"),
        State("dv-x", "value"),
        prevent_initial_call=True,
    )
    def _isolate_on_click(click, scene, x_field):
        # A SINGLE click isolates that track in the plots (set dv-tracks) but does
        # NOT launch/focus napari — so the user can freely select/filter. napari is
        # driven only by a DOUBLE-click (see _napari_on_dblclick) or the explicit
        # "Send to napari" button.
        track_id, _timepoint = click_to_track_and_timepoint(click, x_field)
        _dblclick_diag(
            cfg, f"_isolate_on_click FIRED: clickData_is_None={click is None} track={track_id} tp={_timepoint}"
        )
        if track_id is None:
            return no_update
        return [str(track_id)]

    # F28: clicking a point in the scatter3d panel focuses the lineage panel on that
    # track — store the clicked track id in dv-lineage-focus so the lineage figure
    # callback zooms to its parent/daughter subtree. Only the scatter3d chart type
    # drives the focus (a 2D click is the click-isolate gesture above); the focus is
    # simply stored when the lineage panel isn't shown, applied once it is. This is
    # additive to _isolate_on_click — a scatter3d click BOTH selects the track AND
    # sets the lineage focus (separate, non-conflicting outputs).
    @callback(
        Output("dv-lineage-focus", "data", allow_duplicate=True),
        Input("dv-chart", "clickData"),
        State("dv-chart-type", "value"),
        prevent_initial_call=True,
    )
    def _focus_lineage_from_scatter3d(click, chart_type):
        if chart_type != "scatter3d":
            return no_update
        track_id = scatter3d_click_to_track(click)
        if track_id is None:
            return no_update
        return track_id

    # F28: a click on an EXTRA scatter3d panel likewise focuses the lineage on the
    # clicked track. Extra panels are read-only, so their clickData maps straight to
    # a focus (no click-isolate). Guarded against empty/typeless clicks.
    @callback(
        Output("dv-lineage-focus", "data", allow_duplicate=True),
        Input({"type": "dv-panel-graph", "panel": ALL}, "clickData"),
        State("dv-panels", "data"),
        State({"type": "dv-panel-graph", "panel": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _focus_lineage_from_panel(_clicks, panels, graph_ids):
        trigger = ctx.triggered_id
        if not isinstance(trigger, dict):
            return no_update
        panel_id = str(trigger.get("panel"))
        if panel_type_map(panels).get(panel_id) != "scatter3d":
            return no_update
        # Find the clicked panel's clickData payload by matching its id.
        click = None
        for gid, value in zip(graph_ids or [], _clicks or [], strict=False):
            if str(gid.get("panel")) == panel_id:
                click = value
                break
        track_id = scatter3d_click_to_track(click)
        if track_id is None:
            return no_update
        return track_id

    # F6: "Add neighbours" expands the current track selection with the K
    # spatially-nearest tracks (KNN on per-track centroids). The expanded set is
    # written back to dv-tracks (cross-filtering every plot) and pushed to napari.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Input("dv-nn-add", "n_clicks"),
        State("dv-tracks", "value"),
        State("dv-nn-k", "value"),
        State("dv-scene", "value"),
        prevent_initial_call=True,
    )
    def _add_nearest_neighbours(_n, tracks, k, scene):
        seeds = [int(t) for t in (tracks or [])]
        if not seeds:
            return no_update
        kk = int(k) if k and k > 0 else 5
        neighbours: list[int] = []
        for seed in seeds:
            neighbours.extend(store.nearest_neighbor_tracks(seed, k=kk, scene=scene))
        expanded = merge_track_selection(tracks, neighbours)
        # Cross-filter only — adding neighbours no longer launches napari.
        return expanded

    # F6 (reverse channel): poll selection.json so a selection made in the napari
    # 3D viewer drives the dashboard plots. When napari writes a NEW selection
    # (seq advanced), apply those track ids to dv-tracks (which cross-filters all
    # plots). The seq store guards against re-applying an already-handled command.
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Output("dv-napari-seq", "data"),
        Input("dv-napari-poll", "n_intervals"),
        State("dv-napari-seq", "data"),
        prevent_initial_call=True,
    )
    def _poll_napari_selection(_n, last_seq):
        if not cfg.project_root or not cfg.session_id:
            return no_update, last_seq
        from bfs2.visualization import ipc

        command = ipc.read_selection(cfg.project_root, cfg.session_id)
        ids, new_seq = apply_incoming_selection(command, int(last_seq or 0))
        if ids is None:
            # No new selection: keep dv-tracks but advance the seq past any
            # non-selection command so it isn't re-read every interval.
            return no_update, new_seq
        return ids, new_seq

    # F7/F28/F37: render the interactive lineage tree for the current scene,
    # highlighting the currently-selected track group AND framing the view. F41:
    # when a scatter3d point was clicked (dv-lineage-focus) that single track's
    # subtree takes precedence (focus_track); with an EXPLICIT track filter the view
    # frames exactly that group's parent+daughter subtrees; with NO track filter
    # focus_tracks=None so the FULL tree is fitted and zoomable. The focus is stored
    # even when the lineage panel isn't shown, so switching back applies it.
    @callback(
        Output("dv-lineage", "figure"),
        Input("dv-scene", "value"),
        Input("dv-tracks", "value"),
        Input("dv-lineage-focus", "data"),
        # F35: re-fire on a unified-grid rebuild so the singleton dv-lineage graph
        # re-seeds after its DOM node is recreated and never goes blank.
        Input("dv-panels", "data"),
        # F37: re-fit when "Reset zoom" is clicked, and re-fire after a classifier
        # rebuild so the lineage tracks the active scene's lineage.
        Input("dv-lineage-reset", "n_clicks"),
        Input("dv-store-rev", "data"),
        # F54: the active X-units toggle + minutes-per-frame interval relabel/scale
        # the lineage Y axis (Time (min)/Time (h)) to match the chart X.
        Input("dv-x-units", "value"),
        # Full tree vs parent → daughters: a mode switch re-frames, and the full-tree
        # view highlights the clicked track's ancestry / lays out only its tree on a
        # large forest.
        Input("dv-lineage-view", "value"),
        State("dv-interval-min", "value"),
        State("dv-lineage-clicked", "data"),
    )
    def _update_lineage(
        scene, tracks, focus_track, _panels, _reset, _store_rev, x_units, mode, interval_min, last_click
    ):
        from bfs2.analytics.lineage import build_lineage_tree_figure, load_lineage, load_track_time_spans

        graph = load_lineage(cfg.project_root or ".", scene)
        highlight = [int(t) for t in (tracks or [])]
        # F41: with an EXPLICIT track filter, frame exactly that group's subtrees;
        # with NO filter, focus_tracks=None so the FULL tree is fitted and zoomable
        # (the prior seeding to the capped plotted set ≈ the whole tree never framed
        # a clicked subtree and never opened cleanly on the full tree).
        focus_tracks = lineage_focus_tracks(highlight)
        path_tracks = lineage_path_tracks(mode, last_click, tracks, graph)
        graph = lineage_render_graph(mode, graph, focus_tracks)
        # F20: real timepoint spans make the dendrogram match the napari SVG export
        # (Y axis = timepoint); absent, the builder falls back to generation rows.
        time_spans = load_track_time_spans(cfg.project_root or ".", scene)
        focus = int(focus_track) if focus_track is not None else None
        # F50/F51: cheap per-track volume + at-division conservation dict queries
        # feed the node tooltips (volume µm³, (D1+D2)/P ratio). F54: the X-units
        # toggle + interval scale the timepoint Y axis to minutes/hours.
        volumes = store.track_volumes(scene)
        conservation = store.division_volume_conservation(graph, scene)
        # F59: the dividing parent's volume at its LAST timepoint (just before it
        # divides) feeds the parent node's "volume before division = … µm³" tooltip.
        predivision = store.parent_predivision_volumes(graph, scene)
        x_time_unit, _ = x_units_to_chart(x_units)
        x_interval = chart_interval_min(x_units, interval_min)
        # M2: persist the user's manual zoom across incidental reruns by keying
        # uirevision to the scene; "Reset zoom" bumps the token so the fitted
        # ranges re-apply. The X-units (frames/min/hours) + interval are also keyed
        # in: a units change rescales the Y axis, so a stable uirevision would
        # otherwise preserve the prior pan/zoom window in the OLD units (a stale,
        # wrong-scale view); changing them re-fits to the rescaled data (v6-MED).
        # F64: the FOCUS (clicked node / selected tracks) is ALSO keyed in. Plotly
        # IGNORES a new axis range while uirevision is unchanged, so without this a
        # node click set the framed range but the view stayed put and the focused
        # subtree landed off-screen. Encoding the focus makes uirevision change on a
        # genuine focus change (re-applying the frame) yet stay stable across
        # incidental reruns (preserving manual zoom).
        focus_key = focus if focus is not None else ",".join(str(t) for t in sorted(highlight))
        # The view mode is part of it too: a mode switch that leaves the selection unchanged must
        # still apply the mode's fitted range rather than keep the previous zoom.
        uirev = f"{scene}:{int(_reset) if _reset else 0}:{x_units}:{x_interval}:{focus_key}:{mode}"
        # F58: force the fitted focus ranges ONLY on a GENUINE focus change (scene,
        # a new track selection, a scatter3d focus, or "Reset zoom"); on incidental
        # reruns (dv-store-rev / dv-panels / X-units relabel) pass fit_focus=False so
        # no explicit range is set and the user's manual zoom/pan persists — letting
        # them freely zoom OUT instead of snapping back to one level.
        fit_focus = lineage_should_fit(ctx.triggered_id)
        return build_lineage_tree_figure(
            graph,
            highlight=highlight,
            title=None,
            time_spans=time_spans,
            focus_track=focus,
            focus_tracks=focus_tracks,
            volumes=volumes,
            conservation=conservation,
            predivision_volumes=predivision,
            x_time_unit=x_time_unit,
            x_time_interval_min=x_interval,
            uirevision=uirev,
            fit_focus=fit_focus,
            path_tracks=path_tracks,
            # F64: when FOCUSED (a track filter / clicked-node group), fit the figure
            # to the panel so the framed subtree FILLS the viewport (and is centered);
            # with no focus, stay self-sized so a dense tree scrolls uncompressed.
            fill=focus is not None or bool(focus_tracks),
        )

    # F7/F20/F21: clicking a lineage node — OR box/lasso selecting nodes — loads
    # those tracks' parent + daughter group into dv-tracks. "Clear lineage" resets
    # to ALL tracks. The lineage selection is made NON-GATING and crash-proof:
    #   * the derived group is intersected with the tracks that ACTUALLY exist in
    #     the scene (store.track_ids) so a graph-only id can't gate every plot;
    #   * an empty / no-data intersection leaves dv-tracks UNCHANGED (no_update)
    #     instead of blanking every plot to "no data for the current selection".
    # With no lineage interaction (or after Clear), dv-tracks isn't driven by
    # lineage at all, so ALL tracks show everywhere.
    # The dv-lineage-view mode decides the group: parent + daughters (default) or
    # the clicked track's whole tree. A mode switch regroups the last clicked
    # track(s) while their selection is still the active one (lineage_reselect).
    @callback(
        Output("dv-tracks", "value", allow_duplicate=True),
        Output("dv-lineage-clicked", "data"),
        Input("dv-lineage", "clickData"),
        Input("dv-lineage", "selectedData"),
        Input("dv-lineage-clear", "n_clicks"),
        Input("dv-lineage-view", "value"),
        State("dv-scene", "value"),
        State("dv-lineage-clicked", "data"),
        State("dv-tracks", "value"),
        prevent_initial_call=True,
    )
    def _lineage_select(click, selected, _clear, mode, scene, last_click, tracks):
        # Clear: release any lineage isolation -> all tracks (empty selection).
        if ctx.triggered_id == "dv-lineage-clear":
            return [], None
        from bfs2.analytics.lineage import load_lineage

        graph = load_lineage(cfg.project_root or ".", scene)
        if ctx.triggered_id == "dv-lineage-view":
            seeds = [int(t) for t in (last_click or {}).get("seeds") or []]
            group = [str(t) for t in lineage_reselect(mode, last_click, tracks, graph) or []]
        else:
            # REVIEW-MED1: a CLICK and a LASSO on the lineage figure BOTH have
            # ctx.triggered_id == "dv-lineage", so keying off triggered_id alone made a
            # single-node click AFTER a lasso replay the STALE lasso group (selectedData
            # still held the prior lasso). Disambiguate on the property that actually
            # fired (prop_id ends in ".clickData" vs ".selectedData") so a click uses
            # the clicked node and a lasso uses the lasso set.
            prop_id = ctx.triggered[0]["prop_id"] if ctx.triggered else ""
            if prop_id.endswith(".selectedData"):
                seeds = selection_to_track_ids(selected)
                group = lineage_selection_to_group(selected, graph, mode)
            else:
                seeds = selection_to_track_ids(click)[:1]
                group = lineage_click_to_group(click, graph, mode)
        resolved = resolve_lineage_selection(group, store.track_ids(scene))
        if resolved is None:
            # Empty / no-data group: keep the current selection rather than blank
            # every plot (F21).
            return no_update, no_update
        # Cross-filter only — a lineage click no longer launches napari.
        return resolved, {"seeds": seeds, "tracks": resolved}

    # F33: RETAIN the lasso/box selection. The moment a box/lasso selection is made
    # on the chart, capture the selected (x, y) points into dv-fit-selection so BOTH
    # fit buttons later operate on the SAME points — even after the figure re-renders
    # and clears selectedData. Empty/cleared selections empty the retained store.
    @callback(
        Output("dv-fit-selection", "data"),
        Input("dv-chart", "selectedData"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        prevent_initial_call=True,
    )
    def _retain_fit_selection(selected, x_field, y):
        primary_y = (y or [None])[0] if isinstance(y, list) else y
        xs, ys = selection_xy(selected, x_field, primary_y)
        # F76: a chart RE-RENDER fires this callback with empty selectedData, which
        # would otherwise wipe the retained points before the user can re-fit. Only
        # OVERWRITE on a genuine (non-empty) new selection; an empty payload keeps
        # the prior retained selection so Clear-fit + re-fit reuses the same points.
        if not xs:
            return no_update
        # F75: also retain the per-point FRAME (customdata[1]) for a timepoint X, so
        # a units toggle can rescale frames -> the new units at fit time instead of
        # re-using the stale plotted x captured in the old units.
        frames = _selection_frames(selected)
        return {"xs": xs, "ys": ys, "frames": frames}

    # F33/F34: "Fit linear" / "Fit exponential" fit the RETAINED selection (not a
    # fresh, possibly-empty selectedData read) so the same points can be re-fit by
    # both models and compared together. The result is upserted into the fit LIST
    # (one entry per model). "Clear fit" empties the list. F32: the fit reports
    # physical units — "min" on the X axis when minutes scaling is on, and the Y
    # column's unit (um^3 for the volume column) — so e.g. a volume-vs-time slope
    # reads um^3/min. The chart callback overlays the fit(s) with in-plot stats.
    @callback(
        Output("dv-fit-store", "data"),
        Input("dv-fit-linear", "n_clicks"),
        Input("dv-fit-exp", "n_clicks"),
        Input("dv-fit-clear", "n_clicks"),
        # F75: a Frames<->Minutes<->Hours toggle (or interval edit) must RE-FIT so the
        # slope + units aren't stale — these are Inputs, not State, so they re-fire.
        Input("dv-x-units", "value"),
        Input("dv-interval-min", "value"),
        State("dv-fit-selection", "data"),
        State("dv-fit-store", "data"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        prevent_initial_call=True,
    )
    def _fit_regression(_lin, _exp, _clear, x_units, interval_min, retained, fits, x_field, y):
        trig = ctx.triggered_id
        if trig == "dv-fit-clear":
            return []
        fits = fits or []
        units_change = trig in ("dv-x-units", "dv-interval-min")
        # F75: a units change re-fits the EXISTING models; with no current fit there
        # is nothing to recompute (don't fit on an idle units toggle).
        live = [f for f in fits if not f.get("error")]
        if units_change and not live:
            return no_update
        retained = retained or {}
        ys = retained.get("ys") or []
        frames = retained.get("frames") or []
        primary_y = (y or [None])[0] if isinstance(y, list) else y
        # F75: for a timepoint X, derive xs from the retained FRAMES scaled to the
        # CURRENT units (frames/minutes/hours) so a re-fit tracks the toggle; other
        # X axes use the stored plotted x (units don't apply).
        if x_field == "timepoint" and frames and len(frames) == len(ys) and all(f is not None for f in frames):
            scale = x_units_scale(x_units, interval_min)
            xs = [float(f) * scale for f in frames]
        else:
            xs = retained.get("xs") or []
        # F49: the slope's X unit ("min"/"h") follows the X-units toggle, but ONLY
        # when the X axis is a timepoint actually scaled to real time (an interval
        # is set). Frames (or no interval) => None (a bare, dimensionless slope).
        _, regression_x_unit = x_units_to_chart(x_units)
        x_unit = regression_x_unit if (x_field == "timepoint" and chart_interval_min(x_units, interval_min)) else None
        y_unit = y_unit_for_column(primary_y) or None
        if units_change:
            # Re-fit every existing (non-error) model on the retained selection in
            # the new units, preserving which models were shown.
            new_fits: list = []
            for f in live:
                new_fits = upsert_fit(
                    new_fits, run_regression_fit(f.get("model"), xs, ys, x_unit=x_unit, y_unit=y_unit)
                )
            return new_fits or no_update
        model = "linear" if trig == "dv-fit-linear" else "exponential"
        result = run_regression_fit(model, xs, ys, x_unit=x_unit, y_unit=y_unit)
        # An error fit (e.g. empty selection) never wipes existing valid overlays:
        # keep prior fits when any exist; otherwise surface the lone error so the
        # status line explains why nothing was fit. _overlay_fits skips errors.
        if result.get("error"):
            return (fits or None) or [result]
        return upsert_fit(fits, result)

    # F34: surface the latest fit's status (error message, else a compact summary)
    # in the slim fit-controls line — the in-plot annotation carries the full stats.
    @callback(
        Output("dv-fit-status", "children"),
        Input("dv-fit-store", "data"),
    )
    def _render_fit_status(fits):
        fits = fits or []
        if not fits:
            return (
                "Box/lasso-select points on the chart, then fit a curve (linear and "
                "exponential can be compared on the SAME selection)."
            )
        errors = [str(f.get("error")) for f in fits if f.get("error")]
        if errors and not any(not f.get("error") for f in fits):
            return errors[-1]
        models = ", ".join(str(f.get("model", "fit")) for f in fits if not f.get("error"))
        return f"Showing {models} fit(s) in the plot — see the corner annotation for R², equation and units."

    # ----------------------------------------------- right-click metadata menu
    # APPROACH (documented per the task): the figure builder's rich hovertemplate is
    # the GUARANTEED baseline — hovering any point shows track/timepoint/class/value.
    # ON TOP of that, right-click shows the LAST hovered point's metadata in a small
    # floating panel: a point-accurate native contextmenu->nearest-point hit-test is
    # impractical clientside, so we track the last hoverData in dv-last-hover (the
    # server callback below) and a clientside contextmenu handler on the chart
    # preventDefaults the browser menu and shows our panel (positioned at the cursor)
    # populated from that last point's customdata. Right-click anywhere over the chart
    # reads the most-recently-hovered point.
    @callback(
        Output("dv-last-hover", "data"),
        Input("dv-chart", "hoverData"),
        prevent_initial_call=True,
    )
    def _track_last_hover(hover):
        # Stash the hovered point's customdata row (track_id, timepoint, class, value)
        # so a subsequent right-click can render it in the metadata panel.
        points = (hover or {}).get("points") or []
        if not points or not isinstance(points[0], dict):
            return no_update
        return points[0].get("customdata")

    @callback(
        Output("dv-context-meta", "children"),
        Input("dv-last-hover", "data"),
    )
    def _render_context_menu(customdata):
        pairs = metadata_pairs(customdata)
        if not pairs:
            return [dmc.Text("Hover a point, then right-click", size="xs", c="dimmed")]
        rows = [
            dmc.Group(
                [
                    dmc.Text(f"{label}:", size="xs", c="dimmed", fw=600),
                    dmc.Text(value, size="xs"),
                ],
                gap="xs",
                justify="space-between",
                wrap="nowrap",
            )
            for label, value in pairs
        ]
        return [dmc.Stack(rows, gap=2)]

    # F5/F67: turn a right-click on ANY panel into the floating config + metadata
    # panel at the cursor (preventing the browser's default menu); a left-click
    # OUTSIDE the menu hides it.
    #
    # The PRIOR handler bound a contextmenu listener to the OUTER #dv-chart div,
    # which Dash re-renders (replacing the inner Plotly node) on every figure update
    # — the listener went stale. F67 also needs the menu to open on EVERY panel and
    # to know WHICH panel was clicked. So this version uses ONE document-level
    # DELEGATED contextmenu listener (bound once, never stale): on right-click it
    #   * walks up from the event target to the closest panel's dcc.Graph node
    #     (the primary #dv-chart, or a {"type":"dv-panel-graph","panel":id} node),
    #   * resolves that panel id (PRIMARY_CHART_PANEL_ID for the primary chart),
    #   * publishes it into dv-ctx-panel via set_props (the config callbacks edit
    #     THAT panel), and positions + shows the menu at the cursor.
    # A left-click closes the menu UNLESS it lands inside the menu (so the config
    # controls stay interactive).
    clientside_callback(
        """
        function(_fig, _children) {
            const menu = document.getElementById('dv-context-menu');
            if (!menu) { return window.dash_clientside.no_update; }
            const PRIMARY = '__PRIMARY_CHART_PANEL_ID__';
            function panelIdFromNode(node) {
                // Primary chart graph node.
                if (node.closest('#dv-chart')) { return PRIMARY; }
                // Extra panel graph: dcc.Graph id is the stringified pattern dict.
                let el = node;
                while (el && el !== document.body) {
                    const id = el.id;
                    if (id && id.charAt(0) === '{') {
                        try {
                            const parsed = JSON.parse(id);
                            if (parsed && parsed.type === 'dv-panel-graph') {
                                return String(parsed.panel);
                            }
                        } catch (e) { /* not a pattern id */ }
                    }
                    el = el.parentElement;
                }
                return null;
            }
            if (!window.__bfsCtxMenuBound) {
                window.__bfsCtxMenuBound = true;
                // Close on a left-click OUTSIDE the menu (clicks inside drive the
                // config controls and must not dismiss it). Mantine Select/MultiSelect
                // render their option list in a body PORTAL (outside #dv-context-menu),
                // so a click on an option is "outside" the menu — keep the menu open
                // for those so picking an X/Y/Color value actually applies instead of
                // dismissing the menu before the Select's onChange fires.
                const DROPDOWN_SEL =
                    '[data-combobox-dropdown],.mantine-Combobox-dropdown,.mantine-Popover-dropdown,' +
                    '[role="listbox"],[role="option"],[data-combobox-option]';
                document.addEventListener('click', function(ev) {
                    if (menu.contains(ev.target)) { return; }
                    if (ev.target.closest && ev.target.closest(DROPDOWN_SEL)) { return; }
                    menu.style.display = 'none';
                });
                // NOTE: the double-click->napari trigger is intentionally NOT a DOM
                // 'dblclick' listener. Plotly consumes the double-click on the plot
                // area (its built-in axis autoscale/reset), so a document-level
                // 'dblclick' never fires for clicks on a point. The double-click is
                // detected instead from two clickData events on the SAME point in
                // quick succession — the signal Plotly DOES emit — in the
                // _dv_dblclick_from_clickdata clientside callback below.
                document.addEventListener('contextmenu', function(ev) {
                    const panel = panelIdFromNode(ev.target);
                    if (!panel) { return; }  // right-click off any panel: native menu.
                    ev.preventDefault();
                    window.dash_clientside.set_props('dv-ctx-panel', {data: panel});
                    const pad = 8;
                    menu.style.display = 'block';
                    const w = menu.offsetWidth || 220;
                    const h = menu.offsetHeight || 200;
                    let x = ev.clientX + pad;
                    let y = ev.clientY + pad;
                    if (x + w > window.innerWidth) { x = Math.max(pad, ev.clientX - w - pad); }
                    if (y + h > window.innerHeight) { y = Math.max(pad, ev.clientY - h - pad); }
                    menu.style.left = x + 'px';
                    menu.style.top = y + 'px';
                });
            }
            return window.dash_clientside.no_update;
        }
        """.replace("__PRIMARY_CHART_PANEL_ID__", PRIMARY_CHART_PANEL_ID),
        Output("dv-context-menu", "id"),
        Input("dv-chart", "figure"),
        Input("dv-context-menu", "children"),
    )

    # Double-click->napari trigger for the PRIMARY chart. Plotly consumes the DOM
    # 'dblclick' on the plot area, so a document listener never fires for a point
    # double-click (root cause of the regression). Instead we detect two clickData
    # events on the SAME point within 500 ms — the signal Plotly DOES emit on each
    # click — and write dv-napari-dblclick, which fires _napari_on_dblclick (it then
    # reads dv-chart.clickData, i.e. the just-clicked point, and focuses napari).
    clientside_callback(
        """
        function(clickData) {
            if (!clickData || !clickData.points || !clickData.points.length) {
                return window.dash_clientside.no_update;
            }
            var p = clickData.points[0];
            var key = [p.curveNumber, p.pointNumber, p.pointIndex, p.x, p.y].join(':');
            var now = Date.now();
            var st = window.__bfsDvClick || {t: 0, key: null, n: 0};
            if (key === st.key && (now - st.t) < 500) {
                var n = (st.n || 0) + 1;
                window.__bfsDvClick = {t: 0, key: null, n: n};  // reset: a 3rd click is a fresh single
                return {panel: '__PRIMARY_CHART_PANEL_ID__', n: n};
            }
            window.__bfsDvClick = {t: now, key: key, n: (st.n || 0)};
            return window.dash_clientside.no_update;
        }
        """.replace("__PRIMARY_CHART_PANEL_ID__", PRIMARY_CHART_PANEL_ID),
        Output("dv-napari-dblclick", "data"),
        Input("dv-chart", "clickData"),
        prevent_initial_call=True,
    )

    # Sibling double-click detector for the EXTRA panels (the detector above only
    # watches the primary dv-chart). Same two-clicks-within-500ms rule on each
    # panel's clickData, keyed by panel id (resolved from the triggered prop_id), so
    # a double-click on ANY panel fires dv-napari-dblclick -> napari focus + the
    # cast-to-all-plots highlight. allow_duplicate: shares the Output with the
    # primary detector.
    clientside_callback(
        """
        function(clickDatas) {
            var ctx = window.dash_clientside.callback_context;
            var trig = ctx && ctx.triggered && ctx.triggered[0];
            if (!trig || !trig.value) { return window.dash_clientside.no_update; }
            var panel = null;
            try {
                var idStr = trig.prop_id.slice(0, trig.prop_id.lastIndexOf('.'));
                panel = String(JSON.parse(idStr).panel);
            } catch (e) { return window.dash_clientside.no_update; }
            var cd = trig.value;
            if (!cd || !cd.points || !cd.points.length) { return window.dash_clientside.no_update; }
            var p = cd.points[0];
            var key = panel + ':' + [p.curveNumber, p.pointNumber, p.pointIndex, p.x, p.y].join(':');
            var now = Date.now();
            var st = window.__bfsPanelClick || {t: 0, key: null, n: 0};
            if (key === st.key && (now - st.t) < 500) {
                var n = (st.n || 0) + 1;
                window.__bfsPanelClick = {t: 0, key: null, n: n};
                return {panel: panel, n: n};
            }
            window.__bfsPanelClick = {t: now, key: key, n: (st.n || 0)};
            return window.dash_clientside.no_update;
        }
        """,
        Output("dv-napari-dblclick", "data", allow_duplicate=True),
        Input({"type": "dv-panel-graph", "panel": ALL}, "clickData"),
        prevent_initial_call=True,
    )

    # F67: when the right-click target panel changes (set by the clientside handler
    # above), POPULATE the config controls with that panel's current config so the
    # menu reflects what it's editing. The primary chart's axes come from the rail
    # controls when its model fields are unset, so this reads the live global X/Y/
    # Color as the fallback for the primary's empty fields.
    @callback(
        Output("dv-ctx-type", "value"),
        Output("dv-ctx-x", "value"),
        Output("dv-ctx-y", "value"),
        Output("dv-ctx-color", "value"),
        Output("dv-ctx-xbin-mode", "value"),
        Output("dv-ctx-xbin-val", "value"),
        Output("dv-ctx-ybin-mode", "value"),
        Output("dv-ctx-ybin-val", "value"),
        Input("dv-ctx-panel", "data"),
        State("dv-panels", "data"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        State("dv-chart-type", "value"),
        prevent_initial_call=True,
    )
    def _populate_ctx_config(panel_id, panels, gx, gy, gcolor, gtype):
        if not panel_id:
            return (no_update,) * 8
        defaults = global_panel_defaults(gx, gy, _normalize_dropdown(gcolor))
        cfg_map = panel_config_map(normalize_panels(panels, defaults))
        pcfg = cfg_map.get(str(panel_id), {})
        # The primary chart's model type is the reserved sentinel; show the rail
        # chart type unless the menu has set a real chart type on it.
        ptype = pcfg.get("type")
        chart_type = ptype if ptype in CHART_TYPES else gtype
        # Show the EFFECTIVE axes: a panel's own x/y when set, else the live rail
        # values (matching _render_extra_panels' fallback) so the menu reflects what
        # the panel actually plots rather than blanks.
        y_val = pcfg.get("y") or gy
        if isinstance(y_val, str):
            y_val = [y_val] if y_val else []
        x_bin = pcfg.get("x_bin") or dict(NO_BIN)
        y_bin = pcfg.get("y_bin") or dict(NO_BIN)
        return (
            chart_type,
            pcfg.get("x") or gx,
            y_val or [],
            pcfg.get("color_by") or NONE_OPTION,
            x_bin.get("mode", "none"),
            x_bin.get("value"),
            y_bin.get("mode", "none"),
            y_bin.get("value"),
        )

    # The right-click menu's "Unselected centroids (3D)" controls mirror the rail
    # controls (dv-3d-show-unselected / dv-3d-unselected-opacity), which is what
    # _update_chart reads for the scatter3d grey overlay. Seed the menu controls
    # from the rail when the menu opens (a panel change), and write the rail when
    # the menu controls change — so the scatter3d overlay can be toggled from the
    # plot's own menu. (Seeding only on menu-open avoids a sync feedback loop.)
    @callback(
        Output("dv-ctx-show-unselected", "checked"),
        Output("dv-ctx-unselected-opacity", "value"),
        Input("dv-ctx-panel", "data"),
        State("dv-3d-show-unselected", "checked"),
        State("dv-3d-unselected-opacity", "value"),
        prevent_initial_call=True,
    )
    def _seed_ctx_unselected(panel_id, show, opacity):
        if not panel_id:
            return no_update, no_update
        return bool(show), (opacity if opacity is not None else 0.3)

    @callback(
        Output("dv-3d-show-unselected", "checked", allow_duplicate=True),
        Output("dv-3d-unselected-opacity", "value", allow_duplicate=True),
        Input("dv-ctx-show-unselected", "checked"),
        Input("dv-ctx-unselected-opacity", "value"),
        prevent_initial_call=True,
    )
    def _apply_ctx_unselected(show, opacity):
        return bool(show), (opacity if opacity is not None else 0.3)

    # F67/F68: any change to a config control merges THAT ONE field into the TARGET
    # panel's dv-panels entry (merge_panel_config), so the panel auto-replots.
    # _populate_ctx_config (above) seeds these controls when the target panel
    # changes, which re-fires this callback; merging only the single triggered field
    # and no-op'ing when the merged model is unchanged makes those seed-echoes inert
    # (no spurious replot / no feedback loop). The X/Y bin mode+value pair is merged
    # together (one bin spec) so a mode flip and a value tweak both write the axis.
    @callback(
        Output("dv-panels", "data", allow_duplicate=True),
        Input("dv-ctx-type", "value"),
        Input("dv-ctx-x", "value"),
        Input("dv-ctx-y", "value"),
        Input("dv-ctx-color", "value"),
        Input("dv-ctx-xbin-mode", "value"),
        Input("dv-ctx-xbin-val", "value"),
        Input("dv-ctx-ybin-mode", "value"),
        Input("dv-ctx-ybin-val", "value"),
        State("dv-ctx-panel", "data"),
        State("dv-panels", "data"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        State("dv-chart-type", "value"),
        prevent_initial_call=True,
    )
    def _apply_ctx_config(ctype, cx, cy, ccolor, xmode, xval, ymode, yval, panel_id, panels, gx, gy, gcolor, gtype):
        if not panel_id:
            return no_update
        trig = ctx.triggered_id
        # Build a SINGLE-field edit for the control that fired (the X/Y bin mode and
        # value controls share one axis spec). A foreign trigger is ignored.
        if trig == "dv-ctx-type":
            edit = {"type": ctype}
        elif trig == "dv-ctx-x":
            edit = {"x": cx}
        elif trig == "dv-ctx-y":
            edit = {"y": cy}
        elif trig == "dv-ctx-color":
            edit = {"color_by": _normalize_dropdown(ccolor)}
        elif trig in ("dv-ctx-xbin-mode", "dv-ctx-xbin-val"):
            edit = {"x_bin": {"mode": xmode, "value": xval}}
        elif trig in ("dv-ctx-ybin-mode", "dv-ctx-ybin-val"):
            edit = {"y_bin": {"mode": ymode, "value": yval}}
        else:
            return no_update
        # Normalize FIRST so an old {id,type} entry gets the global defaults before
        # this edit folds in (otherwise editing one field blanks the others on the
        # next replot).
        defaults = global_panel_defaults(gx, gy, _normalize_dropdown(gcolor))
        normalized = normalize_panels(panels, defaults)
        # _populate_ctx_config seeds the controls when the target panel changes,
        # which re-fires this callback with the SEEDED value. Compare the edit
        # against a BASELINE that reflects what populate would have shown and drop
        # the inert echo. For the primary chart the model type is the "chart"
        # sentinel while populate shows the rail chart type, so the baseline pins
        # that rail type — only a GENUINE chart-type change then writes.
        baseline = normalized
        if trig == "dv-ctx-type":
            cur_type = next((p.get("type") for p in normalized if str(p.get("id")) == str(panel_id)), None)
            if cur_type not in CHART_TYPES:
                baseline = merge_panel_config(
                    normalized, str(panel_id), {"type": gtype if gtype in CHART_TYPES else "line"}
                )
        merged = merge_panel_config(normalized, str(panel_id), edit)
        if merged == baseline:
            return no_update
        return merged

    # F11: export the current chart as HTML / PNG / SVG. Each export BOTH writes
    # into <project_root>/visualizations/exports/ (timestamped) AND triggers a
    # browser download; the status line reports the written path. PNG/SVG need the
    # optional kaleido backend and degrade with a clear message when it is absent.
    @callback(
        Output("dv-download", "data"),
        Output("dv-export-status", "children"),
        Input("dv-export-btn", "n_clicks"),
        Input("dv-export-png-btn", "n_clicks"),
        Input("dv-export-svg-btn", "n_clicks"),
        State("dv-chart", "figure"),
        prevent_initial_call=True,
    )
    def _export_figure(_h, _p, _s, figure):
        import time

        fmt = {
            "dv-export-btn": "html",
            "dv-export-png-btn": "png",
            "dv-export-svg-btn": "svg",
        }.get(ctx.triggered_id, "html")
        out_dir = default_export_dir(cfg.project_root or ".")
        basename = f"bfs_data_viewer_{time.strftime('%Y%m%d_%H%M%S')}"
        figure = figure or {}
        if fmt == "html":
            path = export_figure_html(figure, out_dir, basename)
            content = path.read_text(encoding="utf-8")
            return {"content": content, "filename": path.name}, f"Wrote {path}"
        # PNG/SVG via kaleido; export_figure_image returns None when absent.
        path = export_figure_image(figure, out_dir, basename, fmt=fmt)
        if path is None:
            return no_update, f"{fmt.upper()} export needs the optional 'kaleido' package (pip install kaleido)."
        data = path.read_bytes()
        return dcc.send_bytes(data, path.name), f"Wrote {path}"

    # F62: launch the MP4 export in a BACKGROUND daemon thread so the Dash worker
    # (and the pywebview window) stays responsive while the full-volume lattice
    # reads churn. The job streams progress to a per-session status file; enabling
    # the poll Interval below drives the progress/completion UI.
    @callback(
        Output("dv-mp4-status", "children"),
        Output("dv-mp4-poll", "disabled"),
        Input("dv-mp4-btn", "n_clicks"),
        State("dv-scene", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        State("dv-tracks", "value"),
        State("dv-mp4-fps", "value"),
        prevent_initial_call=True,
    )
    def _export_mp4(_n, scene, feature, color_by, tracks, fps):
        import threading

        track_id = _single_track(tracks)
        if track_id is None:
            return "Select exactly one track to export an MP4.", True
        primary = (feature or [None])[0] if isinstance(feature, list) else feature
        status_path = mp4_status_path(cfg.project_root, cfg.session_id)
        # Seed "running" up front so the very first poll tick has something to show
        # even before the job thread writes its first progress update.
        write_mp4_status(status_path, {"state": "running", "done": 0, "total": 0, "track_id": track_id})
        threading.Thread(
            target=run_mp4_export_job,
            args=(status_path, store, cfg, scene, track_id, primary, _normalize_dropdown(color_by)),
            kwargs={"fps": parse_mp4_fps(fps)},
            daemon=True,
        ).start()
        return "Exporting MP4… preparing", False

    # F62: poll the per-session status file while a job runs. On completion send the
    # file to the browser and stop polling; on error surface the real message and
    # stop. While running, just refresh the "frame N/M" progress text.
    @callback(
        Output("dv-download-mp4", "data"),
        Output("dv-mp4-status", "children", allow_duplicate=True),
        Output("dv-mp4-poll", "disabled", allow_duplicate=True),
        Input("dv-mp4-poll", "n_intervals"),
        prevent_initial_call=True,
    )
    def _poll_mp4(_n):
        from dash import dcc as _dcc

        status = read_mp4_status(mp4_status_path(cfg.project_root, cfg.session_id))
        state = status.get("state")
        if state == "done":
            return _dcc.send_file(status["path"]), format_mp4_status(status), True
        if state == "error":
            return no_update, format_mp4_status(status), True
        return no_update, format_mp4_status(status), no_update

    def _classifier_map(clf_ids, clf_vals):
        """Zip the per-panel classifier widget ids+values into a {panel_id: choice} map."""
        return {str(cid.get("panel")): val for cid, val in zip(clf_ids or [], clf_vals or [], strict=False)}

    def _serialize_current_view(
        panels,
        grid_layout,
        controls,
        num_ids,
        num_vals,
        clf_ids=None,
        clf_vals=None,
    ):
        """Serialize the FULL current view into a config (F35/F69).

        The unified panel model (``dv-panels``) now stores EVERY panel — the two
        primary singletons plus the extras — and they all live in the single
        ``dv-grid``, so the panel set and the grid geometry come straight from
        those two States. REVIEW-MED3: the controls dict carries the cat-filter
        VALUES and the QC block, and the per-feature numeric range filters are
        folded in separately. F69: each panel's "Color by classifier" choice lives
        in a separate ``dv-panel-classifier`` widget, so it is folded into the
        panel model (:func:`merge_panel_classifiers`) before serialization so the
        saved/shared view restores every panel's classifier override too.
        """
        merged = merge_panel_classifiers(panels or _default_panels, _classifier_map(clf_ids, clf_vals))
        return serialize_view_config(
            merged,
            grid_layout,
            controls,
            numeric_filters=_collect_numeric_filters(num_ids, num_vals),
        )

    # F12/F24/REVIEW-MED3: preset Save / Delete refresh the Select option list. Save
    # serializes the FULL view config — the panel layout (each panel's plot type +
    # grid position/size) AND the FULL filter/control state (chart controls, the
    # category-filter values, the QC block, and the per-feature numeric ranges) —
    # so a loaded preset reproduces the exact same panels + filtered view.
    @callback(
        Output("dv-preset-select", "data"),
        Output("dv-preset-select", "value"),
        Input("dv-preset-save", "n_clicks"),
        Input("dv-preset-delete", "n_clicks"),
        State("dv-preset-name", "value"),
        State("dv-preset-select", "value"),
        State("dv-panels", "data"),
        State("dv-grid", "currentLayout"),
        State("dv-scene", "value"),
        State("dv-chart-type", "value"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        State("dv-facet", "value"),
        State("dv-marker-size", "value"),
        State("dv-trellis-cols", "value"),
        State("dv-max-tracks", "value"),
        State("dv-tracks", "value"),
        State("dv-class-filter", "value"),
        State("dv-tp-filter", "value"),
        State("dv-conf-filter", "value"),
        State("dv-cat-filter-col", "value"),
        State("dv-cat-filter-vals", "value"),
        State("dv-outlier-factor", "value"),
        State("dv-outlier-direction", "value"),
        State("dv-min-track-length", "value"),
        State("dv-qc-mode", "value"),
        State({"type": "dv-numfilter", "col": ALL}, "value"),
        State({"type": "dv-numfilter", "col": ALL}, "id"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "value"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _manage_presets(
        _save,
        _delete,
        name,
        selected,
        panels,
        grid_layout,
        scene,
        chart_type,
        x,
        y,
        color_by,
        facet_by,
        marker_size,
        trellis_cols,
        max_tracks,
        tracks,
        class_filter,
        tp_filter,
        conf_filter,
        cat_filter_col,
        cat_filter_vals,
        outlier_factor,
        outlier_direction,
        min_track_length,
        qc_mode,
        num_vals,
        num_ids,
        clf_vals,
        clf_ids,
    ):
        if ctx.triggered_id == "dv-preset-delete":
            if selected:
                delete_preset(presets_root, selected)
            names = [n for n in sorted(load_presets(presets_root).keys()) if n != DEFAULT_PRESET_NAME]
            return _dropdown_options(names), None
        # Save: a name is required.
        if not name:
            return no_update, no_update
        config = _serialize_current_view(
            panels,
            grid_layout,
            {
                "scene": scene,
                "chart_type": chart_type,
                "x": x,
                "y": y,
                "color_by": color_by,
                "facet_by": facet_by,
                "marker_size": marker_size,
                "trellis_cols": trellis_cols,
                "max_tracks": max_tracks,
                "tracks": tracks,
                "class_filter": class_filter,
                "tp_filter": tp_filter,
                "conf_filter": conf_filter,
                "cat_filter_col": cat_filter_col,
                "cat_filter_vals": cat_filter_vals,
                "outlier_factor": outlier_factor,
                "outlier_direction": outlier_direction,
                "min_track_length": min_track_length,
                "qc_mode": qc_mode,
            },
            num_ids,
            num_vals,
            clf_ids,
            clf_vals,
        )
        saved = save_preset(presets_root, name, config)
        names = [n for n in sorted(load_presets(presets_root).keys()) if n != DEFAULT_PRESET_NAME]
        return _dropdown_options(names), saved

    # Order of the scalar control outputs applied from a view config (shared by
    # Load and the F30 default bootstrap).
    _LOAD_ORDER = (
        "scene",
        "chart_type",
        "x",
        "y",
        "color_by",
        "facet_by",
        "marker_size",
        "trellis_cols",
        "max_tracks",
        "tracks",
        "class_filter",
        "tp_filter",
        "conf_filter",
        "cat_filter_col",
        "outlier_factor",
        "outlier_direction",
        "min_track_length",
        "qc_mode",
    )

    def _apply_view_config(config, *, force_even=False):
        """Resolve the full output tuple that applies ``config`` to the dashboard.

        Returns the scalar control values (in :data:`_LOAD_ORDER`), then the
        category-filter VALUES (stashed for the cat-vals cascade), the numeric-range
        restore map, the FULL unified panel set, and finally the grid ``currentLayout``
        — restoring the COMPLETE filtered view (REVIEW-MED3) plus the saved/even layout
        (F35). _render_grid folds that currentLayout into the grid's itemLayout when
        the panels change. Missing keys map to ``no_update`` so a partial / older flat
        preset leaves those controls as-is.

        F35: ``dv-panels`` now holds the FULL panel model, so the config's EXTRA
        panels (a saved config stores the extras + primaries; older ones stored only
        extras) are re-merged with the two primary singletons FIRST
        (:func:`merge_panels_with_primaries`) so the unified grid always has the
        editable chart + lineage.

        F64: the grid OPENS evenly tiled. ``force_even`` (the built-in minimal default
        — no user-saved layout) lays every panel out via :func:`even_tile_layout`; a
        saved preset instead restores its own geometry (falling back to an even tile if
        it carried none).
        """
        values = filters_from_view_config(config)
        scalars = [values.get(k, no_update) for k in _LOAD_ORDER]
        cat_vals = values.get("cat_filter_vals")
        cat_pending = cat_vals if cat_vals else no_update
        numeric = numeric_filters_from_view_config(config)
        numeric_out = numeric if numeric else no_update
        extras = extra_panels_from_view_config(config)
        # F69: the full restored panel list carries each panel's saved classifier
        # (and the primaries' too); pass the primaries so the main chart's classifier
        # is restored, and the extras keep their classifier verbatim.
        all_panels = panels_from_view_config(config)
        primaries = [p for p in all_panels if p.get("id") in PRIMARY_PANEL_IDS]
        # Always set panels (primaries + extras) when the config carries a layout, so
        # loading a layout-less primary view clears any leftover extra panels.
        has_layout = bool(config.get("layout"))
        panels_out = merge_panels_with_primaries(extras, primaries) if has_layout else no_update
        layout_out = no_update
        if has_layout:
            ids = [str(p["id"]) for p in (panels_out or []) if p.get("id")]
            if ids:
                # currentLayout the grid opens at: an even tile for the builtin default,
                # the preset's own geometry otherwise. _render_grid (firing on the
                # dv-panels change) reads this and folds it into the grid itemLayout.
                layout_out = (
                    even_tile_layout(ids) if force_even else (layout_from_view_config(config) or even_tile_layout(ids))
                )
        return (*scalars, cat_pending, numeric_out, panels_out, layout_out)

    # F12/F24/REVIEW-MED3: Load applies the selected view config back onto the
    # controls AND the panel grid — restoring the FULL filter state (chart controls,
    # category values, QC block, per-feature numeric ranges) and the EXTRA panel
    # layout. An older flat (F12) preset restores its filters and leaves the grid.
    @callback(
        Output("dv-scene", "value", allow_duplicate=True),
        Output("dv-chart-type", "value", allow_duplicate=True),
        Output("dv-x", "value", allow_duplicate=True),
        Output("dv-y", "value", allow_duplicate=True),
        Output("dv-color", "value", allow_duplicate=True),
        Output("dv-facet", "value", allow_duplicate=True),
        Output("dv-marker-size", "value", allow_duplicate=True),
        Output("dv-trellis-cols", "value", allow_duplicate=True),
        Output("dv-max-tracks", "value", allow_duplicate=True),
        Output("dv-tracks", "value", allow_duplicate=True),
        Output("dv-class-filter", "value", allow_duplicate=True),
        Output("dv-tp-filter", "value", allow_duplicate=True),
        Output("dv-conf-filter", "value", allow_duplicate=True),
        Output("dv-cat-filter-col", "value", allow_duplicate=True),
        Output("dv-outlier-factor", "value", allow_duplicate=True),
        Output("dv-outlier-direction", "value", allow_duplicate=True),
        Output("dv-min-track-length", "value", allow_duplicate=True),
        Output("dv-qc-mode", "value", allow_duplicate=True),
        Output("dv-cat-vals-pending", "data", allow_duplicate=True),
        Output("dv-restore-numfilters", "data", allow_duplicate=True),
        Output("dv-panels", "data", allow_duplicate=True),
        Output("dv-grid", "currentLayout", allow_duplicate=True),
        Input("dv-preset-load", "n_clicks"),
        State("dv-preset-select", "value"),
        prevent_initial_call=True,
    )
    def _load_preset(_n, selected):
        # scalars + cat_pending + numeric + panels + currentLayout
        n_out = len(_LOAD_ORDER) + 4
        if not selected:
            return tuple(no_update for _ in range(n_out))
        config = load_presets(presets_root).get(selected, {})
        # Restore the preset's OWN saved geometry (not a forced even tile); the nonce
        # is keyed to the click so reloading the same preset still re-applies it.
        return _apply_view_config(config, force_even=False)

    # F30: on launch, apply the SAVED default view config (panels + layout +
    # filters) so the user doesn't rebuild the layout each session. When no default
    # is saved, apply the built-in MINIMAL default (F45): a single extra line panel
    # below the two primaries. Fires once via dv-bootstrap (max_intervals=1).
    @callback(
        Output("dv-scene", "value", allow_duplicate=True),
        Output("dv-chart-type", "value", allow_duplicate=True),
        Output("dv-x", "value", allow_duplicate=True),
        Output("dv-y", "value", allow_duplicate=True),
        Output("dv-color", "value", allow_duplicate=True),
        Output("dv-facet", "value", allow_duplicate=True),
        Output("dv-marker-size", "value", allow_duplicate=True),
        Output("dv-trellis-cols", "value", allow_duplicate=True),
        Output("dv-max-tracks", "value", allow_duplicate=True),
        Output("dv-tracks", "value", allow_duplicate=True),
        Output("dv-class-filter", "value", allow_duplicate=True),
        Output("dv-tp-filter", "value", allow_duplicate=True),
        Output("dv-conf-filter", "value", allow_duplicate=True),
        Output("dv-cat-filter-col", "value", allow_duplicate=True),
        Output("dv-outlier-factor", "value", allow_duplicate=True),
        Output("dv-outlier-direction", "value", allow_duplicate=True),
        Output("dv-min-track-length", "value", allow_duplicate=True),
        Output("dv-qc-mode", "value", allow_duplicate=True),
        Output("dv-cat-vals-pending", "data", allow_duplicate=True),
        Output("dv-restore-numfilters", "data", allow_duplicate=True),
        Output("dv-panels", "data", allow_duplicate=True),
        Output("dv-grid", "currentLayout", allow_duplicate=True),
        Input("dv-bootstrap", "n_intervals"),
        prevent_initial_call=True,
    )
    def _apply_default_on_launch(_n):
        saved = load_presets(presets_root).get(DEFAULT_PRESET_NAME)
        # No saved default: seed the built-in MINIMAL default (F45) and EVEN-TILE it so
        # the viewer opens with equal x/y tiles (F64). A user-saved default restores its
        # OWN geometry instead.
        config = saved or builtin_default_view_config(tracked)
        return _apply_view_config(config, force_even=not saved)

    # F30: "Set as default" saves the CURRENT full view config under the reserved
    # DEFAULT_PRESET_NAME so the next launch auto-loads it. Reuses the same
    # serialization as Save (panels + layout + full filter state).
    @callback(
        Output("dv-set-default", "n_clicks"),
        Input("dv-set-default", "n_clicks"),
        State("dv-panels", "data"),
        State("dv-grid", "currentLayout"),
        State("dv-scene", "value"),
        State("dv-chart-type", "value"),
        State("dv-x", "value"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        State("dv-facet", "value"),
        State("dv-marker-size", "value"),
        State("dv-trellis-cols", "value"),
        State("dv-max-tracks", "value"),
        State("dv-tracks", "value"),
        State("dv-class-filter", "value"),
        State("dv-tp-filter", "value"),
        State("dv-conf-filter", "value"),
        State("dv-cat-filter-col", "value"),
        State("dv-cat-filter-vals", "value"),
        State("dv-outlier-factor", "value"),
        State("dv-outlier-direction", "value"),
        State("dv-min-track-length", "value"),
        State("dv-qc-mode", "value"),
        State({"type": "dv-numfilter", "col": ALL}, "value"),
        State({"type": "dv-numfilter", "col": ALL}, "id"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "value"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _set_as_default(
        _n,
        panels,
        grid_layout,
        scene,
        chart_type,
        x,
        y,
        color_by,
        facet_by,
        marker_size,
        trellis_cols,
        max_tracks,
        tracks,
        class_filter,
        tp_filter,
        conf_filter,
        cat_filter_col,
        cat_filter_vals,
        outlier_factor,
        outlier_direction,
        min_track_length,
        qc_mode,
        num_vals,
        num_ids,
        clf_vals,
        clf_ids,
    ):
        config = _serialize_current_view(
            panels,
            grid_layout,
            {
                "scene": scene,
                "chart_type": chart_type,
                "x": x,
                "y": y,
                "color_by": color_by,
                "facet_by": facet_by,
                "marker_size": marker_size,
                "trellis_cols": trellis_cols,
                "max_tracks": max_tracks,
                "tracks": tracks,
                "class_filter": class_filter,
                "tp_filter": tp_filter,
                "conf_filter": conf_filter,
                "cat_filter_col": cat_filter_col,
                "cat_filter_vals": cat_filter_vals,
                "outlier_factor": outlier_factor,
                "outlier_direction": outlier_direction,
                "min_track_length": min_track_length,
                "qc_mode": qc_mode,
            },
            num_ids,
            num_vals,
            clf_ids,
            clf_vals,
        )
        save_preset(presets_root, DEFAULT_PRESET_NAME, config)
        return 0

    # F24: "Export" downloads the selected preset's full config as a shareable JSON
    # file (panels + filters); the file lands under .data_viewer/exports/ too.
    @callback(
        Output("dv-config-download", "data"),
        Input("dv-preset-export", "n_clicks"),
        State("dv-preset-select", "value"),
        prevent_initial_call=True,
    )
    def _export_config(_n, selected):
        if not selected:
            return no_update
        try:
            path = export_preset(presets_root, selected)
        except (KeyError, ValueError):
            return no_update
        return {"content": path.read_text(encoding="utf-8"), "filename": path.name}

    # F24: "Import" reads an uploaded view-config JSON into the preset store and
    # selects it, so a collaborator can load it to see the same panels + filters.
    @callback(
        Output("dv-preset-select", "data", allow_duplicate=True),
        Output("dv-preset-select", "value", allow_duplicate=True),
        Input("dv-preset-import", "contents"),
        State("dv-preset-import", "filename"),
        prevent_initial_call=True,
    )
    def _import_config(contents, filename):
        if not contents:
            return no_update, no_update
        import base64
        import tempfile
        from pathlib import Path as _Path

        try:
            _header, _, b64 = str(contents).partition(",")
            raw = base64.b64decode(b64)
        except (ValueError, TypeError):
            return no_update, no_update
        tmp = _Path(tempfile.gettempdir()) / (filename or "imported_view.json")
        tmp.write_bytes(raw)
        try:
            name = import_preset(presets_root, tmp)
        except ValueError:
            return no_update, no_update
        finally:
            tmp.unlink(missing_ok=True)
        names = [n for n in sorted(load_presets(presets_root).keys()) if n != DEFAULT_PRESET_NAME]
        return _dropdown_options(names), name

    @callback(Output("dv-heartbeat", "n_intervals"), Input("dv-heartbeat", "n_intervals"))
    def _heartbeat(n):
        _emit_heartbeat(cfg)
        return n

    return app


def _single_track(tracks) -> int | None:
    """Return the single selected track id, or None if not exactly one."""
    ids = [int(t) for t in (tracks or [])]
    return ids[0] if len(ids) == 1 else None


def _resolve_scene_folder(mask_dir: str, scene: str | None, source_type: str) -> str | None:
    """Map a normalized scene key (e.g. ``S0``) to the real on-disk scene FOLDER.

    The store's ``scene_key`` is normalized (``S0``), but the volume loaders index
    scenes by the real folder name (e.g. ``..._S0``). Match the requested scene to
    a discovered position by normalized token, mirroring the napari script. Falls
    back to the original value when nothing matches (or discovery is unavailable),
    which is still correct for the store query (it re-normalizes).
    """
    if not scene or not mask_dir:
        return scene
    from bfs2.analytics.track_data import norm_scene_value

    try:
        if source_type == "zarr":
            from bfs2.visualization.zarr_loaders import discover_positions_zarr

            positions = discover_positions_zarr(str(mask_dir))
        else:
            from bfs2.visualization.napari_viewer import discover_positions

            positions = discover_positions(str(mask_dir))
    except Exception:
        return scene
    token = norm_scene_value(scene)
    return next((p for p in positions if norm_scene_value(p) == token), scene)


def _export_track_movie(
    store,
    cfg: DashboardConfig,
    scene,
    track_id: int,
    feature: str,
    color_by: str | None,
    on_progress=None,
    fps: int = 7,
):
    """Render a per-track MP4 under <project_root>/visualizations/ (side effect)."""
    from pathlib import Path

    from bfs2.visualization.track_movie import export_track_movie

    out_dir = Path(cfg.project_root or ".") / "visualizations"
    # F71: embed the SCENE + a source/dataset token (the project folder name) in the
    # filename so per-scene exports of the same track/feature don't collide; the
    # helper sanitizes every token so path separators / traversal can't escape
    # visualizations/.
    source = Path(cfg.project_root).name if cfg.project_root else None
    output_path = out_dir / track_movie_filename(scene, track_id, feature, source=source)
    raw_dir = cfg.image_dirs[0] if cfg.image_dirs else ""
    mask_dir = cfg.mask_dirs[0] if cfg.mask_dirs else ""
    # F8: the orthogonal image panel was black because the volume provider got a
    # scene token that didn't match the on-disk folder. Resolve the normalized
    # scene key (e.g. "S0") to the real position FOLDER the loader needs, against
    # whichever source dir is available (prefer the mask dir — positions are
    # discovered from mask folders — and fall back to the raw dir when only image
    # dirs were passed). The store query re-normalizes, so this is correct for
    # both the raw and mask sides (their per-scene folders mirror each other).
    scene_position = _resolve_scene_folder(mask_dir or raw_dir, scene, cfg.source_type)
    return export_track_movie(
        store,
        scene=scene_position,
        track_id=track_id,
        feature=feature,
        raw_dir=raw_dir,
        mask_dir=mask_dir,
        source_type=cfg.source_type,
        color_by=color_by,
        output_path=output_path,
        on_progress=on_progress,
        fps=fps,
    )


def mp4_status_path(project_root: str | None, session_id: str | None) -> Path:
    """Path of the per-session MP4 export status JSON (F62).

    Lives under ``<project_root>/visualizations/exports/`` so concurrent sessions
    (distinct ``session_id``) never clobber each other's progress file. Falls back
    to the current directory when no project root is configured.
    """
    root = Path(project_root or ".") / "visualizations" / MP4_STATUS_DIRNAME
    session = session_id or "default"
    return root / MP4_STATUS_FILE_TEMPLATE.format(session=session)


def write_mp4_status(path: Path, status: dict) -> None:
    """Write the MP4 export status dict to ``path`` as JSON (F62, best-effort).

    Used both by the background job (progress/done/error) and the launcher
    (initial ``running``). The parent dir is created; write failures are swallowed
    so a status-file hiccup never crashes the export thread.
    """

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(status), encoding="utf-8")
    except OSError:
        pass


def read_mp4_status(path: Path) -> dict:
    """Read the MP4 export status JSON (F62), or ``{}`` if absent/corrupt.

    The poller calls this every tick; a missing or half-written file (the job
    thread may be mid-write) must degrade to an empty dict rather than raising.
    """

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_mp4_export_job(
    status_path: Path,
    store,
    cfg: DashboardConfig,
    scene,
    track_id: int,
    feature: str,
    color_by: str | None,
    fps: int = 7,
) -> None:
    """Run the (blocking) MP4 export and stream status to ``status_path`` (F62).

    This is the target of the background daemon thread spawned by the export
    callback, so the Dash worker is never blocked on full-volume reads. Progress
    is written per frame; on success the output path is recorded, and any error is
    captured into the status file (surfaced by the poller) instead of dying
    silently in the thread. ``fps`` (F72) is the playback rate handed to the movie
    writer so presentation exports can run slower than the default.
    """

    def _progress(done: int, total: int) -> None:
        write_mp4_status(
            status_path,
            {"state": "running", "done": done, "total": total, "track_id": track_id},
        )

    write_mp4_status(status_path, {"state": "running", "done": 0, "total": 0, "track_id": track_id})
    try:
        path = _export_track_movie(store, cfg, scene, track_id, feature, color_by, on_progress=_progress, fps=fps)
    except Exception as exc:  # noqa: BLE001 - surface the real error to the UI
        write_mp4_status(status_path, {"state": "error", "error": str(exc), "track_id": track_id})
        return
    write_mp4_status(status_path, {"state": "done", "path": str(path), "track_id": track_id})


def format_mp4_status(status: dict) -> str:
    """Human-readable status line for the MP4 export poller (F62)."""
    state = status.get("state")
    if state == "running":
        total = status.get("total") or 0
        done = status.get("done") or 0
        if total:
            return f"Exporting MP4… frame {done}/{total}"
        return "Exporting MP4… preparing"
    if state == "done":
        return f"Exported {Path(status['path']).name}"
    if state == "error":
        return f"MP4 export failed: {status.get('error', 'unknown error')}"
    return ""


def _dblclick_diag(cfg: DashboardConfig, msg: str) -> None:
    """Double-click->napari (and general) diagnostic, gated by ``dv_verbose()``.

    Emits via the module logger at DEBUG so — once the subprocess configures
    logging (launch.main) and verbose mode is on — these lines flow into the
    JSONL/console handlers like every other record. A no-op unless verbose,
    so the many call sites cost nothing in normal (non-debug) operation.
    ``cfg`` is retained in the signature so the call sites are unchanged.
    """
    if not dv_verbose():
        return
    log.debug("[DV-DBLCLICK] %s", msg)


def _push_to_napari(
    cfg: DashboardConfig,
    scene: str | None,
    track_ids: list[int],
    timepoint: int | None = None,
    zoom: bool = False,
    select_cell: bool = False,
) -> None:
    """Launch or update the napari window for the selected tracks (side effect).

    When ``timepoint`` is given and/or ``zoom`` is True (single-track focus), they
    are forwarded to napari so it jumps the time slider to ``timepoint``, zooms the
    camera onto the focused track, and (re)highlights it. ``select_cell`` (a
    single-track click) also drives the annotation widget to that cell.

    A single window is reused per session: if napari is alive the selection is
    pushed over IPC; otherwise it is launched ONCE. A lock + cold-start grace
    window prevent a click landing mid-startup from spawning a SECOND window.
    """
    if not cfg.project_root or not cfg.session_id:
        _dblclick_diag(
            cfg,
            f"_push_to_napari SKIPPED (no project/session): project_root={bool(cfg.project_root)} session_id={bool(cfg.session_id)}",
        )
        return
    from bfs2.visualization import ipc, napari_launch

    mask_dir = cfg.mask_dirs[0] if cfg.mask_dirs else ""
    position = _resolve_scene_folder(mask_dir, scene, cfg.source_type) if scene else None
    _dblclick_diag(
        cfg,
        f"_push_to_napari called: tracks={track_ids} tp={timepoint} zoom={zoom} "
        f"select_cell={select_cell} position={position} "
        f"alive={ipc.is_alive(cfg.project_root, cfg.session_id, 'napari')}",
    )

    def _update() -> None:
        ipc.write_napari_command(
            cfg.project_root,
            cfg.session_id,
            track_ids=track_ids,
            position=position,
            mode="overlay",
            timepoint=timepoint,
            zoom=zoom,
            object_id=None,
            select_cell=select_cell,
        )

    # Fast path: window already alive -> just push the selection/focus.
    if ipc.is_alive(cfg.project_root, cfg.session_id, "napari"):
        _update()
        return

    # Launch path: serialize so concurrent Dash callback threads (and clicks
    # during the multi-second cold start) don't each spawn a window.
    with cfg._launch_lock:
        if ipc.is_alive(cfg.project_root, cfg.session_id, "napari"):
            _update()
            return
        if time.time() - cfg._last_launch_ts[0] <= NAPARI_STARTUP_GRACE_S:
            _dblclick_diag(cfg, "_push_to_napari grace-window active: updating via IPC instead of launching")
            # A launch is still cold-starting; update via IPC so the launching
            # napari applies the newest selection once its poll loop starts.
            _update()
            return
        _dblclick_diag(cfg, f"_push_to_napari LAUNCHING napari (cold start): tracks={track_ids} position={position}")
        napari_launch.launch_napari(
            cfg.project_root,
            cfg.image_dirs,
            cfg.mask_dirs,
            cfg.source_type,
            session_id=cfg.session_id,
            scene=position,
            initial_track_filter=track_ids,
            annotation_mode=cfg.annotation_mode,
            annotation_classes=cfg.annotation_classes,
            annotation_save_name=cfg.annotation_save_name,
            annotation_add_timestamp=cfg.annotation_add_timestamp,
            annotation_file=cfg.annotation_file,
        )
        cfg._last_launch_ts[0] = time.time()
        # launch_napari's seed carries only the track filter, so a follow-up
        # command (higher seq) applies the focus/cell-select on startup too.
        if timepoint is not None or zoom or select_cell:
            _update()


def _emit_heartbeat(cfg: DashboardConfig) -> None:
    if not cfg.project_root or not cfg.session_id:
        return
    from bfs2.visualization import ipc

    # F77: a missed heartbeat is harmless (liveness is freshness-based, the next
    # tick recovers), so a transient write failure (PermissionError [WinError 32]
    # on a briefly-locked file) must NEVER propagate out of the heartbeat callback
    # as an HTTP 500. write_heartbeat already swallows OSError; guard the rest.
    try:
        ipc.write_heartbeat(cfg.project_root, cfg.session_id, "dashboard")
    except Exception:  # noqa: BLE001 - heartbeat is best-effort; never crash the callback
        pass
