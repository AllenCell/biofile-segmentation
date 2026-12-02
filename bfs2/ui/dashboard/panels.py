"""The unified panel grid: the panel model, the panel bodies, the palette and the grid callbacks.

Every panel -- the primary chart and lineage included -- lives in one ``dv-grid``
built from the ``dv-panels`` model (F35). The per-panel axis rules
(:class:`AxisContext`) are here too, since adding a panel seeds its axes from them.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace
from typing import Any

from bfs2.analytics.fast_traces import promote_overlays_to_webgl
from bfs2.analytics.track_data import PER_RUN_CLASS_PREFIX, sanitize_run_suffix
from bfs2.analytics.track_plots import CHART_TYPES, build_figure, drop_shown_tracks
from bfs2.ui.dashboard import embedding_panel, modes, plate_map_panel
from bfs2.ui.dashboard.chart_spec import (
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
    PRIMARY_LINEAGE_PANEL_ID,
    PRIMARY_PANEL_IDS,
    ViewerContext,
    _maximize_control,
    _normalize_dropdown,
    make_color_map,
)
from bfs2.ui.dashboard.lineage_panel import (
    LINEAGE_VIEW_PARENT_DAUGHTERS,
    _primary_lineage_body,
    lineage_focus_tracks,
    lineage_path_tracks,
    lineage_render_graph,
)
from bfs2.ui.dashboard.mode_state import (
    addable_panel_types,
    mode_axis_context,
    mode_from_store,
    palette_item_props,
)
from bfs2.ui.dashboard.panel_render import (
    PANEL_CFG_FANOUT_JS,
    PANEL_DROPPED_TYPE,
    PANEL_INPUT_FANOUT_JS,
    PANEL_INPUT_TYPE,
    PanelFigureCache,
    add_dropped_notice,
    drop_missing_columns,
    grid_item_types,
    pack_state_js,
    panel_input_seed,
    panel_render_key,
    plan_grid_patch,
    primary_panels,
    primary_panels_js,
    resolve_panel_axes,
    store_generation,
    sync_panel_classifiers,
)
from bfs2.ui.dashboard.table_panel import _table_panel_body

__all__ = [
    "EMBEDDING_MODEL_KEY",
    "add_panel",
    "classifier_color_column",
    "clear_dropped_columns",
    "components",
    "default_unified_layout",
    "default_unified_panels",
    "even_tile_layout",
    "global_panel_defaults",
    "grid_items_match_panels",
    "lineage_is_parked",
    "lineage_parking",
    "make_axis_context_fn",
    "make_panel_id",
    "make_panel_wrapper",
    "maximize_item_layout",
    "merge_panel_classifiers",
    "merge_panel_config",
    "merge_panels_with_primaries",
    "next_panel_origin",
    "normalize_panel",
    "normalize_panels",
    "panel_classifier_options",
    "panel_config_map",
    "panel_is_maximized",
    "panel_type_map",
    "register",
    "remove_panel",
    "resolve_panel_color_by",
    "seed_panel_config",
    "sync_layout",
    "toggle_maximized_panel",
]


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


# F18/F19/F46: the panel types the PALETTE offers (each ADDS an extra panel).
# Every entry maps to a chart in :data:`CHART_TYPES` EXCEPT ``"lineage"`` (rendered
# by :mod:`bfs2.analytics.lineage`) and ``"table"`` (F46 — the filtered-objects
# data grid, an addable panel rather than an always-on bottom card). Neither
# ``"lineage"`` nor ``"table"`` is a ChartSpec ``chart_type``. ``"line+markers"``
# is the same chart family as ``line``. ``"plate_map"`` (a per-well heatmap,
# :mod:`bfs2.ui.dashboard.plate_map_panel`) and ``"embedding"`` (P2-14, the PCA/UMAP
# map of :mod:`bfs2.ui.dashboard.embedding_panel`) are non-graph bodies like the
# table: they render themselves, so the shared panel renderer, the context menu and
# the selection callbacks (all bound to ``dv-panel-graph``) never see them.
PANEL_TYPES = (
    *CHART_TYPES,
    "lineage",
    "table",
    *plate_map_panel.panel_types(),
    *embedding_panel.panel_types(),
)

# The panel-model key holding an embedding panel's settings (its dv-embed-config,
# folded in by embedding_panel.merge_embedding_settings when a view is saved).
EMBEDDING_MODEL_KEY = "embedding"


# The model type of the editable PRIMARY chart panel (the singleton ``dv-chart``
# graph the Chart-section controls + fit/export/click callbacks drive). It is NOT
# a palette option (you can't add a second editable chart), but it is a valid
# panel-model type so a saved view config round-trips the default view.
PRIMARY_CHART_PANEL_TYPE = "chart"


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


def default_unified_panels(include_lineage: bool = True) -> list[dict]:
    """Built-in default panel MODEL for the unified grid (pure, F35).

    The unified grid (F35) drives EVERY panel — including the two primary
    singletons (the editable chart and the lineage dendrogram) — from a single
    ``dv-panels`` store, so they can be dragged/resized anywhere. The default set
    is just those two primaries; the F30 default-view bootstrap then ADDS the
    extra palette panels on top. Returns ``[{"id", "type"}, ...]`` matching the
    panel model the wrapper builder dispatches on.

    ``include_lineage=False`` (a view mode without tracking) leaves the lineage
    out; its body is then parked hidden (:func:`lineage_is_parked`).
    """
    panels = [{"id": PRIMARY_CHART_PANEL_ID, "type": PRIMARY_CHART_PANEL_TYPE}]
    if include_lineage:
        panels.append({"id": PRIMARY_LINEAGE_PANEL_ID, "type": "lineage"})
    return panels


def lineage_is_parked(panels: list[dict] | None) -> bool:
    """True when the primary lineage is not in ``panels``, so its body lives in ``dv-lineage-parking`` (pure).

    Dash 4.5 never fires a callback with an absent Input, and the lineage body holds
    ``dv-lineage-view``, which every extra panel's figure callback takes. So a mode
    without the lineage keeps that body mounted in a hidden parking div, and the
    grid callback, as the single writer of both, moves it between the two.
    """
    return not any(str(p.get("id")) == PRIMARY_LINEAGE_PANEL_ID for p in panels or [])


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
    *,
    include_lineage: bool = True,
) -> list[dict]:
    """Prepend the two PRIMARY panels onto a list of EXTRA panels (pure, F35/F69).

    A saved/built-in view config stores only the EXTRA (palette-added) panels
    (:func:`extra_panels_from_view_config`); the unified grid (F35) needs the FULL
    panel set, with the two primary singletons FIRST so their stable graph ids
    (``dv-chart`` / ``dv-lineage``) render. Any extra that collides with a primary
    id is dropped (the primaries are singletons), preserving extra order
    otherwise.

    F69: ``primary_panels`` (the restored primary entries from
    :func:`panels_from_view_config`) lets a loaded view restore the PRIMARY
    panels' own config: the classifier, and the main chart's right-click
    overrides (chart type, X, Y, colour, binning). Each saved field is folded onto
    the default primary so its stable id is kept; an unset field (``None``, or an
    unbinned axis) is left out so that field keeps following the rail. Only a
    real chart type replaces the main chart's ``"chart"`` sentinel, and the
    lineage primary always stays a lineage panel. With no ``primary_panels`` the
    plain defaults are used. ``include_lineage=False`` (a view mode without
    tracking) leaves the lineage primary out.
    """
    by_id = {str(p.get("id")): p for p in (primary_panels or []) if p.get("id") in PRIMARY_PANEL_IDS}
    primaries: list[dict] = []
    for default in default_unified_panels(include_lineage):
        saved = by_id.get(str(default["id"]))
        if not saved:
            primaries.append(default)
            continue
        merged = dict(default)
        if saved.get("classifier"):
            merged["classifier"] = saved["classifier"]
        if default["id"] == PRIMARY_CHART_PANEL_ID:
            if saved.get("type") in CHART_TYPES:
                merged["type"] = saved["type"]
            # y may be [] (an explicit menu clear), which is a real override.
            for key in ("x", "y", "color_by"):
                if saved.get(key) is not None:
                    merged[key] = saved[key]
            for key in ("x_bin", "y_bin"):
                bin_spec = _normalize_bin(saved.get(key))
                if bin_spec != NO_BIN:
                    merged[key] = bin_spec
        primaries.append(merged)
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
    ``"absolute"`` spec keeps its ``mode`` and ``value`` only while the value is a
    positive finite number: the right-click menu lets the user pick a mode before
    typing a bin count, and :func:`bfs2.analytics.track_plots.compute_bin_edges`
    raises on ``int(None)``, which failed the shared panel callback with HTTP 500
    and froze every extra panel. Until a value arrives the axis stays unbinned.
    Always returns a fresh dict so callers can mutate it without aliasing the input.
    """
    if not isinstance(spec, dict):
        return dict(NO_BIN)
    mode = spec.get("mode")
    if mode not in BIN_MODES or mode == "none":
        return dict(NO_BIN)
    value = spec.get("value")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return dict(NO_BIN)
    if isinstance(value, bool) or not math.isfinite(number) or number <= 0:
        return dict(NO_BIN)
    return {"mode": mode, "value": value}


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
    # A plate-map panel's own settings (its pmp-config) and an embedding panel's
    # (its dv-embed-config) travel with the entry.
    for key in (plate_map_panel.MODEL_KEY, EMBEDDING_MODEL_KEY):
        if isinstance(panel.get(key), dict):
            out[key] = dict(panel[key])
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
    clears binning and a bad value collapses to unbinned. An entry keeps every
    other key it carries (a plate map's or an embedding panel's settings), and an
    ``"embedding"`` edit replaces the embedding settings.
    """
    allowed = ("type", "x", "y", "color_by", "x_bin", "y_bin", "classifier", EMBEDDING_MODEL_KEY)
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


def clear_dropped_columns(
    panels: list[dict] | None,
    columns: Iterable[str],
    *,
    ids: Collection[str] | None = None,
    primary_classifier: str | None = None,
    classifiers: bool = False,
) -> list[dict] | None:
    """``panels`` with each entry's own X / Y / Color on a column not in ``columns`` cleared (pure).

    A store rebuild (a plate-map save, a compared run dropped) or a view saved on other
    data can leave a panel's own config naming a column the store no longer has. The
    panel draws the rail's column instead, with a note
    (:func:`~bfs2.ui.dashboard.panel_render.drop_missing_columns`), but the name stayed
    in the config, so the note never went and a saved view kept it. A cleared X or
    Color is ``None`` (the panel follows the rail, as the note's fallback does); a Y
    keeps the features the store still has (``None`` for none). With ``classifiers``, a
    "Color by classifier" run whose class column is gone (read against
    ``primary_classifier``) also goes back to :data:`PANEL_CLASSIFIER_DEFAULT`, its
    colour following the rail. ``ids`` limits it to those panels. Returns ``None``
    when nothing changes.
    """
    have = {str(c) for c in columns}
    wanted = None if ids is None else {str(i) for i in ids}
    primary = _normalize_dropdown(primary_classifier)
    out: list[dict] = []
    for panel in panels or []:
        if not isinstance(panel, dict) or (wanted is not None and str(panel.get("id")) not in wanted):
            out.append(panel)
            continue
        entry = dict(panel)
        for key in ("x", "color_by"):
            value = entry.get(key)
            if value not in (None, "", NONE_OPTION) and str(value) not in have:
                entry[key] = None
        ys = entry.get("y")
        ys = [ys] if isinstance(ys, str) else list(ys or [])
        kept = [c for c in ys if str(c) in have]
        if len(kept) != len(ys):
            entry["y"] = kept or None
        column = classifier_color_column(entry.get("classifier"), primary) if classifiers else None
        if column is not None and column not in have:
            entry["classifier"] = PANEL_CLASSIFIER_DEFAULT
            entry["color_by"] = None
        out.append(entry)
    return None if out == list(panels or []) else out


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


# Chart types whose X is a grouping axis (one bar, box or stacked band per category).
# A continuous feature there draws hair-thin bars or hundreds of "categories".
CATEGORICAL_X_TYPES = ("bar", "box", "violin", "stacked_area")
# Chart types that draw one path per track over time.
TIME_X_TYPES = ("line", "line+markers", "trellis")
# Chart types that read no X: histogram plots the Y distribution, scatter3d the centroids.
NO_X_TYPES = ("histogram", "scatter3d")
# Chart types drawn from TrackDataStore.get_feature_distribution. Its frame carries the
# feature, these two columns and the colour / X column the chart groups by.
DISTRIBUTION_TYPES = ("histogram", "box", "violin")
DISTRIBUTION_COLOR_COLUMNS = ("predicted_class", "track_id")


@dataclass(frozen=True)
class AxisContext:
    """What the per-chart-type axis rules need to know about the data (pure).

    ``text_cols`` are the low-cardinality string columns (never a sensible scatter
    X); ``group_cols`` are the ones a categorical X may group by: ``scene_key`` first,
    and ``predicted_class`` only when a classifier run fills it. ``class_col`` is
    that classifier column (``None`` without predictions) and ``tracked`` says
    whether the current scene has tracking results.
    """

    text_cols: tuple[str, ...] = ()
    group_cols: tuple[str, ...] = ()
    numeric_cols: tuple[str, ...] = ()
    class_col: str | None = None
    tracked: bool = False
    has_timepoint: bool = False


def axis_context(
    all_cols: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
    *,
    has_predictions: bool,
    tracked: bool,
) -> AxisContext:
    """Build the :class:`AxisContext` from the store's column lists (pure).

    ``scene_key`` is offered as a group even when it is not in ``categorical_cols``
    (the store drops string columns with more than 50 values, so a 90-scene plate
    would otherwise have no group column at all).
    """
    text_cols = [c for c in ("scene_key",) if c in all_cols]
    text_cols += [c for c in categorical_cols if c not in text_cols]
    class_col = "predicted_class" if has_predictions else None
    group_cols = [c for c in text_cols if c != "predicted_class" or c == class_col]
    return AxisContext(
        text_cols=tuple(text_cols),
        group_cols=tuple(group_cols),
        numeric_cols=tuple(numeric_cols),
        class_col=class_col,
        tracked=bool(tracked),
        has_timepoint="timepoint" in all_cols,
    )


def categorical_x_options(chart_type: str, actx: AxisContext) -> list[str]:
    """The X columns a categorical-X chart type may use (pure).

    bar/box/violin group by a string column. stacked_area plots class fractions per
    X, so it may also use ``timepoint`` but never the class column it stacks.
    """
    if chart_type != "stacked_area":
        return list(actx.group_cols)
    opts = [c for c in actx.group_cols if c != actx.class_col]
    return ["timepoint", *opts] if actx.has_timepoint else opts


def x_valid_for_type(chart_type: str | None, x: str | None, actx: AxisContext) -> bool:
    """Whether ``x`` is a usable X axis for ``chart_type`` (pure).

    Types that read no X accept anything. Categorical-X types need a group column.
    Per-track line types on tracked data need ``timepoint``. Every other type (a
    scatter, or a line drawn as points on untracked data) needs a column that is
    not a string category.
    """
    if chart_type not in CHART_TYPES or chart_type in NO_X_TYPES:
        return True
    if chart_type in CATEGORICAL_X_TYPES:
        return x in categorical_x_options(chart_type, actx)
    if chart_type in TIME_X_TYPES and actx.tracked and actx.has_timepoint:
        return x == "timepoint"
    return bool(x) and x not in actx.text_cols


def default_x_for_type(
    chart_type: str | None,
    actx: AxisContext,
    y: list[str] | str | None = None,
    remembered: str | None = None,
) -> str | None:
    """The X a ``chart_type`` falls back to when its current X does not suit it (pure).

    - line, line+markers, trellis on tracked data: ``timepoint``.
    - bar, box, violin: the classifier column when there is one, else ``scene_key``.
    - stacked_area: ``timepoint`` on tracked data, else ``scene_key``.
    - scatter (and untracked line types): ``remembered`` when it still suits a
      scatter (the X in use before a categorical type replaced it), else
      ``timepoint`` on tracked data, else the first numeric feature that is not the
      primary Y.

    Never a continuous feature for a categorical type. Returns ``None`` when nothing
    fits.
    """
    if chart_type in NO_X_TYPES:
        return None
    if chart_type in TIME_X_TYPES and actx.tracked and actx.has_timepoint:
        return "timepoint"
    if chart_type in CATEGORICAL_X_TYPES:
        options = categorical_x_options(chart_type, actx)
        if chart_type == "stacked_area" and actx.tracked and "timepoint" in options:
            return "timepoint"
        if actx.class_col in options and chart_type != "stacked_area":
            return actx.class_col
        return next((c for c in options if c != "timepoint"), options[0] if options else None)
    if remembered and remembered not in actx.text_cols:
        return remembered
    if actx.tracked and actx.has_timepoint:
        return "timepoint"
    primary_y = y if isinstance(y, str) else next(iter(y or []), None)
    feature = next((c for c in actx.numeric_cols if c != primary_y), None)
    return feature or ("timepoint" if actx.has_timepoint else None)


def distribution_colors(actx: AxisContext) -> list[str]:
    """The colour columns a histogram/box/violin can use on this data (pure).

    The columns its distribution frame always carries, only when they hold values:
    ``track_id`` is all NULL without tracking and ``predicted_class`` without a
    classifier run (a violin grouped by an all-NULL column throws inside plotly.js
    and leaves that graph stuck on its last figure). Then every group column
    (``scene_key``, a Dataset, a ``Metadata_*`` column...), which the frame carries
    when the chart is coloured by it.
    """
    filled = {"track_id": actx.tracked, "predicted_class": bool(actx.class_col)}
    carried = [c for c in DISTRIBUTION_COLOR_COLUMNS if filled[c]]
    return [*carried, *(c for c in actx.group_cols if c not in carried)]


def effective_panel_config(panel: dict | None, rail: dict | None) -> dict:
    """What a panel actually renders, field by field (pure).

    A panel's own override wins; an unset field follows the rail (``rail`` holds the
    rail ``type``/``x``/``y``/``color_by``). Only the primary chart follows the rail
    chart type: an extra panel without a valid type renders as ``line``, matching
    ``_extra_panel_args``. The colour comes back as the explicit
    :data:`NONE_OPTION` when nothing colours the panel, so the menu shows the colour
    as rendered, and a stored ``"(none)"`` override stays distinct from "unset".
    """
    panel = panel or {}
    rail = rail or {}
    ptype = panel.get("type")
    if ptype in CHART_TYPES or ptype in ("lineage", "table"):
        eff_type = ptype
    elif str(panel.get("id")) == PRIMARY_CHART_PANEL_ID and rail.get("type") in CHART_TYPES:
        eff_type = rail["type"]
    else:
        eff_type = "line"
    y = panel.get("y") or rail.get("y")
    if str(panel.get("id")) == PRIMARY_CHART_PANEL_ID and panel.get("y") is not None:
        # The main chart draws an explicit empty Y as empty (an extra panel follows the rail).
        y = panel["y"]
    if isinstance(y, str):
        y = [y] if y else []
    color = panel.get("color_by")
    if color in (None, ""):
        color = rail.get("color_by")
    return {
        "type": eff_type,
        "x": panel.get("x") or rail.get("x"),
        "y": list(y or []),
        "color_by": color if color not in (None, "") else NONE_OPTION,
        "x_bin": _normalize_bin(panel.get("x_bin")),
        "y_bin": _normalize_bin(panel.get("y_bin")),
    }


def panel_axis_seed(
    chart_type: str | None,
    rail: dict | None,
    actx: AxisContext,
    mode_axes: modes.AxisContext | None = None,
) -> dict:
    """The fields a panel of ``chart_type`` must pin because the rail cannot drive them (pure).

    A panel follows the rail X and colour wherever they suit its type. It pins its
    own X only when the rail X does not (a continuous feature on a bar, or a
    non-time X on a tracked line), and pins colour ``(none)`` when a distribution
    chart would otherwise be coloured by a column it cannot use
    (:func:`distribution_colors`). Used to seed a newly added palette panel and to
    re-pin after "Follow rail".

    With ``mode_axes`` the view mode's rules (:func:`~bfs2.ui.dashboard.modes.resolve_axes`)
    decide whether the rail X suits the type and which X replaces it (a plate's bar
    groups by its best group column, a timelapse's stacked area runs over time), and
    a stacked area pins the class column it stacks when the rail colour is not one.
    A ``None`` X from those rules ("no column") falls back to :func:`default_x_for_type`,
    since an unset panel X follows the rail.
    """
    rail = rail or {}
    seed: dict = {}
    if chart_type not in CHART_TYPES:
        return seed
    if mode_axes is not None:
        axes = modes.resolve_axes(chart_type, rail.get("x"), rail.get("color_by"), None, mode_axes)
        if "x" in axes.changed:
            seed["x"] = axes.x or default_x_for_type(chart_type, actx, y=rail.get("y"))
        if chart_type == "stacked_area" and "color_by" in axes.changed and axes.color_by:
            seed["color_by"] = axes.color_by
    elif chart_type not in NO_X_TYPES and not x_valid_for_type(chart_type, rail.get("x"), actx):
        seed["x"] = default_x_for_type(chart_type, actx, y=rail.get("y"))
    color = _normalize_dropdown(seed.get("color_by", rail.get("color_by")))
    if chart_type in DISTRIBUTION_TYPES and color and color not in distribution_colors(actx):
        seed["color_by"] = NONE_OPTION
    return seed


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


def make_axis_context_fn(store, all_cols, numeric_cols, categorical_cols):
    """Return ``scene -> AxisContext`` for the store (``ViewerContext.axis_context_fn``).

    The class column and the group columns come from the store's traits at each call,
    not from the launch: a classifier run selected this session fills
    ``predicted_class`` (an all-NULL placeholder at launch, so not among
    ``categorical_cols``), and a plate map saved in the editor adds ``Metadata_*``
    group columns; both rebuild the store in place.
    """

    def _axis_ctx(scene) -> AxisContext:
        """The axis rules' view of the data; "tracked" is judged on ``scene``."""
        traits = store.dataset_traits()
        categorical = list(dict.fromkeys([*categorical_cols, *traits.class_cols, *traits.group_cols]))
        return axis_context(
            all_cols,
            numeric_cols,
            categorical,
            has_predictions=traits.has_predictions,
            tracked=bool(store.track_ids(_normalize_dropdown(scene))),
        )

    return _axis_ctx


def make_panel_wrapper(vctx: ViewerContext):
    """Return the DraggableWrapper builder every grid panel goes through (F35)."""
    import dash_dynamic_grid_layout as dgl
    import dash_mantine_components as dmc
    from dash import dcc, html
    from dash_iconify import DashIconify

    active_primary = vctx.active_primary
    active_extras = vctx.active_extras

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

    def _extra_panel_body(panel_id: str, ptype: str, classifier: str | None = None, panel: dict | None = None):
        """Body for a palette-added EXTRA panel: a header + a read-only Graph (or a table).

        The Graph's pattern-matching id ``{"type": "dv-panel-graph", "panel": id}``
        lets a per-panel (MATCH) callback render each extra panel from the shared
        filter state.
        REVIEW-LOW5: a ``lineage`` extra panel uses ``responsive=False`` (like the
        primary lineage graph) so its fixed-size dendrogram is not compressed to
        the container; every other extra type stays responsive to fill its panel.
        F46: a ``table`` panel renders the filtered-objects AgGrid instead of a
        Graph (:func:`_table_panel_body`). F38: a per-panel maximize control sits in
        the header.

        Per-panel rendering: each graph panel also carries ``dv-panel-cfg`` (its own
        panel-model entry, seeded from ``panel`` and kept current by a clientside
        fan-out) and ``dv-panel-rendered`` (the render key of the figure it shows).
        The MATCH render callback reads the first and compares against the second,
        so one panel's edit renders only that panel and unchanged panels are not
        resent.
        """
        if ptype == "table":
            return _table_panel_body(panel_id)
        if ptype == plate_map_panel.PANEL_TYPE:
            # Its own controls, map and stores; restored from the model's saved settings.
            return plate_map_panel.panel_body(
                panel_id,
                vctx,
                config=(panel or {}).get(plate_map_panel.MODEL_KEY),
                header_extra=[_maximize_control(panel_id)],
            )
        if ptype == embedding_panel.PANEL_TYPE:
            return embedding_panel.embedding_panel_body(
                panel_id, (panel or {}).get("embedding"), vctx, header_extra=[_maximize_control(panel_id)]
            )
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
                dcc.Store(id={"type": "dv-panel-cfg", "panel": panel_id}, data=panel),
                dcc.Store(id={"type": "dv-panel-rendered", "panel": panel_id}, data=None),
                # The columns a render left out, which _clear_dropped_panel_columns clears from its config.
                dcc.Store(id={"type": PANEL_DROPPED_TYPE, "panel": panel_id}, data=None),
                # The filter + display state this panel renders from (PANEL_INPUT_TYPE).
                dcc.Store(id={"type": PANEL_INPUT_TYPE, "panel": panel_id}, data=panel_input_seed("graph")),
            ],
            gap=4,
            style={"height": "100%"},
        )

    def _panel_wrapper(panel: dict, lineage_view: str | None = None):
        """Build the DraggableWrapper for ANY panel in the unified grid (F35).

        Dispatches on the stable panel id: the two PRIMARY ids render their
        singleton-graph bodies (``dv-chart`` / ``dv-lineage``); every other id is a
        read-only EXTRA panel. Keeping ONE wrapper builder for every panel is what
        lets the lineage (or any panel) be dragged/resized anywhere in the single
        grid. ``lineage_view`` is the current ``dv-lineage-view`` mode, carried into
        the rebuilt lineage panel.
        """
        pid = str(panel["id"])
        # F69: seed the per-panel classifier Select from the panel model so a loaded
        # view (which rebuilds the grid from dv-panels) restores each panel's saved
        # "Color by classifier" choice at construction.
        clf = panel.get("classifier") or PANEL_CLASSIFIER_DEFAULT
        if pid == PRIMARY_CHART_PANEL:
            body = _primary_chart_body(clf)
        elif pid == PRIMARY_LINEAGE_PANEL:
            body = _primary_lineage_body(lineage_view)
        else:
            body = _extra_panel_body(pid, str(panel.get("type", "line")), clf, panel)
        return dgl.DraggableWrapper(
            id=pid,
            children=dmc.Card(body, withBorder=True, radius="md", p="xs", style={"height": "100%"}),
            handleText="Drag",
        )

    return _panel_wrapper


def _render_state_components(default_panels: list[dict]) -> list:
    """The hidden stores the per-panel rendering keeps beside the grid."""
    import dash_ag_grid as dag
    from dash import dcc

    return [
        # What each mounted item was built from ({id: plot type}), written with
        # dv-grid-item-ids, so _render_grid can patch only the items that changed.
        dcc.Store(id="dv-grid-item-types", data=grid_item_types(default_panels, PRIMARY_PANEL_IDS)),
        # The shared display state (axes, colour, units, 3D overlay, lineage view)
        # every extra panel renders from, packed by one clientside callback; each
        # panel's MATCH callback reads it beside dv-filter-state.
        dcc.Store(id="dv-panel-shared"),
        # The primary chart's own panel-model entry, so the main chart re-renders
        # only when ITS config changes, not on every extra panel's add or edit.
        dcc.Store(id="dv-primary-panels", data=primary_panels(default_panels, PRIMARY_CHART_PANEL_ID)),
        # An empty, never-shown grid in the table panels' theme, so AG Grid injects
        # its stylesheet while the page is still small. The first grid on a page
        # does that, and the new stylesheet restyles the WHOLE document: adding the
        # first table panel next to a dozen plots (321k DOM nodes on a 645k-object
        # project) spent 1.3 s in that restyle, a second table 2 ms.
        dag.AgGrid(id="dv-aggrid-warmup", className="ag-theme-quartz-dark", columnDefs=[], rowData=[]),
    ]


def lineage_parking(vctx: ViewerContext):
    """The hidden ``dv-lineage-parking`` div, holding the lineage body when the launch mode parks it.

    A view mode without the lineage panel keeps its body mounted here, hidden, so the
    callbacks that take its controls still fire. ``_render_grid`` is the single writer
    of this div and of the grid items (see :func:`lineage_is_parked`).
    """
    from dash import html

    parked = lineage_is_parked(vctx.default_panels)
    return html.Div([_primary_lineage_body(None)] if parked else [], id="dv-lineage-parking", style={"display": "none"})


def components(vctx: ViewerContext) -> list:
    """The top toolbar (Add panel, Even split, Restore) and the card holding the unified grid."""
    import dash_dynamic_grid_layout as dgl
    import dash_mantine_components as dmc
    from dash import html
    from dash_iconify import DashIconify

    _panel_wrapper = make_panel_wrapper(vctx)
    _default_panels = vctx.default_panels
    # Every type gets a MenuItem so its pattern id stays mounted when the mode
    # changes; the launch mode hides the types it does not offer and disables (with
    # the reason) the ones the data cannot feed. _palette_menu restyles them later.
    # The store's traits, as the menu callback reads them, not the launch-time ones.
    _palette_props = palette_item_props(vctx.view_mode.mode, vctx.store.dataset_traits(), PANEL_TYPES, PANEL_TYPES)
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
                                props["children"],
                                id={"type": "dv-palette-add", "ptype": ptype},
                                n_clicks=0,
                                disabled=props["disabled"],
                                style=props["style"],
                                leftSection=DashIconify(icon="tabler:chart-dots", width=14),
                            )
                            for ptype, props in zip(PANEL_TYPES, _palette_props, strict=True)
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
            # The per-panel render state, never shown (display:none takes no space in
            # the toolbar's row).
            html.Div(_render_state_components(_default_panels), style={"display": "none"}),
        ],
        gap="sm",
        px="xs",
        justify="space-between",
    )

    # F35: ONE unified grid holding every panel (primaries + extras), patched from
    # dv-panels by _render_grid. The singleton dv-chart / dv-lineage graphs stay
    # mounted through a patch, and a full rebuild re-runs their figure callbacks
    # (Dash re-runs every callback whose output it mounts), so a panel
    # add/move/remove never blanks them. The grid's own remove button drops a
    # panel; removing a primary is instead via its Clear control, so the remove
    # callback ignores primary ids.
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
    return [toolbar, grid_card]


def register(app, vctx: ViewerContext) -> None:
    """Register the grid callbacks: add/remove/maximize/even split, and every extra panel's figure."""
    from dash import ALL, MATCH, Input, Output, Patch, State, callback, clientside_callback, ctx, no_update

    store = vctx.store
    cfg = vctx.cfg
    _axis_ctx = vctx.axis_context_fn
    _panel_wrapper = make_panel_wrapper(vctx)
    # Stash pure context for tests/introspection. ``_bfs_panel_wrapper`` lets a test
    # build a single panel of any type (e.g. the F46 "table" panel) the same way
    # ``_render_grid`` does, so its component construction is exercised without a
    # running server (the callbacks register on the global dash registry, not the
    # app, so they can't be invoked directly here).
    app._bfs_panel_wrapper = _panel_wrapper  # type: ignore[attr-defined]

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

        Shares the same data path as the main chart (:func:`chart_figure`: the
        DuckDB aggregate for a histogram/box/violin, else the queried rows drawn by the
        fast builders; the centroid path for ``scatter3d``; the lineage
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
                # Grey context as connecting LINES (trajectory rows -> one capped
                # NaN-separated line trace in build_scatter3d, fast zoom).
                spec.unselected_df = drop_shown_tracks(
                    store.get_unselected_centroids_3d([], scene=scene, spec=None, trajectory=True), df, spec.track_col
                )
                spec.unselected_opacity = float(unselected_opacity) if unselected_opacity else 0.3
            fig = build_figure(df, spec, fast=True)
            apply_dblclick_highlight(fig, dblclick_highlight, df, spec, is_3d=True)
            return fig
        fig, df, _agg = chart_figure(store, spec, scene, track_ids or None, filter_spec=fspec, max_tracks=cap)
        apply_dblclick_highlight(fig, dblclick_highlight, df, spec, is_3d=False)
        return promote_overlays_to_webgl(fig)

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

    # F36: choosing a type from the top "Add panel" menu appends an EXTRA panel of
    # that plot type to the unified panel model (and bumps the id counter). The
    # single dv-grid appends its item in _render_grid below; the panel's graph is
    # drawn by _render_extra_panel. The primaries stay in place — the new panel
    # lands below current content.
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
        # The resolved scene (None = All scenes), not the raw picker value.
        State("dv-filter-state", "data"),
        # The view mode decides which types may be added and how their axes seed.
        State("dv-mode-resolved", "data"),
        prevent_initial_call=True,
    )
    def _add_palette_panel(_clicks, panels, seq, current_layout, gx, gy, gcolor, filter_data=None, mode_data=None):
        trig = ctx.triggered_id
        if not isinstance(trig, dict) or trig.get("type") != "dv-palette-add":
            return no_update, no_update
        ptype = trig.get("ptype")
        mode = mode_from_store(mode_data, vctx.view_mode.mode)
        # The store's traits now (a classifier rebuild can enable a type), as the
        # menu shows them. A hidden or disabled MenuItem cannot be clicked, but a
        # rebuilt one fires anyway; a type the mode does not offer is never added.
        traits = store.dataset_traits()
        if ptype not in addable_panel_types(mode, traits, PANEL_TYPES):
            return no_update, no_update
        state = vctx.filter_state(filter_data)
        scene = state.scene if state is not None else None
        seq = int(seq or 0) + 1
        # Fold the live geometry back first so the new panel lands below current
        # content (and the model keeps the user's drag/resize positions).
        layout = sync_layout(panels, current_layout)
        # F65/F64: DON'T freeze the panel's axes at add time. Leaving x/y/color unset
        # makes the panel TRACK the live rail X/Y/Color (via _extra_panel_args'
        # `pcfg.get("x") or x` fallback) so it opens showing the same data as the main
        # chart and keeps following the rail until the user overrides an axis in the
        # right-click menu (which then stamps that one field). Freezing the rail values
        # here left a panel blank/stale when the rail was empty at add or changed after.
        # Only what the rail cannot drive for this type is pinned (panel_axis_seed): a
        # bar/box/stacked_area gets a categorical X instead of the rail's continuous one.
        rail = {"x": gx, "y": gy, "color_by": gcolor}
        mode_axes = mode_axis_context(mode, traits, vctx.numeric_cols, vctx.categorical_cols, y=gy)
        seed = panel_axis_seed(ptype, rail, _axis_ctx(scene), mode_axes)
        new_panels, _ = add_panel(panels, layout, ptype, make_panel_id(seq), seed)
        return new_panels, seq

    # A view-mode change restyles the Add-panel menu: types outside the mode are
    # hidden, and types the data cannot feed are disabled with the reason. A store
    # rebuild (a classifier change) re-reads the traits: a class column can enable
    # stacked_area, or its removal disable it.
    @callback(
        Output({"type": "dv-palette-add", "ptype": ALL}, "style"),
        Output({"type": "dv-palette-add", "ptype": ALL}, "disabled"),
        Output({"type": "dv-palette-add", "ptype": ALL}, "children"),
        Input("dv-mode-resolved", "data"),
        Input("dv-store-rev", "data"),
        State({"type": "dv-palette-add", "ptype": ALL}, "id"),
        prevent_initial_call=True,
    )
    def _palette_menu(mode_data, _store_rev, item_ids):
        mode = mode_from_store(mode_data, vctx.view_mode.mode)
        ptypes = [str(i.get("ptype")) for i in item_ids or []]
        props = palette_item_props(mode, store.dataset_traits(), ptypes, PANEL_TYPES)
        return [p["style"] for p in props], [p["disabled"] for p in props], [p["children"] for p in props]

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
    # items/itemLayout props IN PLACE (no remount). A panel add/remove/type change
    # PATCHES items (append / delete / replace the one item), so every other panel
    # keeps its mounted graph AND its figure — nothing else re-renders or is resent
    # (it used to rebuild every item, re-rendering every panel on each add). A
    # maximize/restore changes ONLY the itemLayout (items no_update) so the existing
    # graphs keep their filtered figures (this is why maximize no longer drops the
    # filtered view). The grid uses a constant 12-col layout (see _build_grid) so
    # even-tile / maximize geometry applies in both axes without a remount.
    @callback(
        Output("dv-grid", "items"),
        Output("dv-grid", "itemLayout"),
        Output("dv-grid-item-ids", "data"),
        Output("dv-grid-item-types", "data"),
        # The parked (hidden) lineage body; written in the same response as the
        # items, so the lineage ids are never mounted twice or not at all.
        Output("dv-lineage-parking", "children"),
        Input("dv-panels", "data"),
        Input("dv-maximized", "data"),
        State("dv-grid", "currentLayout"),
        State("dv-grid-item-ids", "data"),
        State("dv-grid-item-types", "data"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "value"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "id"),
        # The rebuilt lineage panel keeps the current view mode; without it every
        # panel add/remove, and every preset load, reset it to Parent -> daughters.
        State("dv-lineage-view", "value"),
        # What each mounted plate map shows, so a loaded view's settings rebuild it.
        State({"type": "pmp-config", "panel": ALL}, "data"),
        State({"type": "pmp-config", "panel": ALL}, "id"),
    )
    def _render_grid(
        panels,
        maximized,
        current_layout,
        mounted_ids,
        mounted_types,
        clf_vals,
        clf_ids,
        lineage_view,
        pmp_configs=None,
        pmp_ids=None,
    ):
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
            return no_update, layout, no_update, no_update, no_update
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
        ids = [str(p["id"]) for p in panels if p.get("id")]
        types = grid_item_types(panels, PRIMARY_PANEL_IDS)
        # Rewrite the parking only when the lineage moves: re-parking an already
        # parked body would remount its graph on every panel add. The grid patch
        # below deletes or appends the lineage item in the same response.
        parked: Any = no_update
        if lineage_is_parked(panels) != lineage_is_parked([{"id": i} for i in mounted_ids or []]):
            parked = [_primary_lineage_body(lineage_view)] if lineage_is_parked(panels) else []
        # Patch the mounted items into the new set (the mounted ids/types travel
        # with the items, so this plans from what the grid really holds — including
        # after a dropped launch rebuild). A replaced item is one whose type changed,
        # or whose classifier widget no longer shows the model's classifier (a
        # loaded view); it is rebuilt seeded from the model, as before.
        live_clf = {str(cid.get("panel")): val for cid, val in zip(clf_ids or [], clf_vals or [], strict=False)}
        plan = plan_grid_patch(
            mounted_ids,
            mounted_types,
            panels,
            live_clf,
            primary_ids=PRIMARY_PANEL_IDS,
            classifier_default=PANEL_CLASSIFIER_DEFAULT,
        )
        if plan is None:
            # Not expressible as a patch (no record of the mounted items, or a
            # reorder): rebuild every item, the original behaviour.
            return [_panel_wrapper(p, lineage_view=lineage_view) for p in panels], layout, ids, types, parked
        # A kept plate map whose model settings (a loaded view) differ from what it shows is rebuilt from them.
        stale = plate_map_panel.stale_panel_ids(panels, pmp_ids, pmp_configs)
        n_kept = len(panels) - len(plan.appends)
        extra = {i for i in range(n_kept) if str(panels[i].get("id")) in stale}
        if extra - set(plan.replaces):
            plan = replace(plan, replaces=tuple(sorted({*plan.replaces, *extra})))
        if plan.empty:
            return no_update, layout, no_update, no_update, parked
        items = Patch()
        for index in plan.deletes:
            del items[index]
        for index in plan.replaces:
            items[index] = _panel_wrapper(panels[index], lineage_view=lineage_view)
        for index in plan.appends:
            items.append(_panel_wrapper(panels[index], lineage_view=lineage_view))
        return items, layout, ids, types, parked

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

    # Per-panel rendering (F18/F19). The extra panels used to be drawn by ONE
    # callback with an ALL output, so any change — a filter, adding a panel, one
    # panel's axes — rebuilt and resent EVERY panel (adding the 12th panel took ~45 s
    # on a 645k-object project). Now:
    #   * the rail's filters arrive as ONE store, dv-filter-state (filter_state.py);
    #   * one clientside callback packs the shared display state (axes, colour,
    #     units, 3D overlay, lineage view) into dv-panel-shared;
    #   * a clientside fan-out copies each panel's model entry into ITS own
    #     dv-panel-cfg store and leaves every unchanged panel alone;
    #   * another copies the filter and shared states into each panel's own input
    #     store (dv-panel-in), so no render takes a global Input;
    #   * a MATCH callback renders ONE panel from those stores, so a shared change
    #     fans out as one request per panel (they run concurrently; a slow panel no
    #     longer holds the rest back) and a one-panel edit renders that panel only.
    # A panel whose render key equals the one it already shows (dv-panel-rendered)
    # answers no_update, so unchanged panels are never resent, and built figures are
    # kept in a small LRU keyed by the same render key.
    _panel_shared_inputs = (
        ("x", Input("dv-x", "value")),
        ("y", Input("dv-y", "value")),
        ("color_by", Input("dv-color", "value")),
        ("facet_by", Input("dv-facet", "value")),
        ("max_tracks", Input("dv-max-tracks", "value")),
        ("marker_size", Input("dv-marker-size", "value")),
        ("trellis_cols", Input("dv-trellis-cols", "value")),
        ("x_units", Input("dv-x-units", "value")),
        ("interval_min", Input("dv-interval-min", "value")),
        # F39/F40: a classifier rebuild swaps the store (new columns).
        ("store_rev", Input("dv-store-rev", "data")),
        # F60: a MAXIMIZED trellis panel fills the full-view window.
        ("maximized", Input("dv-maximized", "data")),
        # The grey "unselected centroids" overlay also applies to extra scatter3d panels.
        ("show_unselected", Input("dv-3d-show-unselected", "checked")),
        ("unselected_opacity", Input("dv-3d-unselected-opacity", "value")),
        # The double-click highlight is cast to every panel.
        ("dblclick_highlight", Input("dv-dblclick-highlight", "data")),
        # Lineage panels follow the primary lineage's full-tree / parent → daughters mode.
        ("lineage_view", Input("dv-lineage-view", "value")),
    )
    clientside_callback(
        pack_state_js([key for key, _ in _panel_shared_inputs]),
        Output("dv-panel-shared", "data"),
        *[dep for _, dep in _panel_shared_inputs],
        State("dv-panel-shared", "data"),
    )

    clientside_callback(
        PANEL_CFG_FANOUT_JS,
        Output({"type": "dv-panel-cfg", "panel": ALL}, "data"),
        Input("dv-panels", "data"),
        State({"type": "dv-panel-cfg", "panel": ALL}, "id"),
        State({"type": "dv-panel-cfg", "panel": ALL}, "data"),
    )

    # Each panel (graph or table) renders from its OWN input store, which this copies
    # the filter state and the display state into, so the per-panel render callbacks
    # take no global Input and a render queued behind a grid update that removed its
    # panel is dropped instead of raising (panel_render.PANEL_INPUT_TYPE).
    clientside_callback(
        PANEL_INPUT_FANOUT_JS,
        Output({"type": PANEL_INPUT_TYPE, "panel": ALL}, "data"),
        Input("dv-filter-state", "data"),
        Input("dv-panel-shared", "data"),
        State({"type": PANEL_INPUT_TYPE, "panel": ALL}, "id"),
        State({"type": PANEL_INPUT_TYPE, "panel": ALL}, "data"),
    )

    clientside_callback(
        primary_panels_js(PRIMARY_CHART_PANEL_ID),
        Output("dv-primary-panels", "data"),
        Input("dv-panels", "data"),
        State("dv-primary-panels", "data"),
    )

    # F40/F69: keep each panel's "Color by classifier" choice in its panel-model
    # entry, so the panel's config store carries everything its figure depends on
    # (and _render_grid can tell a loaded view's classifier from the live widget).
    @callback(
        Output("dv-panels", "data", allow_duplicate=True),
        Input({"type": "dv-panel-classifier", "panel": ALL}, "value"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "id"),
        State("dv-panels", "data"),
        prevent_initial_call=True,
    )
    def _sync_panel_classifiers(values, ids, panels):
        merged = sync_panel_classifiers(panels, ids, values, classifier_default=PANEL_CLASSIFIER_DEFAULT)
        return no_update if merged is None else merged

    # Likewise each plate map's settings (its pmp-config, written only when they
    # change), so a saved view carries them and _render_grid can tell a loaded view's
    # settings from the ones the panel shows.
    @callback(
        Output("dv-panels", "data", allow_duplicate=True),
        Input({"type": "pmp-config", "panel": ALL}, "data"),
        State({"type": "pmp-config", "panel": ALL}, "id"),
        State("dv-panels", "data"),
        prevent_initial_call=True,
    )
    def _sync_plate_map_configs(configs, ids, panels):
        merged = plate_map_panel.sync_panel_configs(panels, ids, configs)
        return no_update if merged is None else merged

    _figure_cache = PanelFigureCache()

    def _extra_panel_args(
        state, shared: dict, panel: dict, primary_classifier, lineage_click, mode_data=None
    ) -> tuple[str, dict, tuple[str, ...]]:
        """Resolve ONE extra panel's plot type, :func:`_panel_figure` arguments and the columns it left out.

        ``state`` is the :class:`~bfs2.ui.dashboard.filter_state.FilterState`,
        ``shared`` the dv-panel-shared display state and ``panel`` the panel's model
        entry. F65/F66/F68: the panel uses its OWN x/y/color/binning when set and
        falls back to the LIVE rail controls when unset/empty, so a newly added
        panel (or one never overridden from the right-click menu) tracks the rail
        instead of rendering blank. F40: its "Color by classifier" choice overrides
        the Color-by with that run's class column. An axis on a column the store no
        longer has (a plate-map save, a dropped compared run) falls back to the rail's
        (:func:`~bfs2.ui.dashboard.panel_render.drop_missing_columns`).
        """
        x, y, color_by = shared.get("x"), shared.get("y"), shared.get("color_by")
        max_tracks = shared.get("max_tracks")
        cap = int(max_tracks) if max_tracks and max_tracks > 0 else DEFAULT_MAX_TRACKS
        x_units = shared.get("x_units")
        x_time_unit, _ = x_units_to_chart(x_units)
        panel_id = str(panel.get("id"))
        # Normalize with the global controls as the DEFAULT for fields an old
        # {id, type} entry never stored.
        pcfg = panel_config_map(normalize_panels([panel], global_panel_defaults(x, y, color_by))).get(panel_id, {})
        # Coalesce a missing/None/sentinel type to a valid default: an explicit
        # type=None (or the primary "chart" sentinel) would crash build_figure with
        # "Unknown chart_type 'None'". A lineage panel is not a ChartSpec type but
        # _panel_figure renders it.
        ptype = pcfg.get("type") or "line"
        if ptype not in CHART_TYPES and ptype != "lineage":
            ptype = "line"
        args = {
            "scene": state.scene,
            # `or` (not a dict default) is deliberate: an empty Y list / None falls back too.
            "x": pcfg.get("x") or x,
            "y": pcfg.get("y") or y,
            "color_by": resolve_panel_color_by(
                pcfg.get("classifier"), pcfg.get("color_by") or color_by, _normalize_dropdown(primary_classifier)
            ),
            "facet_by": shared.get("facet_by"),
            "fspec": vctx.filter_spec(state),
            "track_ids": state.track_ids,
            "cap": cap,
            "marker_size": shared.get("marker_size"),
            "trellis_cols": shared.get("trellis_cols"),
            "interval_min": chart_interval_min(x_units, shared.get("interval_min")),
            "x_time_unit": x_time_unit,
            # F60: a MAXIMIZED panel's trellis fills the full-view window.
            "fill_height": panel_is_maximized(shared.get("maximized"), panel_id),
            # F68: this panel's own per-axis binning.
            "x_bin": pcfg.get("x_bin"),
            "y_bin": pcfg.get("y_bin"),
            "show_unselected": shared.get("show_unselected"),
            "unselected_opacity": shared.get("unselected_opacity"),
            "dblclick_highlight": shared.get("dblclick_highlight"),
            "lineage_view": shared.get("lineage_view"),
            "lineage_click": lineage_click,
        }
        dropped: tuple[str, ...] = ()
        if ptype in CHART_TYPES:
            args, dropped = drop_missing_columns(args, store.all_columns(), {"x": x, "y": y, "color_by": color_by})
        # Like the main chart, draw only axes that suit the type in the view mode. The column
        # lists are the launch-time ones, so a store rebuild may have removed some: an axis rule
        # must never pick one (a non-time scatter took the first numeric for its X).
        mode = mode_from_store(mode_data, vctx.view_mode.mode)
        live = {str(c) for c in store.all_columns()}
        numeric = [c for c in vctx.numeric_cols if str(c) in live]
        categorical = [c for c in vctx.categorical_cols if str(c) in live]
        actx = mode_axis_context(mode, store.dataset_traits(), numeric, categorical, y=args["y"])
        return ptype, resolve_panel_axes(ptype, args, actx), dropped

    # The graph's own ``id`` is an Input that no callback ever writes. Dash drops a
    # newly mounted component's initial call when every one of its Inputs is an
    # output of another callback in the same update that answered no_update (here
    # the clientside fan-out and the shared-state packs do exactly that on a grid
    # patch), which left freshly added panels blank. One never-written Input keeps
    # the initial render; it never fires on its own.
    @callback(
        Output({"type": "dv-panel-graph", "panel": MATCH}, "figure"),
        Output({"type": "dv-panel-rendered", "panel": MATCH}, "data"),
        Output({"type": PANEL_DROPPED_TYPE, "panel": MATCH}, "data"),
        # P1-05: every rail filter (the one collected dv-filter-state) and the shared
        # display state (dv-panel-shared), as copied into THIS panel's input store.
        # Only per-panel Inputs: see panel_render.PANEL_INPUT_TYPE.
        Input({"type": PANEL_INPUT_TYPE, "panel": MATCH}, "data"),
        Input({"type": "dv-panel-cfg", "panel": MATCH}, "data"),
        Input({"type": "dv-panel-graph", "panel": MATCH}, "id"),
        State({"type": "dv-panel-rendered", "panel": MATCH}, "data"),
        State("dv-lineage-clicked", "data"),
        State("dv-classifier", "value"),
        # The view mode whose axis rules the panel's X / Color / Facet follow, read
        # like the main chart reads it (a mode change re-applies the default view).
        State("dv-mode-resolved", "data"),
        # The columns this panel's figure already noted (its own last report).
        State({"type": PANEL_DROPPED_TYPE, "panel": MATCH}, "data"),
    )
    def _render_extra_panel(
        panel_in, panel, _graph_id, rendered, lineage_click, primary_classifier, mode_data=None, report=None
    ):
        panel_in = panel_in or {}
        state = vctx.filter_state(panel_in.get("filter"))
        shared = panel_in.get("shared")
        # The filter/display states are copied in clientside: render once both exist.
        if state is None or shared is None or not panel or not panel.get("id"):
            return no_update, no_update, no_update
        ptype, args, dropped = _extra_panel_args(state, shared, panel, primary_classifier, lineage_click, mode_data)
        key = panel_render_key(ptype, args, extra=(shared.get("store_rev"), store_generation(_figure_cache, store)))
        # A figure with a note is drawn every time and never cached, and its columns are
        # reported so _clear_dropped_panel_columns clears them from the panel's config at
        # the next view change. The note is not in the key: a column the panel already
        # noted falls back exactly as the cleared config will, so the figure on screen
        # keeps its note until the view changes and the next one is drawn (and cached)
        # clean, whether or not the clear has landed yet.
        noted = set((report or {}).get("dropped") or ())
        if dropped and not noted.issuperset(dropped):
            fig = add_dropped_notice(_panel_figure(ptype, **args), dropped)
            return fig, key, {"key": key, "dropped": list(dropped)}
        # A render with nothing left out retires the report, so no later clear acts on it.
        report_out = None if report and not dropped else no_update
        if key == rendered:
            return no_update, no_update, report_out
        fig = _figure_cache.get(key)
        if fig is None:
            fig = _panel_figure(ptype, **args)
            _figure_cache.put(key, fig)
        return fig, key, report_out

    # A panel's own X / Y / Color, or its "Color by classifier" run, on a column the
    # store no longer has is drawn from the rail's with a note (drop_missing_columns),
    # and the render reports the columns. The next filter or display change clears the
    # noted names from the panel's config, so later figures are drawn clean and a saved
    # view does not keep them. The report is read as State: a clear it triggered would
    # close a callback loop, dv-panels -> each panel's dv-panel-cfg -> its render -> its
    # report -> dv-panels. Only the names a panel noted are cleared; a column lost since
    # (another rebuild, a loaded view) is noted by its next render first.
    @callback(
        Output("dv-panels", "data", allow_duplicate=True),
        Input("dv-filter-state", "data"),
        Input("dv-panel-shared", "data"),
        State({"type": PANEL_DROPPED_TYPE, "panel": ALL}, "data"),
        State({"type": PANEL_DROPPED_TYPE, "panel": ALL}, "id"),
        State("dv-panels", "data"),
        State("dv-classifier", "value"),
        prevent_initial_call=True,
    )
    def _clear_dropped_panel_columns(_filter_state, _shared, reports, report_ids, panels, primary_classifier):
        noted = {
            str(i.get("panel")): {str(c) for c in r.get("dropped") or ()}
            for i, r in zip(report_ids or [], reports or [], strict=False)
            if r
        }
        if not noted:
            return no_update
        primary = _normalize_dropdown(primary_classifier)
        have = {str(c) for c in store.all_columns()}
        out = panels
        for panel in panels or []:
            pid = str(panel.get("id")) if isinstance(panel, dict) else None
            if pid not in noted:
                continue
            # Every name in the panel's config that it did not note counts as present.
            ys = panel.get("y")
            named = {panel.get("x"), panel.get("color_by"), classifier_color_column(panel.get("classifier"), primary)}
            named.update([ys] if isinstance(ys, str) else ys or [])
            keep = {str(n) for n in named if n is not None} - noted[pid]
            cleared = clear_dropped_columns(out, have | keep, ids=[pid], primary_classifier=primary, classifiers=True)
            out = out if cleared is None else cleared
        return no_update if out is panels else out

    # Introspection for tests: the shared figure builder and the figure cache.
    app._bfs_panel_figure = _panel_figure  # type: ignore[attr-defined]
    app._bfs_figure_cache = _figure_cache  # type: ignore[attr-defined]
