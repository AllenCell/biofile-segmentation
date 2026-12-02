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

This module only assembles the app (P0-07). :func:`build_viewer_context` derives
the launch-time :class:`~bfs2.ui.dashboard.context.ViewerContext` once, and
:func:`build_dash_app` places each module's ``components(vctx)`` in the layout and
calls each module's ``register(app, vctx)``. The pure helpers and the callbacks
live in the modules beside it (``rail``, ``panels``, ``chart_callbacks``,
``selection``, ...). ALL heavy imports (``dash``, ``dash_mantine_components``,
``dash_iconify``, ``dash_ag_grid``, ``plotly``) happen inside functions, so
importing any dashboard module never requires those packages.
"""

from __future__ import annotations

import importlib
import os

from bfs2.ui.dashboard import (
    assistant_bridge,
    batch_qc_panel,
    chart_callbacks,
    context_menu,
    embedding_panel,
    export_callbacks,
    export_data_callbacks,
    feature_browser,
    filter_chips,
    filter_state,
    fit_panel,
    header,
    kpi_row,
    lineage_panel,
    panels,
    plate_map_editor,
    plate_map_panel,
    projects_rail,
    rail,
    selection,
    table_panel,
    view_config,
    view_snapshot_callbacks,
)
from bfs2.ui.dashboard.context import DashboardConfig, ViewerContext, make_color_map_fn
from bfs2.ui.dashboard.export_callbacks import MP4_POLL_INTERVAL_MS
from bfs2.ui.dashboard.filter_spec_builder import make_filter_spec_fn, slider_bounds
from bfs2.ui.dashboard.mode_state import lineage_allowed, resolve_viewer_mode
from bfs2.ui.dashboard.panels import default_unified_panels, make_axis_context_fn
from bfs2.ui.dashboard.rail import NAVBAR_WIDTHS, classifier_options
from bfs2.ui.dashboard.selection import _push_to_napari

__all__ = [
    "BFS_THEME",
    "COMPONENT_LIBRARIES",
    "build_dash_app",
    "build_viewer_context",
    "select_react_for_dmc",
]


# The component libraries the modules build with. Dash 4.5 fails a callback whose
# run first imports one (ImportedInsideCallbackError, an HTTP 500 for it and for every
# callback running beside it), and the grid callback, not the layout, builds the first
# table panel, so build_dash_app loads them all before the app serves.
COMPONENT_LIBRARIES = ("dash_ag_grid", "dash_dynamic_grid_layout", "dash_iconify", "dash_mantine_components")

# BFS dark theme passed to MantineProvider.
BFS_THEME = {
    "primaryColor": "indigo",
    "fontFamily": "Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif",
    "defaultRadius": "md",
}


def select_react_for_dmc(dmc_version: str) -> str | None:
    """Switch Dash to React 19 when DMC 3+ is installed; return the version set.

    DMC 3 (Mantine 9) throws on React 18 and the viewer renders a blank page, yet
    Dash 4.5 still serves React 18.3.1 unless asked for 19 -- through the
    ``REACT_VERSION`` env var or ``_set_react_version``, both marked experimental.
    A ``REACT_VERSION`` already set is left to Dash.
    """
    if int(dmc_version.split(".")[0]) < 3 or os.environ.get("REACT_VERSION"):
        return None
    from dash import _dash_renderer

    react19 = [v for v in _dash_renderer._available_react_versions if v.startswith("19.")]
    if not react19:
        raise RuntimeError(
            f"dash-mantine-components {dmc_version} needs React 19, which this Dash "
            f"({_dash_renderer.__version__} renderer) does not ship. Upgrade Dash: "
            'uv pip install "dash>=4.5"'
        )
    version = max(react19, key=lambda v: tuple(int(p) for p in v.split(".")))
    _dash_renderer._set_react_version(version)
    return version


def build_viewer_context(store, cfg: DashboardConfig) -> ViewerContext:
    """Derive, once per launch, what the dashboard modules share about ``store`` and ``cfg``."""
    numeric_cols = store.numeric_feature_columns()
    categorical_cols = store.categorical_columns()
    all_cols = store.all_columns()
    scenes = store.scenes()
    # The confidence column always exists (all NULL without a classifier run), so
    # the filter is offered, and applied, only when the column holds a value.
    has_confidence = "confidence" in all_cols and store.column_median("confidence") is not None
    # F39/F40: the selectable classifier prediction runs (name + timestamp, newest
    # first). The first is the default PRIMARY run the store discovers; the active
    # selection comes from the store's resolved sources (which run drives
    # predicted_class / which extras are merged for comparison).
    classifier_opts = classifier_options(cfg.project_root)
    sources = getattr(store, "sources", None)
    active_primary = getattr(sources, "predictions_name", None)
    active_extras = [s.name for s in getattr(sources, "extra_predictions", ()) or ()]
    # predicted_class is always a column (all NULL without a classifier run), so only a
    # resolved run means there is a class to colour by: otherwise the default Color
    # was an all-NULL column, which left bar blank and stacked_area "No data".
    has_predictions = bool(active_primary) and "predicted_class" in categorical_cols
    # Several projects open on the Dataset colour (each row's project).
    default_color = projects_rail.default_color(store, "predicted_class" if has_predictions else None)

    default_scene = scenes[0] if scenes else None
    # A scene with no tracking results (e.g. fixed single-timepoint samples with only
    # segmentation + features + classifications) opens on an object scatter and an
    # object table instead of per-track plots that would have nothing to draw. Judged
    # on the scene the viewer opens on, so a partly tracked project still fits it.
    tracked = bool(store.track_ids(default_scene))
    presets_root = cfg.project_root or "."
    tp_lo, tp_hi = store.column_range("timepoint") if "timepoint" in all_cols else (0.0, 0.0)
    tp_b = slider_bounds(tp_lo, tp_hi)
    tp_min = int(tp_lo)
    tp_max = int(tp_hi) if tp_hi > tp_lo else tp_min
    # The µm³ volume column (lineage QC's division volume conservation needs it).
    volume_col = store.volume_column()
    # F14: the size column the outlier rule judges: the volume, else a 2-D table's
    # µm² area. The outlier controls are hidden when there is neither.
    size_col = store.size_column()
    # The view mode (tracking / timelapse / plate / single) is judged over every
    # scene: --mode > the project's saved choice > detected from the data.
    traits = store.dataset_traits()
    view_mode = resolve_viewer_mode(cfg.mode, presets_root, traits)
    # F35: the default unified panel set (the primaries) + their geometry. The F30
    # bootstrap ADDS the extra palette panels on top of these. Outside tracking the
    # lineage is parked hidden instead (its controls stay mounted).
    default_panels = default_unified_panels(include_lineage=lineage_allowed(view_mode.mode, traits))

    return ViewerContext(
        store=store,
        cfg=cfg,
        filter_spec_fn=make_filter_spec_fn(store, has_confidence, size_col),
        color_map_fn=make_color_map_fn(store),
        # Routed to the clicked scene's project when the store holds several.
        push_to_napari=projects_rail.napari_pusher(cfg, store, _push_to_napari),
        axis_context_fn=make_axis_context_fn(store, all_cols, numeric_cols, categorical_cols),
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        all_cols=all_cols,
        scenes=scenes,
        default_scene=default_scene,
        has_confidence=has_confidence,
        classifier_opts=classifier_opts,
        active_primary=active_primary,
        active_extras=active_extras,
        has_predictions=has_predictions,
        default_color=default_color,
        tracked=tracked,
        presets_root=presets_root,
        tp_b=tp_b,
        tp_min=tp_min,
        tp_max=tp_max,
        volume_col=volume_col,
        size_col=size_col,
        default_panels=default_panels,
        traits=traits,
        view_mode=view_mode,
    )


def build_dash_app(store, cfg: DashboardConfig | None = None):
    """Build the Dash application for ``store``.

    Imports Dash + DMC lazily so importing this module never requires those
    packages. The layout is assembled from each module's ``components(vctx)``; every
    module then registers its callbacks (on Dash's global callback registry).
    """
    import dash_mantine_components as dmc
    from dash import Dash, dcc, html

    for library in COMPONENT_LIBRARIES:
        importlib.import_module(library)
    select_react_for_dmc(dmc.__version__)
    cfg = cfg or DashboardConfig()
    vctx = build_viewer_context(store, cfg)

    app = Dash(__name__, title="BFS Data Viewer")

    toolbar, grid_card = panels.components(vctx)

    # F73: every NON-visual component (intervals, stores, downloads) lives in a
    # single display:none container so it never becomes a zero-height flex item
    # (with gap/padding) in the main column — they only need to exist in the DOM
    # for the callbacks to bind. Previously these sat inside the visible Stack.
    # A store that starts empty is created WITHOUT ``data`` (its callbacks still read
    # None): a dcc.Store mounted with data=None writes data back on mount, a change
    # that runs every callback taking it as an Input on each page load.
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
            dcc.Store(id="dv-last-hover"),
            # F67: the id of the panel the right-click config menu currently
            # targets. The clientside contextmenu handler sets it (via
            # set_props) to the panel under the cursor when the menu opens;
            # the config-control callbacks edit THAT panel's dv-panels entry.
            dcc.Store(id="dv-ctx-panel"),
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
            # The view the main chart shows (fit_context), written with every
            # render. Fits and the retained selection are stamped with it, so a
            # fit is cleared once the scene, chart type, X, Y or filters change.
            dcc.Store(id="dv-chart-context"),
            # F28: the scatter3d-clicked track id the lineage panel focuses on
            # (zooms to that track's parent/daughter subtree). Persisted even
            # when the lineage panel isn't shown, so it applies once it is.
            dcc.Store(id="dv-lineage-focus"),
            # The last lineage click/lasso: {"seeds": [clicked track ids], "tracks":
            # [the dv-tracks selection it set]}, so a dv-lineage-view switch can
            # regroup the same clicked track (lineage_reselect) and the full-tree
            # view can highlight its ancestry (lineage_path_tracks).
            dcc.Store(id="dv-lineage-clicked"),
            # REVIEW-MED3: category-filter VALUES pending restore from a loaded
            # view config. The cat-vals options are repopulated when the column
            # changes (clearing values), so a restore stashes the values here
            # and _update_cat_filter_values re-applies the valid ones.
            dcc.Store(id="dv-cat-vals-pending"),
            # F35: the FULL unified panel MODEL — an ordered list of
            # {"id", "type"} dicts covering EVERY panel (the two primary
            # singletons FIRST, then palette-added extras). The single
            # dv-grid is rebuilt from this; save/load round-trips it into a
            # view config. Seeded with the two primaries so the default view
            # renders the editable chart + lineage.
            dcc.Store(id="dv-panels", data=vctx.default_panels),
            # The panel ids whose items dv-grid actually has mounted. Written by
            # _render_grid together with dv-grid.items, so Dash keeps or drops both
            # as one response (see the launch race noted in _render_grid).
            dcc.Store(id="dv-grid-item-ids", data=[p["id"] for p in vctx.default_panels]),
            # F38: the id of the currently MAXIMIZED panel (full-view), or
            # None for the normal grid view. Toggled by the per-panel
            # maximize control / the maximized-view close (✕) button; drives
            # the grid's itemLayout (maximize_item_layout) so the chosen
            # panel fills the grid and the others are parked out of view —
            # WITHOUT tearing down any panel's DOM (no blank graphs).
            dcc.Store(id="dv-maximized"),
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
            # The lineage body, parked here (mounted, hidden) by view modes without it.
            panels.lineage_parking(vctx),
            *filter_state.components(vctx),
            *projects_rail.hidden_components(vctx),
            *plate_map_panel.components(vctx),
            *embedding_panel.components(vctx),
            *assistant_bridge.components(vctx),
        ],
        style={"display": "none"},
    )

    # F73: the main content is an explicit TOP-ALIGNED flex column that fills the
    # viewport below the 64px header (less the AppShell md padding). The compact KPI
    # strip is the top row (P1-11), then the Add-panel toolbar and the plot GRID,
    # which flex-grows, so the draggable panels occupy the canvas to the right of the
    # filter rail; the regression Fit controls sit BENEATH the grid. Previously a
    # dmc.Stack inside a fixed-height dmc.ScrollArea bottom-aligned the whole block,
    # leaving a tall empty dark band above the figures with the plots crushed at the bottom.
    main = dmc.AppShellMain(
        html.Div(
            [
                *kpi_row.components(vctx),
                toolbar,
                *filter_chips.components(vctx),
                *view_config.components(vctx),
                grid_card,
                *fit_panel.components(vctx),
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

    app.layout = dmc.MantineProvider(
        # defaultColorScheme (not forceColorScheme) so the header light/dark
        # toggle's clientside callback can actually switch schemes; dark is the
        # initial value.
        defaultColorScheme="dark",
        theme=BFS_THEME,
        children=[
            dmc.AppShell(
                [*header.components(vctx), *rail.components(vctx), main],
                header={"height": 64},
                # Widened default (was 330) so long control/header labels aren't
                # truncated and more filter rows fit; the Rail width control adjusts it.
                navbar={"width": NAVBAR_WIDTHS["wide"], "breakpoint": "sm", "collapsed": {"mobile": False}},
                padding="md",
                id="dv-appshell",
            ),
            *context_menu.components(vctx),
            *selection.components(vctx),
            # The last numeric rail X, so the chart-type axis resolver can restore
            # it when the chart type goes bar -> scatter.
            dcc.Store(id="dv-x-scatter-memory"),
            *feature_browser.components(vctx),
            # The drawer, its stores, interval and download (its button is in the header).
            *batch_qc_panel.drawer_components(vctx),
            *export_data_callbacks.components(vctx),
            *view_snapshot_callbacks.components(vctx),
        ],
    )
    # The default Color's colour map, stashed for tests/introspection (the panel
    # wrapper is stashed the same way by panels.register).
    app._bfs_color_map = vctx.color_map_fn(vctx.default_color)  # type: ignore[attr-defined]

    header.register(app, vctx)
    table_panel.register(app, vctx)
    rail.register(app, vctx)
    projects_rail.register(app, vctx)
    panels.register(app, vctx)
    selection.register(app, vctx)
    lineage_panel.register(app, vctx)
    chart_callbacks.register(app, vctx)
    kpi_row.register(app, vctx)
    export_callbacks.register(app, vctx)
    fit_panel.register(app, vctx)
    context_menu.register(app, vctx)
    view_config.register(app, vctx)
    filter_state.register(app, vctx)
    feature_browser.register(app, vctx)
    filter_chips.register(app, vctx)
    plate_map_panel.register(app, vctx)
    plate_map_editor.register(app, vctx)
    embedding_panel.register(app, vctx)
    batch_qc_panel.register(app, vctx)
    assistant_bridge.register(app, vctx)
    export_data_callbacks.register(app, vctx)
    view_snapshot_callbacks.register(app, vctx)
    return app
