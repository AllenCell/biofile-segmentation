"""The primary lineage panel: its body, figure, click selection and QC export."""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Sequence
from pathlib import Path

from bfs2.analytics.lineage import (
    lineage_ancestors,
    lineage_subgraph,
    lineage_tree_group,
    subtree_for_tracks,
)
from bfs2.analytics.track_plots import selection_to_track_ids
from bfs2.ui.dashboard.chart_spec import chart_interval_min, x_units_to_chart
from bfs2.ui.dashboard.context import PRIMARY_LINEAGE_PANEL_ID, ViewerContext, _maximize_control, dv_verbose

__all__ = [
    "lineage_click_to_group",
    "lineage_filter_key",
    "lineage_filter_redraw",
    "lineage_focus_tracks",
    "lineage_path_tracks",
    "lineage_render_graph",
    "lineage_reselect",
    "lineage_selection_to_group",
    "lineage_should_fit",
    "lineage_view_group",
    "register",
    "resolve_lineage_selection",
]

log = logging.getLogger(__name__)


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


def lineage_filter_key(scene: str | None, tracks: Sequence | None) -> str:
    """What the primary lineage reads from the shared filter state, as one key (pure).

    The lineage figure depends on the scene and the explicit track selection only;
    the class, timepoint, numeric and QC filters never change it. The
    ``dv-filter-state`` store carries all of them, so the lineage callback compares
    this key with the one it last drew (``dv-lineage-rendered``) and skips a filter
    change that leaves both alone.
    """
    return json.dumps([scene, [str(t) for t in tracks or ()]])


def lineage_filter_redraw(triggered: Collection[str], key: str, rendered: str | None) -> tuple[bool, bool]:
    """Decide what a lineage callback run does with the filter state (pure).

    ``triggered`` holds the ``"<id>.<prop>"`` inputs that fired it, ``key`` is
    :func:`lineage_filter_key` of the current state and ``rendered`` the key the
    figure was last drawn with (``None`` until the first draw, and again after the
    graph is re-mounted). Returns ``(skip, moved)``:

    - ``skip``: only the filter state fired and the scene and track selection are
      what the figure already shows, so nothing is redrawn;
    - ``moved``: the filter state fired with a new scene or track selection after a
      previous draw, a genuine focus change the view re-fits to (as a ``dv-scene``
      or ``dv-tracks`` trigger did before the filters were collected into one store).
    """
    fired = "dv-filter-state.data" in triggered
    skip = fired and set(triggered) == {"dv-filter-state.data"} and key == rendered
    moved = fired and rendered is not None and key != rendered
    return skip, moved


def _primary_lineage_body(view: str | None = None):
    import dash_mantine_components as dmc
    from dash import dcc, html
    from dash_iconify import DashIconify

    # F20: the dendrogram self-sizes by node count, so its Graph is NOT
    # responsive (else it would shrink the sized figure) and lives in a
    # both-axes scroll box. ``view`` seeds the view-mode switch, so a grid
    # rebuild keeps the mode the user (or a loaded view) chose.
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
                                value=view or LINEAGE_VIEW_PARENT_DAUGHTERS,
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
                            _maximize_control(PRIMARY_LINEAGE_PANEL_ID),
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
            # The scene + track selection the lineage figure was last drawn for
            # (lineage_filter_key), so a filter change it does not read redraws
            # nothing. It mounts with the graph, so a re-mounted graph always draws.
            dcc.Store(id="dv-lineage-rendered", data=None),
        ],
        gap=4,
        style={"height": "100%"},
    )


def register(app, vctx: ViewerContext) -> None:
    """Register the lineage figure, lineage-click selection and lineage QC export callbacks."""
    from dash import Input, Output, State, callback, clientside_callback, ctx, no_update

    store = vctx.store
    cfg = vctx.cfg
    volume_col = vctx.volume_col

    # M2 (v3.1-review): the scatter3d->lineage zoom focus (dv-lineage-focus) is
    # scoped to the CURRENT scene's lineage. A stale focus from another scene — or
    # one left over after the user explicitly clears the lineage selection — would
    # silently keep zooming the lineage to an unrelated/irrelevant subtree. Clear it
    # to None on a genuine scene change AND on "Clear lineage" so the lineage view
    # returns to the full tree until a new scatter3d point is clicked. An already
    # clear focus is left alone: Dash re-fires this callback whenever the grid is
    # patched (dv-lineage-clear lives inside a grid item), and re-writing None would
    # redraw the primary lineage on every panel add.
    @callback(
        Output("dv-lineage-focus", "data", allow_duplicate=True),
        Input("dv-scene", "value"),
        Input("dv-lineage-clear", "n_clicks"),
        State("dv-lineage-focus", "data"),
        prevent_initial_call=True,
    )
    def _clear_lineage_focus(_scene, _clear, current):
        return no_update if current is None else None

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
        # C5: the scene the filter state resolved ("All scenes" is no scene), not the raw picker.
        State("dv-filter-state", "data"),
        State("dv-lineage-qc-trueiou", "checked"),
        prevent_initial_call=True,
    )
    def _export_lineage_qc(_n, filter_data, trueiou):
        # Surface ANY failure to the status text (and the log) instead of silently
        # doing nothing — the export used to fail with no message when something
        # downstream raised. The actual traceback lands in the JSONL via log.exception.
        # The second return value clears the button spinner set by the clientside
        # callback above, whether the export succeeds or raises.
        if not cfg.project_root:
            return "Open a project first.", False
        state = vctx.filter_state(filter_data)
        scene = state.scene if state is not None else None
        if scene is None:
            return "Pick one scene: the lineage QC report covers one scene's lineage.", False
        try:
            return _lineage_qc_export(scene, trueiou), False
        except Exception as exc:  # report to the user, never silently fail
            log.exception("[DV] lineage QC export failed")
            return f"Export failed: {type(exc).__name__}: {exc}", False

    # F7/F28/F37: render the interactive lineage tree for the current scene,
    # highlighting the currently-selected track group AND framing the view. F41:
    # when a scatter3d point was clicked (dv-lineage-focus) that single track's
    # subtree takes precedence (focus_track); with an EXPLICIT track filter the view
    # frames exactly that group's parent+daughter subtrees; with NO track filter
    # focus_tracks=None so the FULL tree is fitted and zoomable. The focus is stored
    # even when the lineage panel isn't shown, so switching back applies it.
    @callback(
        Output("dv-lineage", "figure"),
        Output("dv-lineage-rendered", "data"),
        # P1-05: the scene and track selection come from the one collected filter
        # state. The lineage reads nothing else from it, so a filter change that
        # leaves both alone redraws nothing (lineage_filter_redraw).
        Input("dv-filter-state", "data"),
        Input("dv-lineage-focus", "data"),
        # F35: no dv-panels Input — adding/removing extra panels patches the grid
        # and leaves dv-lineage mounted with its figure, and a full grid rebuild
        # re-seeds it anyway (Dash re-runs every callback whose output it mounts).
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
        State("dv-lineage-rendered", "data"),
    )
    def _update_lineage(
        filter_data, focus_track, _reset, _store_rev, x_units, mode, interval_min, last_click, rendered
    ):
        from bfs2.analytics.lineage import build_lineage_tree_figure, load_lineage, load_track_time_spans

        state = vctx.filter_state(filter_data)
        if state is None:  # the filter collector has not run yet
            return no_update, no_update
        scene, tracks = state.scene, list(state.tracks)
        drawn = lineage_filter_key(scene, tracks)
        skip, moved = lineage_filter_redraw(ctx.triggered_prop_ids, drawn, rendered)
        if skip:
            return no_update, no_update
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
        # reruns (dv-store-rev / X-units relabel / a re-mount) pass fit_focus=False so
        # no explicit range is set and the user's manual zoom/pan persists — letting
        # them freely zoom OUT instead of snapping back to one level.
        fit_focus = lineage_should_fit(ctx.triggered_id) or moved
        figure = build_lineage_tree_figure(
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
        return figure, drawn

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
        # C5: the scene the filter state resolved, not the raw picker.
        State("dv-filter-state", "data"),
        State("dv-lineage-clicked", "data"),
        State("dv-tracks", "value"),
        prevent_initial_call=True,
    )
    def _lineage_select(click, selected, _clear, mode, filter_data, last_click, tracks):
        # Clear: release any lineage isolation -> all tracks (empty selection).
        if ctx.triggered_id == "dv-lineage-clear":
            return [], None
        from bfs2.analytics.lineage import load_lineage

        state = vctx.filter_state(filter_data)
        scene = state.scene if state is not None else None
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
