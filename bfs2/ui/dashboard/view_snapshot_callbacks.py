"""The whole-view snapshot export (P3-17): every panel, the filters, the KPIs and the view config.

The Views menu's "Snapshot (HTML)" writes one self-contained HTML file (plotly.js
inline, so it opens offline) holding every panel figure in grid order, the table
panels' loaded rows, the KPI cards, a plain-language list of the active filters
(QC rules included) and the view config JSON that restores the layout.
"Snapshot (zip)" writes the same HTML plus each figure's JSON, ``filters.txt``,
``kpis.csv``, ``view_config.json`` and a manifest. The file is built on a
background thread and delivered through the export banner and its poll
(:mod:`bfs2.ui.dashboard.export_data_callbacks`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bfs2.analytics.figure_export import default_export_dir, export_basename
from bfs2.analytics.view_snapshot import (
    SnapshotKpi,
    SnapshotPanel,
    build_view_snapshot_html,
    describe_filter_spec,
    write_view_snapshot,
)
from bfs2.ui.dashboard.context import PRIMARY_CHART_PANEL_ID, PRIMARY_LINEAGE_PANEL_ID, ViewerContext
from bfs2.ui.dashboard.embedding_panel import merge_embedding_settings
from bfs2.ui.dashboard.export_data_callbacks import (
    BANNER_ID,
    EXPORT_JOBS,
    JOBS_STORE_ID,
    POLL_ID,
    ExportJobs,
    banner_outputs,
)
from bfs2.ui.dashboard.filter_state import CATEGORICAL_SPEC_ID, NUMERIC_SPEC_ID
from bfs2.ui.dashboard.kpi_row import read_recorded_interval_min, view_kpis
from bfs2.ui.dashboard.mode_state import mode_from_store
from bfs2.ui.dashboard.panels import merge_panel_classifiers, panel_type_map, sync_layout
from bfs2.ui.dashboard.view_config import (
    PRESET_CONTROL_IDS,
    PRESET_CONTROL_KEYS,
    serialize_view_config,
    view_settings_states,
)

__all__ = [
    "SNAPSHOT_TABLE_ROWS",
    "components",
    "register",
    "snapshot_panels",
    "start_view_snapshot",
]

# Rows of each table panel copied into the snapshot (the panel's loaded rows, capped).
SNAPSHOT_TABLE_ROWS = 200

_BUTTONS = {"dv-export-snapshot-html": "html", "dv-export-snapshot-zip": "zip"}


def _figure_title(figure: Any) -> str:
    title = ((figure or {}).get("layout") or {}).get("title")
    text = title.get("text") if isinstance(title, Mapping) else title
    return str(text).strip() if text else ""


def _type_label(ptype: str) -> str:
    return ptype.replace("_", " ").capitalize()


def snapshot_panels(
    panels: list[dict] | None,
    layout: list[dict] | None,
    *,
    main_figure: Any = None,
    lineage_figure: Any = None,
    graph_figures: Mapping[str, Any] | None = None,
    tables: Mapping[str, tuple[Sequence[str], Sequence[Mapping[str, Any]]]] | None = None,
    max_table_rows: int = SNAPSHOT_TABLE_ROWS,
) -> list[SnapshotPanel]:
    """The view's panels in grid order (top to bottom, left to right) as snapshot panels (pure).

    The primary chart and lineage take ``main_figure`` / ``lineage_figure``; other
    graph panels their entry in ``graph_figures``; table panels the first
    ``max_table_rows`` of their loaded rows (``tables``: columns and row dicts). A
    panel with nothing captured (a non-graph panel type, or a figure not drawn
    yet) is kept with a note, so the snapshot says what it left out.
    """
    types = panel_type_map(panels)
    geometry = {g["i"]: g for g in sync_layout(panels, layout)}
    order = sorted(
        types, key=lambda pid: (int(geometry.get(pid, {}).get("y", 0)), int(geometry.get(pid, {}).get("x", 0)))
    )
    graph_figures = graph_figures or {}
    tables = tables or {}
    out: list[SnapshotPanel] = []
    for pid in order:
        ptype = types[pid]
        figure = None
        table = None
        if pid == PRIMARY_CHART_PANEL_ID:
            figure, kind = main_figure, "main chart"
        elif pid == PRIMARY_LINEAGE_PANEL_ID:
            figure, kind = lineage_figure, "lineage"
        else:
            kind = ptype
            figure = graph_figures.get(pid)
            if pid in tables:
                columns, rows = tables[pid]
                table = (
                    tuple(str(c) for c in columns),
                    tuple(tuple(r.get(c) for c in columns) for r in list(rows)[:max_table_rows]),
                )
        has_data = bool(figure and (figure.get("data") or figure.get("layout")))
        title = (_figure_title(figure) if has_data else "") or _type_label(kind)
        note = ""
        if table is not None:
            note = f"first {len(table[1]):,} loaded rows" if table[1] else "no rows loaded"
        elif not has_data:
            drawable = pid in graph_figures or pid in (PRIMARY_CHART_PANEL_ID, PRIMARY_LINEAGE_PANEL_ID)
            note = "not drawn when the snapshot was taken" if drawable else "this panel type has no figure to capture"
        out.append(SnapshotPanel(title, kind, figure if has_data else None, table, note))
    return out


def start_view_snapshot(
    vctx: ViewerContext,
    fmt: str,
    *,
    filter_data: Any,
    y: Any,
    mode_data: Any,
    kpi_data: Any,
    rail_interval: Any,
    classifier: str | None,
    panels: list[SnapshotPanel],
    view_config: dict,
    jobs: ExportJobs = EXPORT_JOBS,
    background: bool = True,
) -> str:
    """Build and write the snapshot on a background job; return the job id.

    The KPI cards and the filter description are computed from the same filter
    state the views drew with, inside the job, so the click returns at once.
    ``classifier`` is the primary classifier run selected when the snapshot was
    requested (the views drew with it), recorded in the provenance.
    """
    root = vctx.cfg.project_root
    state = vctx.filter_state(filter_data)
    spec = vctx.filter_spec(state) if state is not None else None
    mode = mode_from_store(mode_data, vctx.view_mode.mode)
    scene = getattr(spec, "scene", None)
    stem = export_basename("view", project=root or None, scene=scene or "all-scenes", chart_type=mode)
    out_dir = default_export_dir(root or ".")

    def work() -> tuple[Path, str]:
        kpis = view_kpis(vctx, filter_data, y, mode_data, kpi_data, rail_interval, read_recorded_interval_min(root))
        cards = [SnapshotKpi(c.label, c.value, c.sub) for c in (kpis.cards if kpis else [])]
        filters = describe_filter_spec(spec, bounds={"timepoint": (vctx.tp_min, vctx.tp_max)})
        provenance = {
            "project": root or "(none)",
            "view mode": mode,
            "scope": scene or "all scenes",
            "classifier run": classifier or "(none)",
        }
        document = build_view_snapshot_html(
            panels,
            filters=filters,
            kpis=cards,
            view_config=view_config,
            provenance=provenance,
            title=f"Data Viewer snapshot · {Path(root).name if root else 'project'}",
            subtitle=kpis.caption if kpis else "",
        )
        path = write_view_snapshot(
            out_dir, stem, document, fmt=fmt, panels=panels, filters=filters, kpis=cards, view_config=view_config
        )
        return path, f"{len(panels)} panel(s), {len(filters)} active filter(s)"

    return jobs.start("View snapshot", work, background=background)


def components(vctx: ViewerContext) -> list:
    """Nothing of its own: the buttons sit in the Views menu (export_data_callbacks.export_menu_section)."""
    return []


def register(app, vctx: ViewerContext) -> None:
    """Register the snapshot buttons; delivery goes through the export poll."""
    from dash import ALL, Input, Output, Patch, State, callback, ctx, no_update

    @callback(
        Output(JOBS_STORE_ID, "data", allow_duplicate=True),
        Output(POLL_ID, "disabled", allow_duplicate=True),
        Output(BANNER_ID, "hide", allow_duplicate=True),
        Output(BANNER_ID, "title", allow_duplicate=True),
        Output(BANNER_ID, "children", allow_duplicate=True),
        Output(BANNER_ID, "color", allow_duplicate=True),
        Input("dv-export-snapshot-html", "n_clicks"),
        Input("dv-export-snapshot-zip", "n_clicks"),
        State("dv-filter-state", "data"),
        State("dv-y", "value"),
        State("dv-mode-resolved", "data"),
        State("dv-interval-min", "value"),
        State("dv-panels", "data"),
        State("dv-grid", "currentLayout"),
        State("dv-chart", "figure"),
        State("dv-lineage", "figure"),
        State({"type": "dv-panel-graph", "panel": ALL}, "figure"),
        State({"type": "dv-panel-graph", "panel": ALL}, "id"),
        State({"type": "dv-panel-table", "panel": ALL}, "rowData"),
        State({"type": "dv-panel-table", "panel": ALL}, "columnDefs"),
        State({"type": "dv-panel-table", "panel": ALL}, "id"),
        State(NUMERIC_SPEC_ID, "data"),
        State(CATEGORICAL_SPEC_ID, "data"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "value"),
        State({"type": "dv-panel-classifier", "panel": ALL}, "id"),
        *(State(cid, "value") for cid in PRESET_CONTROL_IDS.values()),
        # The fit card's, the KPI strip's and the embedding panels' settings, as a saved view reads them.
        *view_settings_states(),
        prevent_initial_call=True,
    )
    def _export_view_snapshot(
        _html,
        _zip,
        filter_data,
        y,
        mode_data,
        rail_interval,
        panels,
        grid_layout,
        main_figure,
        lineage_figure,
        graph_figs,
        graph_ids,
        table_rows,
        table_cols,
        table_ids,
        numeric,
        categorical,
        clf_vals,
        clf_ids,
        *rest,
    ):
        fmt = _BUTTONS.get(str(ctx.triggered_id))
        if fmt is None:
            return (no_update,) * 6
        panel_list = panels or vctx.default_panels
        tables = {
            str(tid.get("panel")): ([c.get("field") for c in cols or [] if c.get("field")], rows or [])
            for tid, cols, rows in zip(table_ids or [], table_cols or [], table_rows or [], strict=False)
        }
        snap = snapshot_panels(
            panel_list,
            grid_layout,
            main_figure=main_figure,
            lineage_figure=lineage_figure,
            graph_figures={
                str(gid.get("panel")): fig for gid, fig in zip(graph_ids or [], graph_figs or [], strict=False)
            },
            tables=tables,
        )
        classifiers = {str(i.get("panel")): v for i, v in zip(clf_ids or [], clf_vals or [], strict=False)}
        n_controls = len(PRESET_CONTROL_KEYS)
        controls = dict(zip(PRESET_CONTROL_KEYS, rest[:n_controls], strict=True))
        fit, kpi_data, embed_vals, embed_ids = rest[n_controls:]
        merged = merge_panel_classifiers(panel_list, classifiers)
        config = serialize_view_config(
            merge_embedding_settings(merged, embed_ids or [], embed_vals or []),
            grid_layout,
            controls,
            numeric_filters=numeric,
            category_filters=categorical,
            column_range=vctx.store.column_range,
            mode=mode_from_store(mode_data, vctx.view_mode.mode),
            dims=vctx.traits.dims,
            fit=fit,
            kpi=kpi_data,
        )
        job = start_view_snapshot(
            vctx,
            fmt,
            filter_data=filter_data,
            y=y,
            mode_data=mode_data,
            kpi_data=kpi_data,
            rail_interval=rail_interval,
            classifier=controls["primary_classifier"],
            panels=snap,
            view_config=config,
        )
        title = f"Exporting the view snapshot ({fmt.upper()})…"
        # Appended as a Patch: the export poll removes finished jobs from the same list.
        added = Patch()
        added.append(job)
        return added, False, *banner_outputs(title, f"{len(snap)} panel(s).")
