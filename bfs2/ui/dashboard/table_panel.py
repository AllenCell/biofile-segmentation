"""The addable filtered-objects table panel (F46): its body and its grid callbacks."""

from __future__ import annotations

from bfs2.ui.dashboard.chart_spec import DEFAULT_MAX_OBJECTS
from bfs2.ui.dashboard.context import ViewerContext, _field, _maximize_control, _normalize_dropdown
from bfs2.ui.dashboard.panel_render import (
    PANEL_INPUT_TYPE,
    PanelFigureCache,
    panel_input_seed,
    panel_render_key,
    store_generation,
)

__all__ = [
    "TABLE_EXPORT_ALL_TYPE",
    "parse_table_page_size",
    "register",
    "table_column_defs",
    "table_columns_for",
    "table_row_limit",
    "table_rows_text",
]

# The pattern type of each table panel's "All rows" button; the server-side data
# export (export_data_callbacks) writes every filtered row with the table's columns.
TABLE_EXPORT_ALL_TYPE = "dv-panel-table-export-all"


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


def table_rows_text(loaded: int, total: int) -> str:
    """The table header's row count: ``"338 objects"``, or ``"first 500 of 4,962 objects"`` (pure).

    ``loaded`` is the number of rows the grid holds and ``total`` the exact number
    the filters select, so a capped table never reads as the whole set.
    """
    loaded, total = max(int(loaded), 0), max(int(total), 0)
    noun = "object" if total == 1 else "objects"
    if loaded >= total:
        return f"{total:,} {noun}"
    return f"first {loaded:,} of {total:,} {noun}"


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


def _table_panel_body(panel_id: str):
    """Body for a palette-added TABLE panel: a header + the filtered-objects grid (F46).

    F46: the data table is an ADDABLE panel (not an always-on bottom card). It
    binds the SAME shared filters as every other panel and carries its own
    rows-per-page control. The AgGrid's pattern-matching id
    ``{"type": "dv-panel-table", "panel": id}`` lets a per-panel (MATCH)
    callback fill each table panel from the shared filter state, and
    ``{"type": "dv-table-rendered", "panel": id}`` records the render key of the
    rows it holds so an unchanged table is not refetched; the rows-per-page Select id
    ``{"type": "dv-panel-table-page", "panel": id}`` drives its pagination.
    V5-REVIEW-MED3: an "Export CSV" button (id
    ``{"type": "dv-panel-table-export", "panel": id}``) restores the table's CSV
    export — a clientside callback flips the matching grid's ``exportDataAsCsv``
    so it downloads using the grid's ``csvExportParams``.
    """
    import dash_ag_grid as dag
    import dash_mantine_components as dmc
    from dash import dcc, html
    from dash_iconify import DashIconify

    return dmc.Stack(
        [
            dmc.Group(
                [
                    dmc.Group(
                        [
                            dmc.Text("Filtered objects", fw=600, size="sm"),
                            dmc.Text(id={"type": "dv-panel-table-count", "panel": panel_id}, size="xs", c="dimmed"),
                        ],
                        gap="xs",
                    ),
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
                            dmc.Tooltip(
                                dmc.Button(
                                    "Loaded rows",
                                    id={"type": "dv-panel-table-export", "panel": panel_id},
                                    n_clicks=0,
                                    size="xs",
                                    variant="light",
                                    className="dv-no-drag",
                                    leftSection=DashIconify(icon="tabler:file-download"),
                                ),
                                label="CSV of the rows this table holds (in the browser)",
                                withArrow=True,
                            ),
                            dmc.Tooltip(
                                dmc.Button(
                                    "All rows",
                                    id={"type": TABLE_EXPORT_ALL_TYPE, "panel": panel_id},
                                    n_clicks=0,
                                    size="xs",
                                    variant="light",
                                    color="teal",
                                    className="dv-no-drag",
                                    leftSection=DashIconify(icon="tabler:database-export"),
                                ),
                                label="Every filtered row with these columns, written on the server (no row cap)",
                                withArrow=True,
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
            dcc.Store(id={"type": "dv-table-rendered", "panel": panel_id}, data=None),
            # The filters, Y and store revision this table renders from (panel_render.PANEL_INPUT_TYPE).
            dcc.Store(id={"type": PANEL_INPUT_TYPE, "panel": panel_id}, data=panel_input_seed("table")),
        ],
        gap=4,
        style={"height": "100%"},
    )


def register(app, vctx: ViewerContext) -> None:
    """Register every table panel's rows, page size and CSV export callbacks."""
    from dash import ALL, MATCH, Input, Output, State, callback, clientside_callback, no_update

    store = vctx.store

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

    # Tracks which backing store the rendered keys below were built from (the
    # launcher's proxy swaps it on a reload), so a swapped store refetches.
    _generation = PanelFigureCache(maxsize=1)

    # F46: render each "table" panel's filtered-objects grid from the shared filter
    # state, one request per table panel (MATCH). The table is an ADDABLE panel
    # rather than an always-on bottom card, so a table panel appears only when the
    # user adds one; each binds the SAME scene / selection / filters as the charts.
    # AgGrid sorts / filters client-side on the fetched rows; the fetch is capped by
    # table_row_limit (lifted when a few tracks are isolated). A newly mounted table
    # panel renders on mount, and dv-table-rendered holds the render key of the rows
    # it shows so an unchanged table is not refetched or resent; the key folds in the
    # classifier rebuild revision (new columns). The grid's never-written ``id``
    # Input keeps the initial render from being dropped (see panels._render_extra_panel).
    @callback(
        Output({"type": "dv-panel-table", "panel": MATCH}, "columnDefs"),
        Output({"type": "dv-panel-table", "panel": MATCH}, "rowData"),
        Output({"type": "dv-table-rendered", "panel": MATCH}, "data"),
        Output({"type": "dv-panel-table-count", "panel": MATCH}, "children"),
        # P1-05: every rail filter (dv-filter-state), the Y and the classifier rebuild
        # revision (F39/F40: a rebuild swaps the store, new columns), as copied into THIS
        # table's input store. Only per-panel Inputs: see panel_render.PANEL_INPUT_TYPE.
        Input({"type": PANEL_INPUT_TYPE, "panel": MATCH}, "data"),
        Input({"type": "dv-panel-table", "panel": MATCH}, "id"),
        State({"type": "dv-table-rendered", "panel": MATCH}, "data"),
    )
    def _render_table_panel(panel_in, _table_id, rendered):
        panel_in = panel_in or {}
        y, store_rev = panel_in.get("y"), panel_in.get("store_rev")
        state = vctx.filter_state(panel_in.get("filter"))
        if state is None:  # the filter collector has not run yet
            return no_update, no_update, no_update, no_update
        y_cols = y if isinstance(y, list) else ([y] if y else [])
        primary = y_cols[0] if y_cols else None
        extra = tuple(y_cols[1:])
        # Per scene, like the charts: an untracked scene of a partly tracked project
        # gets the object-table columns and limit.
        scene_tracked = bool(store.track_ids(_normalize_dropdown(state.scene)))
        columns = table_columns_for(store, primary, extra, tracked=scene_tracked)
        fspec = vctx.filter_spec(state)
        limit = table_row_limit(state.track_ids, scene_tracked)
        key = panel_render_key(
            "table",
            {"columns": columns, "fspec": fspec, "limit": limit},
            extra=(store_rev, store_generation(_generation, store)),
        )
        if key == rendered:
            return no_update, no_update, no_update, no_update
        df = store.get_table_page(columns, spec=fspec, limit=limit)
        total = len(df)
        if total >= limit:  # capped: count every row the filters select
            rel = store.run_filtered(fspec)
            total = int(rel.fetchall(*rel.select("COUNT(*)"))[0][0])
        return table_column_defs(columns), df.to_dict("records"), key, table_rows_text(len(df), total)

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
