"""Server-side data exports (P3-16) and the export banner every export reports to (P3-18).

The Views menu's Export section writes, from the rows the shared filter state
selects:

- every filtered object with every column (CSV or Parquet, no row cap); the scope
  is the current filters or the same filters over all scenes;
- a per-group summary: one row per well (per scene without well metadata) with the
  object count and each numeric feature's median, mean, SD and quartiles;
- the class fractions per group (each class's count and share);
- and each table panel's "All rows" button writes every filtered row with that
  table's columns.

Each export runs in a background thread (:class:`ExportJobs`) and lands under
``<project>/visualizations/exports/`` with an :func:`~bfs2.analytics.figure_export.export_basename`
name. A poll hands the finished file to the browser when it is at most
:data:`~bfs2.analytics.table_export.EXPORT_DOWNLOAD_MAX_BYTES` (``dcc.send_file``
holds the whole file base64 in memory); a larger file stays in the folder and the
banner names its path. The banner (``dv-export-banner``) also reports the chart,
outlier, preset and snapshot exports.
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from bfs2.analytics.figure_export import default_export_dir, export_basename
from bfs2.analytics.table_export import (
    EXPORT_DOWNLOAD_MAX_BYTES,
    class_fractions_table,
    download_allowed,
    export_filtered,
    format_bytes,
    summarize_groups,
    summary_group_columns,
    write_frame,
)
from bfs2.ui.dashboard.context import ViewerContext, _normalize_dropdown
from bfs2.ui.dashboard.table_panel import TABLE_EXPORT_ALL_TYPE, table_columns_for

__all__ = [
    "BANNER_ID",
    "DOWNLOAD_MAX_BYTES",
    "EXPORT_JOBS",
    "EXPORT_POLL_INTERVAL_MS",
    "ExportJob",
    "ExportJobs",
    "banner_outputs",
    "components",
    "export_menu_section",
    "export_scope_spec",
    "poll_export_jobs",
    "register",
    "start_data_export",
]

log = logging.getLogger(__name__)

BANNER_ID = "dv-export-banner"
JOBS_STORE_ID = "dv-export-jobs"
POLL_ID = "dv-export-poll"
DOWNLOAD_ID = "dv-data-download"
# The job whose file the browser should download next (written by the poll).
READY_ID = "dv-export-ready"
EXPORT_POLL_INTERVAL_MS = 700
# The browser-download size guard the poll applies (a module attribute, so a test can lower it).
DOWNLOAD_MAX_BYTES = EXPORT_DOWNLOAD_MAX_BYTES
# A finished job is kept this long for a poll to report it, then dropped.
JOB_TTL_S = 3600.0

# What each data export button writes, by its id.
_KIND_BY_BUTTON = {
    "dv-export-rows": "rows",
    "dv-export-summary": "summary",
    "dv-export-classes": "classes",
}
_LABELS = {
    "rows": "Filtered objects",
    "summary": "Per-group summary",
    "classes": "Class fractions",
    "table": "Table rows",
    "view": "View snapshot",
}
_SUFFIX = {"csv": ".csv", "parquet": ".parquet"}


@dataclass(frozen=True)
class ExportJob:
    """One background export: ``state`` is ``running``, ``done`` or ``error``."""

    id: str
    label: str
    started: float
    state: str = "running"
    path: str | None = None
    detail: str = ""
    error: str = ""
    n_bytes: int = 0
    finished: float | None = None


class ExportJobs:
    """Background export jobs the banner polls (thread-safe; one registry per process).

    ``work`` runs on a daemon thread and returns ``(path, detail)``; an exception
    becomes the job's error, never a dead thread with nothing on screen.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, ExportJob] = {}
        self._ids = itertools.count(1)
        self._claimed: set[Path] = set()

    def claim(self, path: Path) -> Path:
        """Reserve the output file of a new export: ``path``, else ``<stem>-2<suffix>``, ``-3``, ...

        Export names carry a one-second timestamp, so two exports of one kind in the
        same second (a double click) would share one file and one ``.partial``: one
        job could fail on, or rename over, the other's. The first name that no file
        and no unfinished export holds is reserved until the job given it as
        ``claimed`` finishes (:meth:`start`).
        """
        with self._lock:
            out, n = path, 1
            while out in self._claimed or out.exists():
                n += 1
                out = path.with_name(f"{path.stem}-{n}{path.suffix}")
            self._claimed.add(out)
        return out

    def start(
        self,
        label: str,
        work: Callable[[], tuple[Path, str]],
        *,
        background: bool = True,
        claimed: Path | None = None,
    ) -> str:
        """Register a job and run ``work`` on a daemon thread (``background=False``: run it now).

        ``claimed`` is the path :meth:`claim` reserved for ``work``; it is released
        when the job finishes. Jobs that finished more than :data:`JOB_TTL_S` ago are
        dropped here: the poll never removes a job itself (see :func:`poll_export_jobs`).
        """
        job_id = f"job-{next(self._ids)}-{int(time.time() * 1000)}"
        now = time.time()
        with self._lock:
            stale = [k for k, j in self._jobs.items() if j.finished is not None and now - j.finished > JOB_TTL_S]
            for key in stale:
                del self._jobs[key]
            self._jobs[job_id] = ExportJob(job_id, label, now)
        if background:
            threading.Thread(
                target=self.run, args=(job_id, work, claimed), daemon=True, name=f"bfs-export-{job_id}"
            ).start()
        else:
            self.run(job_id, work, claimed)
        return job_id

    def run(self, job_id: str, work: Callable[[], tuple[Path, str]], claimed: Path | None = None) -> None:
        """Run ``work``, record its outcome on ``job_id`` and release its ``claimed`` path."""
        try:
            path, detail = work()
            update: dict[str, Any] = {
                "state": "done",
                "path": str(path),
                "detail": detail,
                "n_bytes": Path(path).stat().st_size,
            }
        except Exception as exc:  # noqa: BLE001 - the banner shows the real error
            log.warning("[DV export] %s failed: %s", job_id, exc, exc_info=True)
            update = {"state": "error", "error": f"{type(exc).__name__}: {exc}"}
        with self._lock:
            if claimed is not None:
                self._claimed.discard(claimed)
            job = self._jobs.get(job_id)
            if job is not None:
                self._jobs[job_id] = replace(job, finished=time.time(), **update)

    def get(self, job_id: str) -> ExportJob | None:
        with self._lock:
            return self._jobs.get(job_id)


EXPORT_JOBS = ExportJobs()


def banner_outputs(title: str, message: Any, color: str = "indigo") -> tuple[bool, str, Any, str]:
    """The banner's ``(hide, title, children, color)`` for one message (pure)."""
    return False, title, message, color


def _path_line(text: str, path: str):
    import dash_mantine_components as dmc

    return dmc.Stack([dmc.Text(text, size="sm"), dmc.Code(path, style={"wordBreak": "break-all"})], gap=4)


def poll_export_jobs(
    job_ids: Sequence[str] | None, jobs: ExportJobs, limit: int | None = None
) -> tuple[str | None, list[str], tuple[bool, str, Any, str] | None]:
    """One poll tick: ``(job to download or None, jobs still pending, banner or None)``.

    A finished job is reported once, by leaving the pending list the poll returns;
    its file is offered for download only when it is at most ``limit`` bytes
    (default :data:`DOWNLOAD_MAX_BYTES`), otherwise the banner says it stays in the
    exports folder. A failed job reports its error. While jobs run, the banner
    shows the oldest one's progress.

    The tick changes nothing in ``jobs``: Dash drops the response of a poll that a
    newer tick overtook, so a tick that removed the job itself would lose the
    report with that response; the next tick, holding the same pending list,
    reports the job again instead. For the same reason the file itself is sent by
    a separate callback (:func:`register`'s ``_deliver_export``): a tick carrying
    an 80 MB download outlasts the poll interval and would be overtaken every time.
    """
    limit = DOWNLOAD_MAX_BYTES if limit is None else limit
    pending = [j for j in (jobs.get(i) for i in job_ids or ()) if j is not None]
    remaining = [j.id for j in pending]
    for job in pending:
        if job.state == "running":
            continue
        remaining.remove(job.id)
        others = len([j for j in pending if j.state == "running"])
        more = f" ({others} more running)" if others else ""
        if job.state == "error":
            return None, remaining, banner_outputs(f"{job.label} failed{more}", job.error, "red")
        assert job.path is not None
        took = f" in {job.finished - job.started:.1f} s" if job.finished is not None else ""
        size = format_bytes(job.n_bytes)
        if download_allowed(job.n_bytes, limit):
            msg = f"{job.detail} · {size}, written{took}. Downloading; also saved to:"
            return job.id, remaining, banner_outputs(f"{job.label} exported{more}", _path_line(msg, job.path), "teal")
        msg = (
            f"{job.detail} · {size}, written{took}, is over the {format_bytes(limit)} browser-download "
            "limit, so it was only saved to the exports folder:"
        )
        return None, remaining, banner_outputs(f"{job.label} saved{more}", _path_line(msg, job.path), "yellow")
    if not pending:
        return None, [], None
    oldest = min(pending, key=lambda j: j.started)
    extra = f" (+{len(pending) - 1} more)" if len(pending) > 1 else ""
    elapsed = f"{time.time() - oldest.started:.0f} s"
    return None, remaining, banner_outputs(f"Exporting {oldest.label.lower()}…{extra}", f"Running for {elapsed}.")


def export_scope_spec(spec: Any, scope: str | None) -> Any:
    """``spec`` for the export scope: as filtered, or (``"all"``) the same filters over every scene."""
    if scope != "all":
        return spec
    return replace(spec, scene=None, **({"scenes": ()} if hasattr(spec, "scenes") else {}))


def _out_path(vctx: ViewerContext, kind: str, scene: str | None, suffix: str) -> Path:
    stem = export_basename(kind, project=vctx.cfg.project_root or None, scene=scene or "all-scenes")
    return default_export_dir(vctx.cfg.project_root or ".") / f"{stem}{suffix}"


def start_data_export(
    vctx: ViewerContext,
    kind: str,
    spec: Any,
    *,
    fmt: str = "csv",
    columns: Sequence[str] | None = None,
    jobs: ExportJobs = EXPORT_JOBS,
    background: bool = True,
) -> str:
    """Start the ``kind`` export (``rows``, ``summary``, ``classes`` or ``table``) of ``spec``; return the job id.

    ``rows`` and ``table`` write every row ``spec`` selects (``columns``: all, or the
    table's); ``summary`` and ``class fractions`` group over every scene with the
    other filters applied, by well when the project has well metadata, else by scene.
    """
    store = vctx.store
    suffix = _SUFFIX.get(fmt, ".csv")
    if kind in ("rows", "table"):
        path = jobs.claim(
            _out_path(vctx, "objects" if kind == "rows" else "table", getattr(spec, "scene", None), suffix)
        )

        def work() -> tuple[Path, str]:
            table = export_filtered(store, path, spec=spec, columns=columns, fmt=fmt)
            return table.path, f"{table.n_rows:,} rows × {table.n_cols:,} columns"

    elif kind in ("summary", "classes"):
        spec = export_scope_spec(spec, "all")
        traits = store.dataset_traits()
        keys = summary_group_columns(store.all_columns(), multi_dataset=traits.n_datasets > 1)
        noun = "well" if any(k.lower() == "metadata_well" for k in keys) else "scene"
        class_col = traits.class_cols[0] if traits.class_cols else None
        if kind == "classes" and class_col is None:
            raise ValueError("No classifier run is loaded, so there are no classes to count. Run or select one first.")
        path = jobs.claim(
            _out_path(vctx, f"{noun}-{'summary' if kind == 'summary' else 'class-fractions'}", None, suffix)
        )

        def work() -> tuple[Path, str]:
            rel = store.run_filtered(spec)
            if kind == "summary":
                frame = summarize_groups(rel, keys, store.numeric_feature_columns())
            else:
                assert class_col is not None
                frame = class_fractions_table(rel, keys, class_col)
            table = write_frame(frame, path, fmt)
            return table.path, f"{table.n_rows:,} {noun}s × {table.n_cols:,} columns"

    else:
        raise ValueError(f"Unknown export kind {kind!r}: use rows, summary, classes or table.")
    return jobs.start(_LABELS[kind], work, background=background, claimed=path)


def export_menu_section(vctx: ViewerContext):
    """The Views menu's Export section: format, scope and one button per export."""
    import dash_mantine_components as dmc
    from dash_iconify import DashIconify

    folder = str(default_export_dir(vctx.cfg.project_root or "."))

    def button(label: str, cid: str, icon: str, tip: str):
        return dmc.Tooltip(
            dmc.Button(
                label,
                id=cid,
                n_clicks=0,
                size="xs",
                variant="light",
                fullWidth=True,
                justify="flex-start",
                leftSection=DashIconify(icon=icon, width=14),
            ),
            label=tip,
            multiline=True,
            w=280,
            withArrow=True,
            position="left",
        )

    return dmc.Stack(
        [
            dmc.Text("Export data", size="xs", fw=600, c="dimmed", tt="uppercase"),
            dmc.Group(
                [
                    dmc.SegmentedControl(
                        id="dv-export-format",
                        data=[{"label": "CSV", "value": "csv"}, {"label": "Parquet", "value": "parquet"}],
                        value="csv",
                        size="xs",
                    ),
                    dmc.SegmentedControl(
                        id="dv-export-scope",
                        data=[{"label": "As filtered", "value": "view"}, {"label": "All scenes", "value": "all"}],
                        value="view",
                        size="xs",
                    ),
                ],
                gap="xs",
            ),
            button(
                "Filtered objects · all columns",
                "dv-export-rows",
                "tabler:table-export",
                "Every object the filters keep, with every column; no row cap. 'All scenes' keeps the other filters.",
            ),
            button(
                "Per-well / per-scene summary",
                "dv-export-summary",
                "tabler:table-options",
                "One row per well (per scene without well metadata), over every scene with the other filters: "
                "object count and each feature's median, mean, SD and quartiles.",
            ),
            button(
                "Class fractions per well / scene",
                "dv-export-classes",
                "tabler:chart-pie",
                "Each class's count and share of the classified objects, per well (per scene without wells).",
            ),
            dmc.Text("Export view", size="xs", fw=600, c="dimmed", tt="uppercase"),
            dmc.Group(
                [
                    dmc.Button(
                        "Snapshot (HTML)",
                        id="dv-export-snapshot-html",
                        n_clicks=0,
                        size="xs",
                        variant="light",
                        color="teal",
                        leftSection=DashIconify(icon="tabler:camera", width=14),
                    ),
                    dmc.Button(
                        "Snapshot (zip)",
                        id="dv-export-snapshot-zip",
                        n_clicks=0,
                        size="xs",
                        variant="light",
                        color="teal",
                        leftSection=DashIconify(icon="tabler:file-zip", width=14),
                    ),
                ],
                gap="xs",
                grow=True,
            ),
            dmc.Text(
                f"Data, figures and snapshots are written to {folder}; files over "
                f"{format_bytes(EXPORT_DOWNLOAD_MAX_BYTES)} stay there instead of downloading.",
                id="dv-export-folder",
                size="xs",
                c="dimmed",
                style={"wordBreak": "break-all"},
            ),
        ],
        gap=6,
    )


def components(vctx: ViewerContext) -> list:
    """The export banner (fixed, bottom right), the job poll, its pending-job store and the download."""
    import dash_mantine_components as dmc
    from dash import dcc, html

    return [
        html.Div(
            dmc.Alert(
                id=BANNER_ID,
                title="",
                children="",
                color="indigo",
                hide=True,
                withCloseButton=True,
                variant="filled",
                style={"overflowWrap": "anywhere"},
            ),
            style={"position": "fixed", "right": 16, "bottom": 16, "zIndex": 400, "maxWidth": 480},
        ),
        dcc.Interval(id=POLL_ID, interval=EXPORT_POLL_INTERVAL_MS, n_intervals=0, disabled=True),
        dcc.Store(id=JOBS_STORE_ID, data=[]),
        dcc.Store(id=READY_ID),
        dcc.Download(id=DOWNLOAD_ID),
    ]


def register(app, vctx: ViewerContext) -> None:
    """Register the data export buttons and the poll that delivers finished exports."""
    from dash import ALL, Input, Output, Patch, State, callback, ctx, dcc, no_update

    banner = [
        Output(BANNER_ID, "hide", allow_duplicate=True),
        Output(BANNER_ID, "title", allow_duplicate=True),
        Output(BANNER_ID, "children", allow_duplicate=True),
        Output(BANNER_ID, "color", allow_duplicate=True),
    ]

    # A table panel's "All rows" button is reset to 0 once handled: the grid re-mounts
    # panel bodies when another panel is added, and a re-mounted button still holding
    # its click would start the export again. The start and the poll both change the
    # pending-job list, from a State each read when its request began: each writes only
    # its own change (a Patch), so a poll that overlaps a start never drops the new job
    # nor brings back a finished one.
    @callback(
        Output(JOBS_STORE_ID, "data", allow_duplicate=True),
        *banner,
        Output({"type": TABLE_EXPORT_ALL_TYPE, "panel": ALL}, "n_clicks"),
        Input("dv-export-rows", "n_clicks"),
        Input("dv-export-summary", "n_clicks"),
        Input("dv-export-classes", "n_clicks"),
        Input({"type": TABLE_EXPORT_ALL_TYPE, "panel": ALL}, "n_clicks"),
        State("dv-export-format", "value"),
        State("dv-export-scope", "value"),
        State("dv-filter-state", "data"),
        State("dv-y", "value"),
        prevent_initial_call=True,
    )
    def _start_data_export(_rows, _summary, _classes, tables, fmt, scope, filter_data, y):
        # A wildcard (ALL) output takes a list: one no_update per table button.
        skip = (*(no_update,) * 5, [no_update] * len(tables or []))
        # A table panel mounting adds a button with n_clicks 0: not a click.
        if not ctx.triggered or not ctx.triggered[0].get("value"):
            return skip
        trig = ctx.triggered_id
        kind = "table" if isinstance(trig, dict) else _KIND_BY_BUTTON.get(str(trig))
        state = vctx.filter_state(filter_data)
        if kind is None or state is None:
            return skip
        reset = [0 if kind == "table" else no_update for _ in tables or []]
        spec = vctx.filter_spec(state)
        columns = None
        if kind == "table":
            y_cols = y if isinstance(y, list) else ([y] if y else [])
            tracked = bool(vctx.store.track_ids(_normalize_dropdown(state.scene)))
            columns = table_columns_for(vctx.store, y_cols[0] if y_cols else None, tuple(y_cols[1:]), tracked)
        elif kind == "rows":
            spec = export_scope_spec(spec, scope)
        try:
            job = start_data_export(vctx, kind, spec, fmt=fmt or "csv", columns=columns)
        except ValueError as exc:
            return no_update, *banner_outputs(f"{_LABELS[kind]} not exported", str(exc), "red"), reset
        title = f"Exporting {_LABELS[kind].lower()}…"
        added = Patch()
        added.append(job)
        return added, *banner_outputs(title, "Writing on the server."), reset

    @callback(
        Output(READY_ID, "data"),
        Output(JOBS_STORE_ID, "data", allow_duplicate=True),
        *banner,
        Input(POLL_ID, "n_intervals"),
        State(JOBS_STORE_ID, "data"),
        prevent_initial_call=True,
    )
    def _poll_exports(_n, pending):
        ready, remaining, shown = poll_export_jobs(pending, EXPORT_JOBS)
        banner_out = shown if shown is not None else (no_update,) * 4
        done = [job for job in pending or [] if job not in remaining]
        removed: Any = no_update
        if done:
            removed = Patch()
            for job in done:
                removed.remove(job)
        return ready or no_update, removed, *banner_out

    # The poll runs while the pending list (as patched by both callbacks) holds a job.
    @callback(
        Output(POLL_ID, "disabled"),
        Input(JOBS_STORE_ID, "data"),
        prevent_initial_call=True,
    )
    def _poll_while_pending(pending):
        return not pending

    # The file goes to the browser from its own callback, fired once per finished job.
    @callback(
        Output(DOWNLOAD_ID, "data"),
        Input(READY_ID, "data"),
        prevent_initial_call=True,
    )
    def _deliver_export(job_id):
        job = EXPORT_JOBS.get(str(job_id)) if job_id else None
        if job is None or job.state != "done" or job.path is None:
            return no_update
        return dcc.send_file(job.path)
