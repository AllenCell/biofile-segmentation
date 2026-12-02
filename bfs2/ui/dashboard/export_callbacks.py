"""Exports: the chart (HTML/PNG/SVG), a track's MP4, the QC outlier CSVs and a preset file."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from bfs2.analytics.figure_export import (
    FigureExportUnavailable,
    default_export_dir,
    export_basename,
    export_figure_html,
    export_figure_image,
)
from bfs2.analytics.presets import export_preset
from bfs2.analytics.table_export import download_allowed
from bfs2.analytics.track_data import VOLUME_SENTINEL
from bfs2.analytics.workspace import SCENE_SEPARATOR
from bfs2.ui.dashboard.context import DashboardConfig, ViewerContext, _normalize_dropdown
from bfs2.ui.dashboard.export_data_callbacks import BANNER_ID, banner_outputs
from bfs2.ui.dashboard.projects_rail import is_multi_project, project_napari_config
from bfs2.ui.dashboard.selection import _resolve_scene_folder

__all__ = [
    "figure_export_name",
    "outlier_download_path",
    "outlier_export_filenames",
    "outlier_export_stamp",
    "parse_mp4_fps",
    "register",
    "track_movie_filename",
]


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
# The status files of the MP4 exports still running. One per session at a time: a
# second click (a double click) would share the status file and the movie's name.
_MP4_RUNNING: set[Path] = set()
_MP4_LOCK = threading.Lock()

# F72: the MP4 export playback rate (frames/second). The default is intentionally
# SLOW (was ~30) so per-track movies don't race past in presentations; the FPS
# NumberInput next to the Export-MP4 button lets the user pick any rate in
# [MP4_FPS_MIN, MP4_FPS_MAX].
MP4_FPS_DEFAULT = 7
MP4_FPS_MIN = 1
MP4_FPS_MAX = 60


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


# Held while an outlier export picks its stamp and writes and reads its files.
_OUTLIER_LOCK = threading.Lock()


def outlier_export_stamp(out_dir: Path, stamp: str) -> str:
    """``stamp``, else ``<stamp>-2``, ``-3``, ...: the first naming no CSV an earlier outlier export wrote.

    The names are by the second, so a double click wrote both exports' CSVs (and
    the zip, which is only written beside both) over each other and could send a
    half-written zip. The export picks the stamp and writes under ``_OUTLIER_LOCK``,
    so two exports never pick the same one.
    """
    out, n = stamp, 1
    while any((out_dir / name).exists() for name in outlier_export_filenames(out).values()):
        n += 1
        out = f"{stamp}-{n}"
    return out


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


def _single_track(tracks) -> int | None:
    """Return the single selected track id, or None if not exactly one."""
    ids = [int(t) for t in (tracks or [])]
    return ids[0] if len(ids) == 1 else None


class _SceneStore:
    """``store`` with its track query pinned to one composite scene (see :func:`_export_track_movie`)."""

    def __init__(self, store: Any, scene: str) -> None:
        self._store = store
        self._scene = scene

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    def get_track_timeseries(self, track_ids: list[int], columns: list[str], scene: Any = None, spec: Any = None):
        return self._store.get_track_timeseries(track_ids, columns, scene=self._scene, spec=spec)


def _movie_source(store: Any, cfg: DashboardConfig, scene: str) -> tuple[DashboardConfig, str]:
    """The config whose image/mask folders an MP4 of ``scene`` reads, and the scene's key in them.

    One project: ``cfg`` and ``scene``. A comparison's scenes are
    ``<dataset_id>::<scene>``: the movie reads THAT project's folders, routed as the
    napari push routes a click (:func:`~bfs2.ui.dashboard.projects_rail.project_napari_config`).
    A scene naming no project of the comparison is refused.
    """
    if not is_multi_project(store):
        return cfg, scene
    dataset, _, key = str(scene).partition(SCENE_SEPARATOR)
    entries = list(store.entries)
    ids = [e.dataset_id for e in entries]
    if not key or dataset not in ids:
        raise ValueError(
            f"Scene {scene!r} names no project of this comparison ({', '.join(ids)}). Pick one project's "
            "scene ('<project> :: <scene>') in the scene picker, then export the MP4 again."
        )
    index = ids.index(dataset)
    return project_napari_config(cfg, entries[index], index, [e.root for e in entries]), key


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
    from bfs2.visualization.track_movie import export_track_movie

    out_dir = Path(cfg.project_root or ".") / "visualizations"
    # In a comparison the images come from the scene's own project.
    pcfg, key = _movie_source(store, cfg, scene)
    # F71: embed the SCENE + a source/dataset token (the project folder name) in the
    # filename so per-scene exports of the same track/feature don't collide; the
    # helper sanitizes every token so path separators / traversal can't escape
    # visualizations/.
    source = Path(pcfg.project_root).name if pcfg.project_root else None
    output_path = out_dir / track_movie_filename(key, track_id, feature, source=source)
    raw_dir = pcfg.image_dirs[0] if pcfg.image_dirs else ""
    mask_dir = pcfg.mask_dirs[0] if pcfg.mask_dirs else ""
    # F8: the orthogonal image panel was black because the volume provider got a
    # scene token that didn't match the on-disk folder. Resolve the normalized
    # scene key (e.g. "S0") to the real position FOLDER the loader needs, against
    # whichever source dir is available (prefer the mask dir — positions are
    # discovered from mask folders — and fall back to the raw dir when only image
    # dirs were passed). The store query re-normalizes, so this is correct for
    # both the raw and mask sides (their per-scene folders mirror each other).
    scene_position = _resolve_scene_folder(mask_dir or raw_dir, key, pcfg.source_type)
    if pcfg is not cfg:
        # A comparison's store knows the scene only by its composite value.
        store = _SceneStore(store, scene)
    return export_track_movie(
        store,
        scene=scene_position,
        track_id=track_id,
        feature=feature,
        raw_dir=raw_dir,
        mask_dir=mask_dir,
        source_type=pcfg.source_type,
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
        final = {"state": "done", "path": str(path), "track_id": track_id}
    except Exception as exc:  # noqa: BLE001 - surface the real error to the UI
        final = {"state": "error", "error": str(exc), "track_id": track_id}
    write_mp4_status(status_path, final)
    with _MP4_LOCK:
        _MP4_RUNNING.discard(status_path)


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


def outlier_download_path(paths: list[Path], zip_name: str) -> Path:
    """The file an outlier export downloads: the one CSV, or a zip of both (``paths`` is not empty).

    The zip is written beside the CSVs, so the exports folder holds what was downloaded.
    """
    if len(paths) == 1:
        return paths[0]
    import zipfile

    zip_path = paths[0].parent / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in paths:
            zf.write(path, arcname=path.name)
    return zip_path


def figure_export_name(project_root: str | None, scene: str | None, chart_type: str | None, y: Any) -> str:
    """The chart export's file stem: ``bfs_chart_<project>_<scene>_<chart>_<feature>_<timestamp>``."""
    feature = (y or [None])[0] if isinstance(y, list) else y
    return export_basename(
        "chart",
        project=project_root or None,
        scene=scene or "all-scenes",
        chart_type=chart_type or None,
        feature=feature or None,
    )


def _scene_of(vctx: ViewerContext, filter_data: Any) -> str | None:
    """The resolved scene of the shared filter state (``None`` = All scenes, or no state yet)."""
    state = vctx.filter_state(filter_data)
    return _normalize_dropdown(state.scene) if state is not None else None


def register(app, vctx: ViewerContext) -> None:
    """Register the outlier, figure, MP4 and preset-file export callbacks."""
    from dash import Input, Output, State, callback, ctx, dcc, no_update

    store = vctx.store
    cfg = vctx.cfg
    size_col = vctx.size_col
    presets_root = vctx.presets_root
    banner = [
        Output(BANNER_ID, "hide", allow_duplicate=True),
        Output(BANNER_ID, "title", allow_duplicate=True),
        Output(BANNER_ID, "children", allow_duplicate=True),
        Output(BANNER_ID, "color", allow_duplicate=True),
    ]

    # F16: "Export outliers (CSV)" writes two timestamped CSVs under
    # <project_root>/visualizations/exports/: the SHORT-TRACK list (store.short_tracks)
    # and the OUTLIER-RULE track/timepoint rows (store.export_outlier_rows: always
    # the flagged rows, whatever the QC hide/show-only mode), and downloads them (one
    # CSV, or a zip of both). Nothing is written when the rule is off. The scene is
    # the filter state's (None = All scenes).
    @callback(
        Output("dv-export-outliers-status", "children"),
        Output("dv-download-outliers", "data"),
        *banner,
        Input("dv-export-outliers-btn", "n_clicks"),
        State("dv-filter-state", "data"),
        State("dv-outlier-factor", "value"),
        State("dv-outlier-direction", "value"),
        State("dv-min-track-length", "value"),
        prevent_initial_call=True,
    )
    def _export_outliers(_n, filter_data, outlier_factor, outlier_direction, min_track_length):
        import time

        out_dir = default_export_dir(cfg.project_root or ".")
        out_dir.mkdir(parents=True, exist_ok=True)
        scene_norm = _scene_of(vctx, filter_data)
        written: list[Path] = []
        with _OUTLIER_LOCK:
            stamp = outlier_export_stamp(out_dir, time.strftime("%Y%m%d_%H%M%S"))
            names = outlier_export_filenames(stamp)
            # Short-track list: tracks shorter than the min-track-length slider.
            min_len = int(min_track_length) if min_track_length else 1
            if min_len > 1:
                short_df = store.short_tracks(min_len, scene=scene_norm)
                short_path = out_dir / names["short_tracks"]
                short_df.to_csv(short_path, index=False, lineterminator="\n")
                written.append(short_path)
            # Outlier-rule rows: only when the rule is on AND a size column exists.
            if size_col and outlier_direction not in (None, "off") and outlier_factor and float(outlier_factor) > 0.0:
                rows_df = store.export_outlier_rows(
                    VOLUME_SENTINEL,
                    float(outlier_factor),
                    direction=outlier_direction,
                    scene=scene_norm,
                )
                rows_path = out_dir / names["outlier_rows"]
                rows_df.to_csv(rows_path, index=False, lineterminator="\n")
                written.append(rows_path)
            if not written:
                msg = "Nothing to export — turn the size outlier rule on and/or set a min track length first."
                return msg, no_update, *banner_outputs("No outliers exported", msg, "yellow")
            msg = "Wrote " + "; ".join(str(p) for p in written)
            sent = outlier_download_path(written, f"qc_outliers_{stamp}.zip")
            # dcc.send_file holds the whole file base64-encoded in memory: a large one stays put.
            if not download_allowed(sent.stat().st_size):
                msg += " (too large to download; open it from that folder)"
                return msg, no_update, *banner_outputs("QC outliers saved", msg, "yellow")
            download = dcc.send_file(str(sent))
        return msg, download, *banner_outputs("QC outliers exported", msg, "teal")

    # F11: export the current chart as HTML / PNG / SVG. Each export BOTH writes
    # into <project_root>/visualizations/exports/ AND triggers a browser download
    # (up to the download size guard); the status line and the banner report the
    # written path. The name carries the project, scene, chart type and feature.
    # PNG/SVG need kaleido (and, for kaleido 1.x, Chrome); without them the export
    # reports the fix and HTML still works.
    @callback(
        Output("dv-download", "data"),
        Output("dv-export-status", "children"),
        *banner,
        Input("dv-export-btn", "n_clicks"),
        Input("dv-export-png-btn", "n_clicks"),
        Input("dv-export-svg-btn", "n_clicks"),
        State("dv-chart", "figure"),
        State("dv-filter-state", "data"),
        State("dv-chart-type", "value"),
        State("dv-y", "value"),
        prevent_initial_call=True,
    )
    def _export_figure(_h, _p, _s, figure, filter_data, chart_type, y):
        fmt = {
            "dv-export-btn": "html",
            "dv-export-png-btn": "png",
            "dv-export-svg-btn": "svg",
        }.get(ctx.triggered_id, "html")
        out_dir = default_export_dir(cfg.project_root or ".")
        basename = figure_export_name(cfg.project_root, _scene_of(vctx, filter_data), chart_type, y)
        figure = figure or {}
        try:
            if fmt == "html":
                path = export_figure_html(figure, out_dir, basename)
            else:
                path = export_figure_image(figure, out_dir, basename, fmt=fmt)
        except FigureExportUnavailable as exc:
            return no_update, str(exc), *banner_outputs(f"{fmt.upper()} export unavailable", str(exc), "yellow")
        msg = f"Wrote {path}"
        if not download_allowed(path.stat().st_size):
            msg += " (too large to download; open it from that folder)"
            return no_update, msg, *banner_outputs("Chart saved", msg, "yellow")
        return dcc.send_file(str(path)), msg, *banner_outputs("Chart exported", msg, "teal")

    # F62: launch the MP4 export in a BACKGROUND daemon thread so the Dash worker
    # (and the pywebview window) stays responsive while the full-volume lattice
    # reads churn. The job streams progress to a per-session status file; enabling
    # the poll Interval below drives the progress/completion UI. The scene is the
    # filter state's: a track movie needs one scene.
    @callback(
        Output("dv-mp4-status", "children"),
        Output("dv-mp4-poll", "disabled"),
        Input("dv-mp4-btn", "n_clicks"),
        State("dv-filter-state", "data"),
        State("dv-y", "value"),
        State("dv-color", "value"),
        State("dv-tracks", "value"),
        State("dv-mp4-fps", "value"),
        prevent_initial_call=True,
    )
    def _export_mp4(_n, filter_data, feature, color_by, tracks, fps):
        track_id = _single_track(tracks)
        if track_id is None:
            return "Select exactly one track to export an MP4.", True
        scene = _scene_of(vctx, filter_data)
        if scene is None:
            return "Pick one scene (not All scenes) to export a track MP4.", True
        primary = (feature or [None])[0] if isinstance(feature, list) else feature
        status_path = mp4_status_path(cfg.project_root, cfg.session_id)
        with _MP4_LOCK:
            if status_path in _MP4_RUNNING:
                return "An MP4 export is already running; export again once it has finished.", False
            _MP4_RUNNING.add(status_path)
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
    # file to the browser (up to the download size guard) and stop polling; on error
    # surface the real message and stop. While running, refresh the "frame N/M" text.
    @callback(
        Output("dv-download-mp4", "data"),
        Output("dv-mp4-status", "children", allow_duplicate=True),
        Output("dv-mp4-poll", "disabled", allow_duplicate=True),
        Input("dv-mp4-poll", "n_intervals"),
        prevent_initial_call=True,
    )
    def _poll_mp4(_n):
        status = read_mp4_status(mp4_status_path(cfg.project_root, cfg.session_id))
        state = status.get("state")
        if state == "done":
            path = Path(status["path"])
            try:
                n_bytes = path.stat().st_size
            except OSError:
                gone = (
                    f"{path.name} is no longer in {path.parent} (moved or deleted before the download); export it again"
                )
                return no_update, format_mp4_status({"state": "error", "error": gone}), True
            if not download_allowed(n_bytes):
                return no_update, f"{format_mp4_status(status)} (too large to download; saved to {path})", True
            return dcc.send_file(str(path)), format_mp4_status(status), True
        if state == "error":
            return no_update, format_mp4_status(status), True
        return no_update, format_mp4_status(status), no_update

    # F24: "Export" downloads the selected preset's full config as a shareable JSON
    # file (panels + filters); the file lands under .data_viewer/exports/ too. With no
    # preset picked, the banner says what to do instead of nothing happening.
    @callback(
        Output("dv-config-download", "data"),
        *banner,
        Input("dv-preset-export", "n_clicks"),
        State("dv-preset-select", "value"),
        prevent_initial_call=True,
    )
    def _export_config(_n, selected):
        if not selected:
            msg = "Select a saved view in the Views menu (or Save preset first), then Export to file."
            return no_update, *banner_outputs("No view to export", msg, "yellow")
        try:
            path = export_preset(presets_root, selected)
        except (KeyError, ValueError) as exc:
            return no_update, *banner_outputs("View not exported", str(exc), "red")
        content = {"content": path.read_text(encoding="utf-8"), "filename": path.name}
        return content, *banner_outputs("View exported", f"Wrote {path}", "teal")
