"""
File-based IPC between the Data Viewer (Dash subprocess) and napari.

Both the Streamlit launcher, the Dash dashboard process, and the napari
subprocess live in separate processes, so they coordinate through small JSON
files under ``<project_root>/.napari_ipc/<session_id>/``:

- ``napari_command.json`` / ``napari_heartbeat.json`` — Dash/Streamlit tell
  napari which tracks to filter to; napari advertises that it is alive.
- ``dashboard_command.json`` / ``dashboard_heartbeat.json`` — Streamlit tells
  the Dash process to change sources/scene or reload; Dash advertises its
  ``{pid, port, last_seen}`` so Streamlit can reach the running window.
- ``selection.json`` — napari tells the Dash dashboard which tracks the user
  selected in the 3D viewer (the reverse of ``napari_command.json``), so a
  selection made in napari can cross-filter the dashboard plots.
- ``view_state.json`` / ``view_schema.json`` — the Data Viewer publishes what it
  shows (its whole view config) and what its controls offer (columns, scenes,
  classes), so the in-app assistant can read the user's view.
- ``view_command.json`` / ``view_ack.json`` — the assistant asks the Data Viewer
  to change its view (``VIEW_ACTIONS``); the viewer applies it and acknowledges
  the ``seq`` (see ``bfs2/ui/dashboard/assistant_bridge.py``).

Writes are atomic (``os.replace``) and carry a monotonically increasing ``seq``
so readers can ignore already-applied commands. Liveness is judged purely by
heartbeat freshness (Streamlit reruns lose ``Popen`` handles, so a stored PID
is not reliable on its own).
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, NamedTuple

# Serializes the read-compute-write of the per-file ``seq`` so concurrent
# writer threads (Dash callbacks run in a thread pool) can't publish the same
# sequence number. Cross-process safety is bounded by the fact that each command
# file has a single writer process (Dash writes napari commands; Streamlit writes
# dashboard commands), so an in-process lock is sufficient in practice.
_SEQ_LOCK = threading.Lock()

__all__ = [
    "VIEW_ACTIONS",
    "VIEW_COMMAND_TTL_S",
    "DashboardSession",
    "dashboard_port",
    "ipc_dir",
    "is_alive",
    "live_dashboards",
    "napari_poll_source",
    "read_command",
    "read_heartbeat",
    "read_selection",
    "read_view_ack",
    "read_view_command",
    "read_view_schema",
    "read_view_state",
    "should_apply",
    "wait_for_view_ack",
    "write_dashboard_command",
    "write_heartbeat",
    "write_napari_command",
    "write_selection",
    "write_view_ack",
    "write_view_command",
    "write_view_schema",
    "write_view_state",
]

_NAPARI_CMD = "napari_command.json"
_NAPARI_HB = "napari_heartbeat.json"
_DASH_CMD = "dashboard_command.json"
_DASH_HB = "dashboard_heartbeat.json"
_SELECTION = "selection.json"
_VIEW_STATE = "view_state.json"
_VIEW_SCHEMA = "view_schema.json"
_VIEW_CMD = "view_command.json"
_VIEW_ACK = "view_ack.json"

#: What the assistant may ask the Data Viewer to do: apply a whole or partial view config, set
#: filter/control values only, append panels, select tracks, or switch the header's view mode.
VIEW_ACTIONS = ("apply_view", "set_filters", "add_panel", "select_objects", "set_mode")
#: A view command the viewer has not applied within this many seconds is dropped, so a viewer opened
#: later never replays a change the assistant has already reported as not acknowledged.
VIEW_COMMAND_TTL_S = 30.0

_HEARTBEAT_FILES = {"napari": _NAPARI_HB, "dashboard": _DASH_HB}
_COMMAND_FILES = {"napari": _NAPARI_CMD, "dashboard": _DASH_CMD}


def ipc_dir(project_root: str | Path, session_id: str) -> Path:
    """Return (creating if needed) the IPC directory for a session."""
    d = Path(project_root) / ".napari_ipc" / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


# F77: os.replace can briefly fail with PermissionError [WinError 32] on Windows /
# mapped drives when another process (the napari poll, an AV scanner) momentarily
# holds the target heartbeat file open. Retry a few times with a tiny backoff
# before giving up so a transient lock doesn't surface as a write error.
_REPLACE_RETRIES = 5
_REPLACE_BACKOFF_S = 0.02


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    for attempt in range(_REPLACE_RETRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == _REPLACE_RETRIES - 1:
                # Give up: clean up the temp file so we don't leak .tmp<pid> files,
                # then re-raise so callers that must know (commands) still see it.
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(_REPLACE_BACKOFF_S)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _next_seq(path: Path) -> int:
    existing = _read_json(path)
    return int(existing.get("seq", 0)) + 1 if existing else 1


def read_command(project_root: str | Path, session_id: str, which: str) -> dict | None:
    """Read the latest command of a kind (``"napari"`` or ``"dashboard"``)."""
    return _read_json(ipc_dir(project_root, session_id) / _COMMAND_FILES[which])


def write_napari_command(
    project_root: str | Path,
    session_id: str,
    *,
    track_ids: list[int],
    position: str | None = None,
    mode: str = "overlay",
    action: str = "filter_tracks",
    timepoint: int | None = None,
    zoom: bool = False,
    object_id: int | None = None,
    select_cell: bool = False,
) -> int:
    """Tell napari to filter to ``track_ids``. Returns the command ``seq``.

    When ``timepoint`` is not None, napari also moves its time slider to that
    timepoint; when ``zoom`` is True it centers/zooms the camera on the focused
    track at that timepoint (see :func:`napari_poll_source`). When ``select_cell``
    is True (a single-track click), napari also highlights the clicked mask and
    drives the annotation widget to that cell so it can be re-labeled. With
    ``object_id`` and no ``track_ids`` (an untracked object) napari instead centres
    on that label at ``timepoint`` and selects it in the segmentation layer.
    """
    path = ipc_dir(project_root, session_id) / _NAPARI_CMD
    with _SEQ_LOCK:
        seq = _next_seq(path)
        _atomic_write_json(
            path,
            {
                "seq": seq,
                "action": action,
                "position": position,
                "track_ids": [int(t) for t in track_ids],
                "mode": mode,
                "timepoint": int(timepoint) if timepoint is not None else None,
                "zoom": bool(zoom),
                "object_id": int(object_id) if object_id is not None else None,
                "select_cell": bool(select_cell),
                "ts": time.time(),
            },
        )
    return seq


def write_dashboard_command(
    project_root: str | Path,
    session_id: str,
    *,
    action: str,
    image_dirs: list[str] | None = None,
    mask_dirs: list[str] | None = None,
    source_type: str = "tif",
    scene: str | None = None,
    annotation_mode: bool = False,
    annotation_classes: str = "",
    annotation_save_name: str = "annotations",
    annotation_add_timestamp: bool = True,
    annotation_file: str = "",
    project_roots: list[str] | None = None,
    workspace: str = "",
    chain: str = "",
) -> int:
    """Tell the Dash process to set sources/scene or reload. Returns ``seq``.

    The annotation_* fields ride along so the running Data Viewer picks up the
    Visualize-tab annotation settings on its NEXT napari launch (a live napari
    window can't grow widgets over IPC — see launch.py ``_command_loop``).

    ``project_roots`` (two or more) or a saved ``workspace`` name swaps the window
    to a comparison of those projects, read on ``chain`` ("" picks one every
    project has); ``project_root`` is then only where this command file lives.
    """
    path = ipc_dir(project_root, session_id) / _DASH_CMD
    with _SEQ_LOCK:
        seq = _next_seq(path)
        _atomic_write_json(
            path,
            {
                "seq": seq,
                "action": action,
                "project_root": str(project_root),
                "image_dirs": image_dirs or [],
                "mask_dirs": mask_dirs or [],
                "source_type": source_type,
                "scene": scene,
                "annotation_mode": bool(annotation_mode),
                "annotation_classes": str(annotation_classes),
                "annotation_save_name": str(annotation_save_name),
                "annotation_add_timestamp": bool(annotation_add_timestamp),
                "annotation_file": str(annotation_file),
                "project_roots": [str(r) for r in project_roots or []],
                "workspace": str(workspace),
                "chain": str(chain),
                "ts": time.time(),
            },
        )
    return seq


def write_selection(
    project_root: str | Path,
    session_id: str,
    track_ids: list[int],
) -> int:
    """Write the napari->dashboard selection of ``track_ids``. Returns ``seq``.

    napari writes this when the user selects tracks in the 3D viewer so the Dash
    dashboard can poll it and cross-filter its plots (the reverse of
    :func:`write_napari_command`). Atomic write, monotonically increasing ``seq``.
    """
    path = ipc_dir(project_root, session_id) / _SELECTION
    with _SEQ_LOCK:
        seq = _next_seq(path)
        _atomic_write_json(
            path,
            {
                "seq": seq,
                "action": "select_tracks",
                "track_ids": [int(t) for t in track_ids],
                "ts": time.time(),
            },
        )
    return seq


def read_selection(project_root: str | Path, session_id: str) -> dict | None:
    """Read the latest napari->dashboard selection command, or None."""
    return _read_json(ipc_dir(project_root, session_id) / _SELECTION)


def write_heartbeat(project_root: str | Path, session_id: str, which: str, **extra) -> bool:
    """Write a fresh heartbeat for ``which`` (``"napari"`` or ``"dashboard"``).

    A missed heartbeat is harmless (liveness is judged by freshness, so the next
    tick recovers), so a transient write failure — e.g. ``PermissionError``
    [WinError 32] when the file is briefly locked on Windows / a mapped drive — is
    swallowed rather than propagated (F77: the heartbeat callback must never 500).
    Returns ``True`` when the heartbeat was written, ``False`` when it was skipped.
    """
    path = ipc_dir(project_root, session_id) / _HEARTBEAT_FILES[which]
    payload = {"pid": os.getpid(), "last_seen": time.time(), **extra}
    try:
        _atomic_write_json(path, payload)
        return True
    except OSError:
        return False


def read_heartbeat(project_root: str | Path, session_id: str, which: str) -> dict | None:
    """Read the latest heartbeat for ``which``."""
    return _read_json(ipc_dir(project_root, session_id) / _HEARTBEAT_FILES[which])


def is_alive(project_root: str | Path, session_id: str, which: str, stale_secs: float = 6.0) -> bool:
    """True if ``which`` posted a heartbeat within ``stale_secs`` seconds."""
    hb = read_heartbeat(project_root, session_id, which)
    if not hb:
        return False
    return (time.time() - float(hb.get("last_seen", 0))) <= stale_secs


def dashboard_port(project_root: str | Path, session_id: str) -> int | None:
    """Return the live dashboard's HTTP port, or None if not alive/advertised."""
    if not is_alive(project_root, session_id, "dashboard"):
        return None
    hb = read_heartbeat(project_root, session_id, "dashboard")
    port = hb.get("port") if hb else None
    return int(port) if port else None


def should_apply(command: dict | None, last_seq: int) -> bool:
    """True if ``command`` is newer than ``last_seq`` (i.e. not yet applied)."""
    if not command:
        return False
    return int(command.get("seq", 0)) > last_seq


# --------------------------------------------------------------------------- the assistant's view bridge


class DashboardSession(NamedTuple):
    """A Data Viewer whose heartbeat is fresh: its session folder, HTTP port (when advertised) and last beat."""

    session_id: str
    port: int | None
    last_seen: float


def _session_path(project_root: str | Path, session_id: str) -> Path:
    """The session's IPC folder, NOT created: a reader must not leave empty session folders behind."""
    return Path(project_root) / ".napari_ipc" / session_id


def live_dashboards(project_root: str | Path, stale_secs: float = 6.0) -> list[DashboardSession]:
    """Every Data Viewer of ``project_root`` with a heartbeat younger than ``stale_secs``, newest beat first.

    The assistant cannot know the per-browser session id the Streamlit page made up, so it scans every
    session folder under ``<project_root>/.napari_ipc``. Creates nothing.
    """
    try:
        folders = [p for p in (Path(project_root) / ".napari_ipc").iterdir() if p.is_dir()]
    except OSError:
        return []
    now = time.time()
    live: list[DashboardSession] = []
    for folder in folders:
        beat = _read_json(folder / _DASH_HB)
        if not isinstance(beat, dict):
            continue
        try:
            last_seen = float(beat.get("last_seen", 0))
        except (TypeError, ValueError):
            continue
        if now - last_seen > stale_secs:
            continue
        port = beat.get("port")
        live.append(DashboardSession(folder.name, int(port) if isinstance(port, int) and port else None, last_seen))
    return sorted(live, key=lambda s: s.last_seen, reverse=True)


def _write_best_effort(path: Path, payload: dict) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(path, payload)
        return True
    except OSError:
        return False


def write_view_state(project_root: str | Path, session_id: str, state: dict[str, Any]) -> bool:
    """Publish the Data Viewer's current view (``state`` plus a ``ts``); False when the write failed.

    Best effort like the heartbeat: the viewer publishes again on its next tick, and the callback that
    calls this must never answer HTTP 500 for a briefly locked file.
    """
    return _write_best_effort(_session_path(project_root, session_id) / _VIEW_STATE, {**state, "ts": time.time()})


def read_view_state(project_root: str | Path, session_id: str) -> dict | None:
    """The view the Data Viewer of ``session_id`` last published, or None."""
    return _read_json(_session_path(project_root, session_id) / _VIEW_STATE)


def write_view_schema(project_root: str | Path, session_id: str, schema: dict[str, Any]) -> bool:
    """Publish what the Data Viewer's controls offer (columns, scenes, classes...); False when it failed."""
    return _write_best_effort(_session_path(project_root, session_id) / _VIEW_SCHEMA, {**schema, "ts": time.time()})


def read_view_schema(project_root: str | Path, session_id: str) -> dict | None:
    """What the Data Viewer of ``session_id`` offers, or None."""
    return _read_json(_session_path(project_root, session_id) / _VIEW_SCHEMA)


def write_view_command(
    project_root: str | Path,
    session_id: str,
    *,
    action: str,
    config: dict[str, Any] | None = None,
    panels: list[dict[str, Any]] | None = None,
    tracks: list[int] | None = None,
    preset: str | None = None,
    mode: str | None = None,
) -> int:
    """Ask the Data Viewer of ``session_id`` to change its view. Returns the command ``seq``.

    ``action`` is one of :data:`VIEW_ACTIONS`: ``apply_view`` / ``set_filters`` carry a view
    ``config`` (``set_filters`` leaves controls the config does not name as they are),
    ``add_panel`` the ``panels`` to append, ``select_objects`` the ``tracks`` to select and
    ``set_mode`` the view ``mode`` to switch the header to. ``preset`` names the saved preset the
    change corresponds to, so the viewer can select it.
    """
    if action not in VIEW_ACTIONS:
        raise ValueError(f"Unknown view action {action!r}; use one of {', '.join(VIEW_ACTIONS)}.")
    path = ipc_dir(project_root, session_id) / _VIEW_CMD
    with _SEQ_LOCK:
        seq = _next_seq(path)
        _atomic_write_json(
            path,
            {
                "seq": seq,
                "action": action,
                "config": config,
                "panels": list(panels or []),
                "tracks": [int(t) for t in tracks or []],
                "preset": preset,
                "mode": mode,
                "ts": time.time(),
            },
        )
    return seq


def read_view_command(project_root: str | Path, session_id: str) -> dict | None:
    """The assistant's latest view command for ``session_id``, or None."""
    return _read_json(_session_path(project_root, session_id) / _VIEW_CMD)


def write_view_ack(project_root: str | Path, session_id: str, seq: int, *, status: str, detail: str = "") -> bool:
    """Acknowledge view command ``seq`` (``status`` "applied" or "failed"); False when the write failed."""
    payload = {"seq": int(seq), "status": status, "detail": detail}
    return _write_best_effort(_session_path(project_root, session_id) / _VIEW_ACK, {**payload, "ts": time.time()})


def read_view_ack(project_root: str | Path, session_id: str) -> dict | None:
    """The Data Viewer's latest acknowledgement, or None."""
    return _read_json(_session_path(project_root, session_id) / _VIEW_ACK)


def wait_for_view_ack(
    project_root: str | Path, session_id: str, seq: int, timeout: float, poll_secs: float = 0.1
) -> dict | None:
    """Wait up to ``timeout`` seconds for the viewer to acknowledge command ``seq`` (or a later one)."""
    deadline = time.monotonic() + timeout
    while True:
        ack = read_view_ack(project_root, session_id)
        if isinstance(ack, dict) and int(ack.get("seq", 0)) >= seq:
            return ack
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll_secs)


def napari_poll_source(ipc_dir_path: str, viewer_var: str = "viewer", state_var: str = "state") -> str:
    """Return Python source injecting a napari poll loop for filter commands.

    The returned block is spliced into the generated napari launch script just
    before ``napari.run()``. It starts a Qt timer that polls
    ``napari_command.json`` and applies new ``filter_tracks`` commands via
    ``apply_track_filter``. ``ipc_dir_path`` is the absolute session IPC dir.
    """
    safe = ipc_dir_path.replace("\\", "/")
    return f'''
# --- BFS Data Viewer IPC: poll for track-filter commands ------------------
import json as _bfs_json
import time as _bfs_time
from pathlib import Path as _BfsPath
from qtpy.QtCore import QTimer as _BfsQTimer
from bfs2.visualization.widgets import (
    apply_track_filter as _bfs_apply_filter,
    focus_object_label as _bfs_focus_object,
    select_track_at_timepoint as _bfs_select_track,
    track_focus_coord as _bfs_track_focus_coord,
)
from bfs2.visualization import ipc as _bfs_ipc
from bfs2.analytics.track_data import norm_scene_value as _bfs_norm_scene

_BFS_IPC_DIR = _BfsPath(r"{safe}")
_BFS_CMD = _BFS_IPC_DIR / "napari_command.json"
_BFS_LAST_SEQ = {{"v": 0}}
# Absolute zoom level applied when focusing a single track. Using a fixed
# target (rather than multiplying the live zoom) keeps repeated clicks at a
# consistent zoom the user can also zoom back out from.
_BFS_FOCUS_ZOOM = 8.0


def _bfs_switch_scene_if_needed(cmd):
    """Switch the napari scene to ``cmd["position"]`` when it differs.

    Returns True when the command's position matches (or was switched to) the
    loaded scene, so the caller may apply the filter/focus; returns False when
    the command targets a different scene that could not be loaded (the caller
    must then SKIP the filter so a wrong-scene track is never highlighted).
    """
    _state = {state_var}
    _pos = cmd.get("position")
    if not _pos:
        return True  # no position constraint -> apply to whatever is loaded
    try:
        _want = _bfs_norm_scene(_pos)
        _have = _bfs_norm_scene(getattr(_state, "current_scene_id", "") or "")
        if _want == _have:
            return True
        _selector = getattr(_state, "position_selector_widget", None)
        if _selector is None:
            print(f"[BFS IPC] no scene selector; skip wrong-scene cmd for {{_pos}}")
            return False
        # Resolve the requested (normalized) position against the selector's
        # discovered scene folders (long names), matching like script startup.
        _choices = list(getattr(_selector.scene_id, "choices", []) or [])
        _target = next((_sid for _sid in _choices if _bfs_norm_scene(_sid) == _want), None)
        if _target is None:
            print(f"[BFS IPC] no scene matching {{_pos}}; skip wrong-scene cmd")
            return False
        _selector.scene_id.value = _target
        _selector()  # reloads layers + tracks for the target scene
        return _bfs_norm_scene(getattr(_state, "current_scene_id", "") or "") == _want
    except Exception as _exc:
        print(f"[BFS IPC] could not switch scene to {{_pos}}: {{_exc}}")
        return False


def _bfs_focus_timepoint_and_zoom(cmd):
    """Move the time slider and (optionally) zoom the camera onto the focus track."""
    _state = {state_var}
    _viewer = {viewer_var}
    _tp = cmd.get("timepoint")
    if _tp is None:
        return
    # The dashboard sends the 1-based feature-table timepoint (filename T<NNNN>).
    # The Tracks-layer time column and viewer dims are 0-based (napari_viewer.py
    # builds them with timepoint-1), so convert ONCE here before matching/seeking.
    _tp0 = max(0, int(_tp) - 1)
    # Resolve the focus track's (z, y, x) DATA coordinate at this timepoint so we
    # can drive BOTH the Z slice and the camera.
    _coord = None
    try:
        _tids0 = cmd.get("track_ids") or []
        if _tids0:
            _td = getattr(_state, "current_tracks_layer", None)
            _td = _td.data if _td is not None else None
            _coord = _bfs_track_focus_coord(_td, int(_tids0[0]), _tp0)
    except Exception as _exc:
        print(f"[BFS IPC] could not resolve focus coord: {{_exc}}")
    # 1) Move the dims sliders: time (axis 0) and, when known, the Z plane (axis 1
    #    for 4D T,Z,Y,X data) to the track's centroid Z so the 2D slice shows the
    #    selected object's plane.
    try:
        _zc = int(round(float(_coord[0]))) if _coord is not None else None
        _step = list(_viewer.dims.current_step)
        for _ax in range(len(_step)):
            if _ax == 0:
                _step[_ax] = _tp0
            elif _ax == 1 and _zc is not None:
                _step[_ax] = _zc
        _viewer.dims.current_step = tuple(_step)
    except Exception as _exc:
        print(f"[BFS IPC] could not set timepoint/z {{_tp}}: {{_exc}}")
    # 2) Center/zoom the camera on the focused track at that timepoint.
    if not cmd.get("zoom") or _coord is None:
        return
    try:
        # track_focus_coord returns raw DATA (z, y, x); napari camera.center is
        # in WORLD coords and layers are added with scale=state.voxel_size, so
        # multiply by the per-axis voxel size (missing -> 1.0) before centering.
        _vox = tuple(getattr(_state, "voxel_size", (1.0, 1.0, 1.0)) or (1.0, 1.0, 1.0))
        _vox = (_vox + (1.0, 1.0, 1.0))[:3]
        _world = tuple(float(_c) * float(_s) for _c, _s in zip(_coord, _vox))
        # camera.center expects (z, y, x) in 3D, (y, x) in 2D.
        _ndisplay = int(getattr(_viewer.dims, "ndisplay", 2))
        _viewer.camera.center = tuple(_world) if _ndisplay == 3 else tuple(_world[-2:])
        # Absolute zoom target so repeated clicks don't compound (4x/8x/16x...).
        _viewer.camera.zoom = _BFS_FOCUS_ZOOM
    except Exception as _exc:
        print(f"[BFS IPC] could not zoom to track: {{_exc}}")


# Tracks the layer we've already wired so the click->dashboard selection hook is
# (re)attached exactly once per tracks layer (a new layer is built on every scene
# switch via selector()), avoiding duplicate writes from stacked callbacks.
_BFS_SEL_WIRED = {{"layer": None}}


def _bfs_write_selection(track_id):
    """Push a napari->dashboard selection (the reverse of filter_tracks)."""
    try:
        # ipc_dir is <project_root>/.napari_ipc/<session_id>
        _bfs_ipc.write_selection(_BFS_IPC_DIR.parent.parent, _BFS_IPC_DIR.name, [int(track_id)])
    except Exception as _exc:
        print(f"[BFS IPC] could not write selection: {{_exc}}")


def _bfs_ensure_selection_hook():
    """Attach a selection-writing double-click callback to the live tracks layer.

    Reuses the same click-to-select path as the viewer: clicking a track resolves
    its track id via ``layer.get_value`` and writes it to ``selection.json`` so the
    dashboard can cross-filter. Re-attaches after scene switches (new layer).
    """
    _state = {state_var}
    _layer = getattr(_state, "current_tracks_layer", None)
    if _layer is None or _BFS_SEL_WIRED["layer"] is _layer:
        return

    def _on_track_select(layer, event):
        try:
            _tid = layer.get_value(event.position, world=True)
        except Exception:
            _tid = None
        if _tid is None:
            return
        _tid = int(_tid)
        if _tid in getattr(_state, "available_track_ids", []):
            _bfs_write_selection(_tid)

    try:
        _layer.mouse_double_click_callbacks.append(_on_track_select)
        _BFS_SEL_WIRED["layer"] = _layer
    except Exception as _exc:
        print(f"[BFS IPC] could not wire selection hook: {{_exc}}")


def _bfs_poll_commands():
    try:
        _bfs_ensure_selection_hook()
        if _BFS_CMD.exists():
            cmd = _bfs_json.loads(_BFS_CMD.read_text(encoding="utf-8"))
            if _bfs_ipc.should_apply(cmd, _BFS_LAST_SEQ["v"]):
                _BFS_LAST_SEQ["v"] = int(cmd.get("seq", 0))
                _bfs_oid = cmd.get("object_id")
                if cmd.get("action") == "filter_tracks" and not cmd.get("track_ids") and _bfs_oid is not None:
                    # Object focus (untracked data): no track to filter, so centre on and
                    # select the object's label in the segmentation layer at its timepoint.
                    if _bfs_switch_scene_if_needed(cmd):
                        _bfs_focus_object(
                            {state_var},
                            int(_bfs_oid),
                            cmd.get("timepoint"),
                            zoom=bool(cmd.get("zoom")),
                            zoom_level=_BFS_FOCUS_ZOOM,
                        )
                elif cmd.get("action") == "filter_tracks":
                    # Switch scene first; skip the filter entirely if the command
                    # targets a scene we cannot load (avoids wrong-scene highlight).
                    if _bfs_switch_scene_if_needed(cmd):
                        _bfs_apply_filter({state_var}, cmd.get("track_ids", []), cmd.get("mode", "overlay"))
                        if cmd.get("timepoint") is not None:
                            _bfs_focus_timepoint_and_zoom(cmd)
                        # A single-track click (select_cell) highlights the mask AND
                        # drives the annotation widget via the shared routine — ONE
                        # selected_label assignment (no double-set no-op). Focus runs
                        # first so dims time == clicked frame for the LUT lookup.
                        _tids = cmd.get("track_ids") or []
                        if cmd.get("select_cell") and len(_tids) == 1:
                            _bfs_select_track({state_var}, int(_tids[0]))
    except Exception as _exc:  # pragma: no cover - defensive napari loop
        print(f"[BFS IPC] poll error: {{_exc}}")
    finally:
        try:
            # ipc_dir is <project_root>/.napari_ipc/<session_id>
            _bfs_ipc.write_heartbeat(_BFS_IPC_DIR.parent.parent, _BFS_IPC_DIR.name, "napari")
        except Exception:
            pass


_bfs_timer = _BfsQTimer()
_bfs_timer.timeout.connect(_bfs_poll_commands)
_bfs_timer.start(500)
# --- end BFS Data Viewer IPC ----------------------------------------------
'''
