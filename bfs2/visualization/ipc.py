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

# Serializes the read-compute-write of the per-file ``seq`` so concurrent
# writer threads (Dash callbacks run in a thread pool) can't publish the same
# sequence number. Cross-process safety is bounded by the fact that each command
# file has a single writer process (Dash writes napari commands; Streamlit writes
# dashboard commands), so an in-process lock is sufficient in practice.
_SEQ_LOCK = threading.Lock()

__all__ = [
    "dashboard_port",
    "ipc_dir",
    "is_alive",
    "napari_poll_source",
    "read_command",
    "read_heartbeat",
    "should_apply",
    "write_dashboard_command",
    "write_heartbeat",
    "write_napari_command",
]

_NAPARI_CMD = "napari_command.json"
_NAPARI_HB = "napari_heartbeat.json"
_DASH_CMD = "dashboard_command.json"
_DASH_HB = "dashboard_heartbeat.json"

_HEARTBEAT_FILES = {"napari": _NAPARI_HB, "dashboard": _DASH_HB}
_COMMAND_FILES = {"napari": _NAPARI_CMD, "dashboard": _DASH_CMD}


def ipc_dir(project_root: str | Path, session_id: str) -> Path:
    """Return (creating if needed) the IPC directory for a session."""
    d = Path(project_root) / ".napari_ipc" / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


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
) -> int:
    """Tell napari to filter to ``track_ids``. Returns the command ``seq``."""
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
) -> int:
    """Tell the Dash process to set sources/scene or reload. Returns ``seq``."""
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
                "ts": time.time(),
            },
        )
    return seq


def write_heartbeat(project_root: str | Path, session_id: str, which: str, **extra) -> None:
    """Write a fresh heartbeat for ``which`` (``"napari"`` or ``"dashboard"``)."""
    path = ipc_dir(project_root, session_id) / _HEARTBEAT_FILES[which]
    payload = {"pid": os.getpid(), "last_seen": time.time(), **extra}
    _atomic_write_json(path, payload)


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
from bfs2.visualization.widgets import apply_track_filter as _bfs_apply_filter
from bfs2.visualization import ipc as _bfs_ipc

_BFS_IPC_DIR = _BfsPath(r"{safe}")
_BFS_CMD = _BFS_IPC_DIR / "napari_command.json"
_BFS_LAST_SEQ = {{"v": 0}}


def _bfs_poll_commands():
    try:
        if _BFS_CMD.exists():
            cmd = _bfs_json.loads(_BFS_CMD.read_text(encoding="utf-8"))
            if _bfs_ipc.should_apply(cmd, _BFS_LAST_SEQ["v"]):
                _BFS_LAST_SEQ["v"] = int(cmd.get("seq", 0))
                if cmd.get("action") == "filter_tracks":
                    _bfs_apply_filter({state_var}, cmd.get("track_ids", []), cmd.get("mode", "overlay"))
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
