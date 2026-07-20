"""
Streamlit launcher/status panel for the interactive Data Viewer.

This is a thin control surface: the actual dashboard runs as a separate process
in its own native window (see ``bfs2/ui/dashboard/launch.py``). The panel
discovers the result artifacts, shows whether the dashboard window is alive, and
offers Open/Update/Stop controls. A single window is reused per session — if one
is already alive, "Update" pushes a ``set_sources`` IPC command instead of
spawning a second process.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import streamlit as st

from bfs2.analytics.track_data import discover_sources
from bfs2.visualization import ipc

__all__ = ["build_dashboard_launch_args", "render_data_viewer_launcher"]


def build_dashboard_launch_args(
    project_root: str | Path,
    image_dirs: list[Path] | list[str],
    mask_dirs: list[Path] | list[str],
    source_type: str,
    session_id: str,
    host: str = "127.0.0.1",
) -> list[str]:
    """Build the ``-m bfs2.ui.dashboard.launch`` argument list (pure).

    Returns the args *after* the Python executable so it is deterministic to
    unit-test; the caller prepends ``sys.executable``.
    """
    args = [
        "-m",
        "bfs2.ui.dashboard.launch",
        "--project-root",
        str(project_root).replace("\\", "/"),
        "--source-type",
        source_type if source_type in {"tif", "zarr"} else "tif",
        "--session-id",
        session_id,
        "--host",
        host,
    ]
    if image_dirs:
        args.append("--image-dirs")
        args.extend(str(d).replace("\\", "/") for d in image_dirs)
    if mask_dirs:
        args.append("--mask-dirs")
        args.extend(str(d).replace("\\", "/") for d in mask_dirs)
    return args


def render_data_viewer_launcher(
    image_dirs: list[Path],
    mask_dirs: list[Path],
    source_type: str,
    project_root: Path,
    params: dict,
    session_id: str,
) -> None:
    """Render the Data Viewer launcher/status controls."""
    del params  # reserved for future use (kept for a stable call signature)

    sources = discover_sources(project_root)
    if not sources.has_features:
        st.info(
            "No features table found. Run **Feature Extraction** (and ideally "
            "**Tracking** + **Classification**) first — the Data Viewer needs "
            "`features/features.parquet` or `features.csv`."
        )
        return

    alive = ipc.is_alive(project_root, session_id, "dashboard")
    port = ipc.dashboard_port(project_root, session_id)
    if alive and port:
        st.success(f"Data Viewer window is running (port {port}).")
    else:
        st.caption("Data Viewer window is not running.")

    proc_key = f"dv_proc_{session_id}"
    col1, col2 = st.columns(2)

    with col1:
        label = "Update Data Viewer" if alive else "Open Data Viewer"
        if st.button(label, key=f"dv_open_{session_id}", width="stretch"):
            if alive:
                ipc.write_dashboard_command(
                    project_root,
                    session_id,
                    action="set_sources",
                    image_dirs=[str(d) for d in image_dirs],
                    mask_dirs=[str(d) for d in mask_dirs],
                    source_type=source_type,
                )
                st.toast("Sent update to the running Data Viewer.")
            else:
                args = build_dashboard_launch_args(project_root, image_dirs, mask_dirs, source_type, session_id)
                creationflags = subprocess.CREATE_NEW_CONSOLE if hasattr(subprocess, "CREATE_NEW_CONSOLE") else 0
                proc = subprocess.Popen([sys.executable, *args], creationflags=creationflags)  # noqa: S603
                st.session_state[proc_key] = proc
                st.toast("Launching Data Viewer window…")

    with col2:
        if st.button("Stop", key=f"dv_stop_{session_id}", width="stretch"):
            proc = st.session_state.get(proc_key)
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:
                    pass
                st.session_state.pop(proc_key, None)
            st.toast("Stopped Data Viewer.")
