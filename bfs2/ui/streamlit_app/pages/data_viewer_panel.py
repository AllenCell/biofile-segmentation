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
    *,
    annotation_mode: bool = False,
    annotation_classes: str = "",
    annotation_save_name: str = "annotations",
    annotation_add_timestamp: bool = True,
    annotation_file: str = "",
    debug: bool = False,
) -> list[str]:
    """Build the ``-m bfs2.ui.dashboard.launch`` argument list (pure).

    Returns the args *after* the Python executable so it is deterministic to
    unit-test; the caller prepends ``sys.executable``.

    When ``annotation_mode`` is on, annotation flags are emitted so the spawned
    Data Viewer's napari opens with the cell-annotation interface + training set.
    They are placed BEFORE the ``--image-dirs``/``--mask-dirs`` lists (which use
    ``nargs="*"``) so argparse can't swallow a scalar flag value into a dir list.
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
    if annotation_mode:
        args.append("--annotation-mode")
        if annotation_classes:
            args.extend(["--annotation-classes", annotation_classes])
        args.extend(["--annotation-save-name", annotation_save_name])
        args.extend(["--annotation-add-timestamp", "1" if annotation_add_timestamp else "0"])
        if annotation_file:
            args.extend(["--annotation-file", str(annotation_file).replace("\\", "/")])
    if debug:
        args.append("--debug")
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
    from ..state_manager import sm

    # Annotation mode mirrors the Visualize page's "Enable Annotation Mode" +
    # custom classes so the Data Viewer's napari opens with the annotation
    # interface + training set (the primary mis-classification-fixing workflow).
    # viz_custom_classes is persisted via set_param into the params dict (it is
    # NOT a widget key, so it never lands in st.session_state) — read it from
    # params, not session_state.
    annotation_mode = bool(sm.get("viz_enable_annotations"))
    annotation_classes = str(params.get("viz_custom_classes", "") or "")
    annotation_save_name = sm.get("viz_annotation_save_name") or "annotations"
    annotation_add_timestamp = bool(sm.get("viz_ann_add_timestamp", True))
    # The specific annotation file picked in the Visualize tab ("Load from
    # Annotation File"), persisted to params; loaded verbatim when set.
    annotation_file = str(params.get("viz_selected_annotation_file", "") or "")
    # Surface which training set the launched napari will load/save (the file
    # picked in Visualize → "Load from Annotation File"); empty = napari starts a
    # fresh annotations file. Helps confirm the selection is plumbed through.
    print(
        f"[BFS Data Viewer] annotation training set -> {annotation_file or '(none; napari will create a new file)'}",
        flush=True,
    )

    sources = discover_sources(project_root)
    if not sources.has_features:
        st.info(
            "No features table found. Run **Feature Extraction** (and ideally "
            "**Tracking** + **Classification**) first — the Data Viewer needs a "
            "features table under `features/` (`features.parquet`, `features.csv`, "
            "or a `<source>_features[_<timestamp>].csv` output)."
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
                    annotation_mode=annotation_mode,
                    annotation_classes=annotation_classes,
                    annotation_save_name=annotation_save_name,
                    annotation_add_timestamp=annotation_add_timestamp,
                    annotation_file=annotation_file,
                )
                st.toast("Sent update to the running Data Viewer.")
            else:
                args = build_dashboard_launch_args(
                    project_root,
                    image_dirs,
                    mask_dirs,
                    source_type,
                    session_id,
                    annotation_mode=annotation_mode,
                    annotation_classes=annotation_classes,
                    annotation_save_name=annotation_save_name,
                    annotation_add_timestamp=annotation_add_timestamp,
                    annotation_file=annotation_file,
                )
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
