"""
Reusable napari subprocess launcher for the interactive Data Viewer.

The Data Viewer (a Dash app running in its own process) owns a napari window so
that selecting tracks in the dashboard filters the same persistent viewer. This
module builds and spawns that napari subprocess.

Rather than re-implement image/mask/track loading, the generated script drives
the existing :func:`bfs2.visualization.widgets.create_position_selector_widget`
(which loads a scene source-agnostically — TIF or OME-Zarr — and stores the
track data on a ``VisualizationState``). The IPC poll loop from
:func:`bfs2.visualization.ipc.napari_poll_source` is spliced in before
``napari.run()`` so the dashboard can push ``filter_tracks`` commands.

``build_napari_script`` is pure (returns the script string) and unit-tested;
``launch_napari`` spawns it. The existing Streamlit "Launch Napari" button is
intentionally left untouched (it uses its own annotation-aware launcher).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from . import ipc

__all__ = ["build_napari_script", "launch_napari"]


def build_napari_script(
    project_root: str,
    raw_dir: str,
    mask_dir: str,
    source_type: str,
    *,
    session_id: str | None = None,
    ipc_dir_path: str | None = None,
    scene: str | None = None,
    initial_track_filter: list[int] | None = None,
    voxel_z: float = 1.0,
    voxel_xy: float = 1.0,
    viz_3d: bool = False,
) -> str:
    """Return the Python source for the Data Viewer's napari subprocess.

    When ``session_id`` and ``ipc_dir_path`` are provided, the IPC poll block is
    injected so the dashboard can drive track filtering; otherwise the script is
    a plain viewer (no IPC).
    """
    safe_root = str(project_root).replace("\\", "/")
    safe_raw = str(raw_dir).replace("\\", "/")
    safe_mask = str(mask_dir).replace("\\", "/")
    source_type = source_type if source_type in {"tif", "zarr"} else "tif"
    scene_literal = repr(scene)
    initial_filter = list(initial_track_filter or [])

    poll_block = ""
    if session_id and ipc_dir_path:
        poll_block = ipc.napari_poll_source(ipc_dir_path, viewer_var="viewer", state_var="state")

    return rf'''#!/usr/bin/env python
"""Napari window for the BFS Data Viewer (IPC-driven track filtering)."""
import os
import sys

os.environ["NAPARI_ASYNC"] = "1"
sys.path.insert(0, r"{safe_root}")

import napari
from bfs2.visualization.widgets import (
    VisualizationState,
    create_position_selector_widget,
    create_track_filter_widget,
    apply_track_filter,
)
from bfs2.visualization.napari_viewer import discover_positions

viewer = napari.Viewer(title="BFS Data Viewer")

state = VisualizationState()
state.viewer = viewer
state.source_type = "{source_type}"
state.voxel_size = ({voxel_z}, {voxel_xy}, {voxel_xy})

if state.source_type == "zarr":
    state.zarr_raw_dir = r"{safe_raw}"
    state.zarr_mask_dir = r"{safe_mask}"
    from bfs2.visualization.zarr_loaders import discover_positions_zarr
    scene_ids = discover_positions_zarr(r"{safe_mask}")
else:
    state.raw_dir = r"{safe_raw}"
    state.mask_dir = r"{safe_mask}"
    scene_ids = discover_positions(r"{safe_mask}")

print(f"[BFS Data Viewer] discovered {{len(scene_ids)}} scenes: {{scene_ids[:5]}}")

selector = create_position_selector_widget(state, scene_ids)
filter_widget = create_track_filter_widget(state)
state.track_filter_widget = filter_widget
viewer.window.add_dock_widget(selector, name="Scene", area="left")
viewer.window.add_dock_widget(filter_widget, name="Track Filter", area="left")

# Load the requested (or first) scene.
_scene = {scene_literal}
if _scene is None and scene_ids:
    _scene = scene_ids[0]
if _scene in scene_ids:
    try:
        selector.scene_id.value = _scene
        selector()
    except Exception as exc:
        print(f"[BFS Data Viewer] initial scene load failed: {{exc}}")

# Apply an initial track selection if one was provided.
_initial = {initial_filter!r}
if _initial:
    try:
        apply_track_filter(state, _initial, "overlay")
    except Exception as exc:
        print(f"[BFS Data Viewer] initial filter failed: {{exc}}")

if {viz_3d!r}:
    try:
        viewer.dims.ndisplay = 3
    except Exception:
        pass
{poll_block}
napari.run()
'''


def launch_napari(
    project_root: str | Path,
    image_dirs: list[str | Path],
    mask_dirs: list[str | Path],
    source_type: str = "tif",
    *,
    session_id: str | None = None,
    scene: str | None = None,
    initial_track_filter: list[int] | None = None,
    voxel_z: float = 1.0,
    voxel_xy: float = 1.0,
    viz_3d: bool = False,
) -> subprocess.Popen:
    """Spawn the Data Viewer's napari subprocess and return its ``Popen``.

    The first image/mask directory is used as the primary source. When
    ``session_id`` is given, an IPC dir is created and a seed ``filter_tracks``
    command is written so napari shows ``initial_track_filter`` on startup.
    """
    raw_dir = str(image_dirs[0]) if image_dirs else ""
    mask_dir = str(mask_dirs[0]) if mask_dirs else ""
    ipc_dir_path = None
    if session_id:
        ipc_dir_path = str(ipc.ipc_dir(project_root, session_id))

    script = build_napari_script(
        str(project_root),
        raw_dir,
        mask_dir,
        source_type,
        session_id=session_id,
        ipc_dir_path=ipc_dir_path,
        scene=scene,
        initial_track_filter=initial_track_filter,
        voxel_z=voxel_z,
        voxel_xy=voxel_xy,
        viz_3d=viz_3d,
    )

    script_file = Path(tempfile.gettempdir()) / f"bfs_data_viewer_napari_{session_id or 'plain'}.py"
    script_file.write_text(script, encoding="utf-8")

    proc = subprocess.Popen([sys.executable, str(script_file)])  # noqa: S603

    # Seed an initial filter command so napari's poll loop applies it.
    if session_id and initial_track_filter:
        ipc.write_napari_command(
            project_root,
            session_id,
            track_ids=initial_track_filter,
            position=scene,
            mode="overlay",
        )
    return proc
