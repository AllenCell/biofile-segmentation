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

__all__ = ["build_napari_script", "launch_napari", "resolve_tracked_mask_dir"]


def resolve_tracked_mask_dir(
    project_root: str | Path,
    scene: str | None,
    source_type: str,
    fallback_mask_dir: str | Path,
) -> str:
    """Return the mask dir that actually contains ``tracking_data.json``.

    The Data Viewer is handed the SEGMENTED mask dir, but
    :func:`bfs2.visualization.napari_viewer.load_position_data` looks for
    ``{mask_dir}/{scene}/tracking_data.json`` to build the Tracks layer. The
    tracked per-scene ``tracking_data.json`` lives instead under a sibling
    ``<base>_tracked`` directory in ``{project_root}/tracked`` (the same dirs the
    Streamlit launcher enumerates via ``scan_mask_directories``).

    Scan ``{project_root}/tracked`` for a ``*_tracked`` subdir holding a
    per-scene folder (matched on the normalized scene token, like the existing
    scene resolution) that contains ``tracking_data.json``; return that tracked
    mask dir when found, else ``fallback_mask_dir`` unchanged. ``zarr`` sources
    keep their own tracking-json discovery, so they always get the fallback.
    """
    fallback = str(fallback_mask_dir)
    if source_type == "zarr":
        return fallback

    tracked_root = Path(project_root) / "tracked"
    if not tracked_root.is_dir():
        return fallback

    from bfs2.analytics.track_data import norm_scene_value

    token = norm_scene_value(scene) if scene else None

    for subdir in sorted(tracked_root.iterdir()):
        if not (subdir.is_dir() and subdir.name.endswith("_tracked")):
            continue
        scene_folders = [p for p in subdir.iterdir() if p.is_dir()]
        if token is not None:
            match = next((p for p in scene_folders if norm_scene_value(p.name) == token), None)
            candidates = [match] if match is not None else []
        else:
            candidates = scene_folders
        for scene_folder in candidates:
            if (scene_folder / "tracking_data.json").is_file():
                return str(subdir)

    return fallback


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
    annotation_mode: bool = False,
    annotations_file: str | None = None,
    annotation_classes: str = "",
) -> str:
    """Return the Python source for the Data Viewer's napari subprocess.

    When ``session_id`` and ``ipc_dir_path`` are provided, the IPC poll block is
    injected so the dashboard can drive track filtering; otherwise the script is
    a plain viewer (no IPC).

    When ``annotation_mode`` is set (and ``annotations_file`` is given), an
    annotation block is injected that attaches the cell-annotation interface to
    the tracked-labels layer and loads the training set, reusing
    :func:`bfs2.visualization.annotation_widget.create_full_annotation_interface`.
    """
    safe_root = str(project_root).replace("\\", "/")
    # Directory that CONTAINS the importable ``bfs2`` package, so the spawned
    # interpreter can ``import bfs2`` even when bfs2 isn't pip-installed in it.
    # (project_root is the *data* dir and has nothing to do with the package.)
    import bfs2

    pkg_parent = str(Path(bfs2.__file__).resolve().parent.parent).replace("\\", "/")
    safe_raw = str(raw_dir).replace("\\", "/")
    safe_mask = str(mask_dir).replace("\\", "/")
    source_type = source_type if source_type in {"tif", "zarr"} else "tif"
    scene_literal = repr(scene)
    initial_filter = list(initial_track_filter or [])

    poll_block = ""
    if session_id and ipc_dir_path:
        poll_block = ipc.napari_poll_source(ipc_dir_path, viewer_var="viewer", state_var="state")

    # Annotation block (optional): attach the cell-annotation interface + load the
    # training set, reusing create_full_annotation_interface. Ported from the
    # Streamlit annotation launcher (bfs2/ui/streamlit_app/pages/visualize.py); the
    # script's `state.viewer` is set to `viewer`, so the same code runs unchanged.
    # Built as a rendered string and injected via {annotation_block} so the inner
    # f-strings ({name}, {layer.name}, ...) are NOT re-processed by this template.
    annotation_block = ""
    if annotation_mode and annotations_file:
        safe_annotation_classes = annotation_classes.replace('"', '\\"') if annotation_classes else ""
        safe_annotations_file = str(annotations_file).replace("\\", "/")
        annotation_block = rf'''
# Annotation mode: attach the cell-annotation interface to the tracked-labels
# layer and load the training set so a clicked mis-classified cell can be
# re-labeled. The object_id_to_track_id.csv LUT auto-discovers from the tracked
# mask dir; annotations persist to annotations_file.
from pathlib import Path
enable_annotations = {annotation_mode!r}
annotations_file = r"{safe_annotations_file}"
annotation_classes_str = "{safe_annotation_classes}"
if enable_annotations:
    from bfs2.classification.annotations import AnnotationTemplate, AnnotationClass
    from bfs2.classification.annotation_manager import CellAnnotationManager
    from bfs2.visualization import create_full_annotation_interface

    def create_template_from_classes(class_names, class_colors=None):
        default_colors = [
            "#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF",
            "#00FFFF", "#FFA500", "#800080", "#008000", "#FFC0CB"
        ]
        fallback_keys = list("cghjknquw")
        napari_reserved = set("1234567abdefilmoprstuvxyz")
        used_shortcuts = set()
        custom_classes = []
        for i, name in enumerate(class_names):
            first_letter = name[0].lower() if name else None
            if first_letter and first_letter not in napari_reserved and first_letter not in used_shortcuts:
                shortcut = first_letter
            else:
                shortcut = None
                for key in fallback_keys:
                    if key not in used_shortcuts:
                        shortcut = key
                        break
            if shortcut:
                used_shortcuts.add(shortcut)
            color = default_colors[i % len(default_colors)]
            if class_colors and name in class_colors:
                color = class_colors[name]
            custom_classes.append(AnnotationClass(
                name=name,
                description=f"Class: {{name}}",
                color=color,
                shortcut=shortcut,
            ))
        return AnnotationTemplate(classes=custom_classes)

    existing_class_colors = None
    existing_class_names = None
    if Path(annotations_file).exists():
        try:
            existing_manager = CellAnnotationManager.load(Path(annotations_file))
            existing_class_names = [c for c in existing_manager.class_names if c != "unlabeled"]
            if existing_manager.class_colors:
                existing_class_colors = existing_manager.class_colors.copy()
        except Exception as e:
            print(f"[WARN] Could not load existing annotations: {{e}}")

    if annotation_classes_str:
        class_list = [c.strip() for c in annotation_classes_str.split(",") if c.strip()]
        template = create_template_from_classes(class_list, existing_class_colors)
    elif existing_class_names:
        template = create_template_from_classes(existing_class_names, existing_class_colors)
    else:
        template = AnnotationTemplate()
    print(f"[INFO] Annotation template: {{template.class_names}}")

    Path(annotations_file).parent.mkdir(parents=True, exist_ok=True)

    def add_annotation_widget():
        import napari.layers
        for layer in viewer.layers:
            is_labels = isinstance(layer, napari.layers.Labels)
            named_labels = "labels" in layer.name.lower() or "tracked" in layer.name.lower()
            if is_labels or named_labels:
                print(f"[INFO] Adding annotation widget for layer: {{layer.name}}")
                _ann_widget, _ann_state = create_full_annotation_interface(
                    viewer=viewer,
                    labels_layer=layer,
                    template=template,
                    save_path=annotations_file,
                    visualization_state=state,
                    predictions_df=None,
                )
                # Stash the AnnotationState where the IPC poll loop can reach it so a
                # clicked datapoint can drive the annotation widget's cell selection.
                state._bfs_annotation_state = _ann_state
                print(f"[INFO] Annotations will be saved to: {{annotations_file}}")
                return True
        return False

    if not add_annotation_widget():
        print("[WARN] No labels layer yet; annotation widget will attach on insert.")

        @viewer.layers.events.inserted.connect
        def _bfs_on_layer_inserted(event):
            import napari.layers
            layer = event.value
            is_labels = isinstance(layer, napari.layers.Labels)
            named_labels = "labels" in layer.name.lower() or "tracked" in layer.name.lower()
            if is_labels or named_labels:
                add_annotation_widget()
'''

    return rf'''#!/usr/bin/env python
"""Napari window for the BFS Data Viewer (IPC-driven track filtering)."""
import os
import sys

os.environ["NAPARI_ASYNC"] = "1"
sys.path.insert(0, r"{pkg_parent}")  # dir containing the bfs2 package
sys.path.insert(0, r"{safe_root}")

import napari
from bfs2.visualization.widgets import (
    VisualizationState,
    create_position_selector_widget,
    create_track_filter_widget,
    apply_track_filter,
)
from bfs2.visualization.napari_viewer import discover_positions
from bfs2.analytics.track_data import norm_scene_value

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
# Wire the scene selector onto state so the IPC poll loop can switch scenes
# when a track-filter command targets a different position (dashboard scene
# changed while this napari window stayed on the previous scene).
state.position_selector_widget = selector
viewer.window.add_dock_widget(selector, name="Scene", area="left")
viewer.window.add_dock_widget(filter_widget, name="Track Filter", area="left")

# Load the requested (or first) scene.
#
# The dashboard passes a NORMALIZED scene key (e.g. "S0"), but the real
# image/mask scene FOLDER discovered by discover_positions is a long name
# (e.g. "20260220_H2B lumenoid_..._S0"). Resolve the requested scene by
# matching on the normalized token, falling back to the first scene_id.
_requested = {scene_literal}
_scene = None
if scene_ids:
    if _requested is None:
        _scene = scene_ids[0]
    else:
        _token = norm_scene_value(_requested)
        _scene = next(
            (sid for sid in scene_ids if norm_scene_value(sid) == _token),
            scene_ids[0],
        )
if _scene is not None:
    try:
        selector.scene_id.value = _scene
        selector()
    except Exception as exc:
        print(f"[BFS Data Viewer] initial scene load failed: {{exc}}")

# Apply an initial track selection if one was provided.
_initial = {initial_filter!r}
_seed_id = None
if _initial:
    try:
        apply_track_filter(state, _initial, "overlay")
    except Exception as exc:
        print(f"[BFS Data Viewer] initial filter failed: {{exc}}")
    # Seed the CLICKED track id into the selection state + filter widget BEFORE
    # show-selected is enabled below. The track-filter widget's auto_call, fired
    # when show_selected flips on, otherwise sees an empty track_id field and
    # falls back to the tracked-labels layer's selected_label -- which defaults to
    # napari's label 1 -- so a cold launch would isolate track 1, not the clicked
    # track. Seeding track_id.value makes the callback resolve THIS track.
    try:
        _candidate = int(_initial[0])
        if _candidate in getattr(state, "available_track_ids", []):
            _seed_id = _candidate
            state.current_selected_track_id = _seed_id
            filter_widget.track_id.value = str(_seed_id)
    except Exception as exc:
        print(f"[BFS Data Viewer] seed selection failed: {{exc}}")

# Configure layers for volumetric viewing: attenuated-MIP rendering (used in 3D)
# and continuous auto-contrast on the image channels; show-selected on the tracked
# labels. Rendering/contrast are safe to set in 2D — they take effect on the switch
# to volumetric 3D mode.
for _layer in list(viewer.layers):
    try:
        if isinstance(_layer, napari.layers.Image):
            _layer.rendering = "attenuated_mip"
            try:
                _layer.reset_contrast_limits()  # continuous auto-contrast
            except Exception:
                pass
        elif isinstance(_layer, napari.layers.Labels) and hasattr(_layer, "show_selected_label"):
            # Point the tracked-labels selection at the clicked track before
            # turning show-selected on, so the labels view isolates THAT track
            # rather than napari's default selected_label (1). In tracked layers
            # selected_label IS the track id.
            if _seed_id is not None and "tracked" in getattr(_layer, "name", "").lower():
                try:
                    _layer.selected_label = _seed_id
                except Exception:
                    pass
            _layer.show_selected_label = True
    except Exception as exc:
        print(f"[BFS Data Viewer] layer config failed: {{exc}}")

# Continuous auto-contrast: re-run reset_contrast_limits on every slice change so
# the image channels keep auto-scaling as you navigate time/Z (napari's GUI
# "continuous" autocontrast mode, which has no public layer attribute).
def _bfs_continuous_autocontrast(_evt=None):
    for _img in list(viewer.layers):
        if isinstance(_img, napari.layers.Image):
            try:
                _img.reset_contrast_limits()
            except Exception:
                pass


try:
    viewer.dims.events.current_step.connect(_bfs_continuous_autocontrast)
except Exception as exc:
    print(f"[BFS Data Viewer] continuous autocontrast wiring failed: {{exc}}")

# When a track was selected from the dashboard, check "Show Selected Track Only"
# so the viewer isolates it (the tracked-labels show-selected above complements it).
if _initial:
    try:
        filter_widget.show_selected.value = True
    except Exception as exc:
        print(f"[BFS Data Viewer] show-selected toggle failed: {{exc}}")

if {viz_3d!r}:
    try:
        viewer.dims.ndisplay = 3
    except Exception:
        pass
{annotation_block}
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
    annotation_mode: bool = False,
    annotation_classes: str = "",
    annotation_save_name: str = "annotations",
    annotation_add_timestamp: bool = True,
    annotation_file: str | None = None,
) -> subprocess.Popen:
    """Spawn the Data Viewer's napari subprocess and return its ``Popen``.

    The first image/mask directory is used as the primary source. When
    ``session_id`` is given, an IPC dir is created and a seed ``filter_tracks``
    command is written so napari shows ``initial_track_filter`` on startup.

    When ``annotation_mode`` is set, the generated script opens the cell-annotation
    interface and loads the training set. If ``annotation_file`` (the file the user
    picked in the Visualize tab) is given it is loaded verbatim; otherwise the
    annotations JSON path is derived from ``annotation_save_name`` (+ a timestamp
    when ``annotation_add_timestamp``), mirroring the Streamlit launcher.
    """
    raw_dir = str(image_dirs[0]) if image_dirs else ""
    mask_dir = str(mask_dirs[0]) if mask_dirs else ""
    # Prefer the tracked mask dir (holds per-scene tracking_data.json) so the
    # generated script's load_position_data finds it and the Tracks layer loads.
    if project_root:
        mask_dir = resolve_tracked_mask_dir(project_root, scene, source_type, mask_dir)
    ipc_dir_path = None
    if session_id:
        ipc_dir_path = str(ipc.ipc_dir(project_root, session_id))

    annotations_file = None
    if annotation_mode:
        if annotation_file:
            # The user picked an existing annotation file in the Visualize tab —
            # load it verbatim (continue that training set), no fresh timestamp.
            annotations_file = str(annotation_file)
        else:
            from datetime import datetime

            if annotation_add_timestamp:
                fname = f"{annotation_save_name}_{datetime.now():%Y%m%d_%H%M%S}.json"
            else:
                fname = f"{annotation_save_name}.json"
            annotations_file = str(Path(project_root) / "annotations" / fname)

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
        annotation_mode=annotation_mode,
        annotations_file=annotations_file,
        annotation_classes=annotation_classes,
    )

    script_file = Path(tempfile.gettempdir()) / f"bfs_data_viewer_napari_{session_id or 'plain'}.py"
    script_file.write_text(script, encoding="utf-8")

    proc = subprocess.Popen([sys.executable, str(script_file)])  # noqa: S603

    # Write a launch-time heartbeat IMMEDIATELY so is_alive() reports the window
    # as alive during the multi-second cold start (import napari, build viewer,
    # load scene, attach annotation widgets) BEFORE the in-process QTimer
    # heartbeat starts at napari.run(). Without this, a click during startup sees
    # a stale heartbeat and spawns a SECOND window. The QTimer refreshes it once
    # the event loop runs; a crash-during-startup just goes stale after ~6s.
    if session_id:
        ipc.write_heartbeat(project_root, session_id, "napari")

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
