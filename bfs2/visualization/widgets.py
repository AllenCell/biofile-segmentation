"""
MagicGUI widgets for interactive Napari track visualization.

Implements position selection and track filtering widgets for exploring
multi-position time-lapse datasets with tracked nuclei.

Original source: view_tracked_nuclei_magicgui_fast_nojson_ViewSingleTrack_SetBlending_additive2.py
Lines: 1115-1657
"""

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from bfs2.utils.channel_naming import parse_channel_index

from .lineage_tree import LineageTreeWidget
from .napari_viewer import (
    add_image_layer,
    add_labels_layer,
    add_tracks_layer,
    load_position_data,
    source_folder_label,
)
from .track_coloring import (
    create_colormap_change_callback,
    sync_track_colors_via_colormap,
)


def process_qt_events():
    """Process pending Qt events to prevent UI race conditions."""
    try:
        from qtpy.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            app.processEvents()
    except Exception as e:
        print(f"[DEBUG] Could not process Qt events: {e}")


class VisualizationState:
    """
    Global state manager for visualization widgets.

    Attributes
    ----------
    viewer : napari.Viewer or None
        Active Napari viewer instance
    raw_dir : str
        Directory containing raw TIFF files
    mask_dir : str
        Root directory containing tracked masks
    available_positions : List[str]
        List of valid position identifiers
    current_track_data : np.ndarray or None
        Current track data array
    current_tracks_layer : napari.layers.Tracks or None
        Current tracks layer reference
    available_track_ids : List[int]
        List of unique track IDs in current dataset
    track_filter_widget : magicgui widget or None
        Reference to track filter widget
    voxel_size : Tuple[float, float, float]
        Voxel dimensions (Z, Y, X) in microns

    Notes
    -----
    Original implementation used global variables at lines 129-139
    Refactored as class for better encapsulation and testability
    """

    def __init__(self, voxel_size=(0.50, 0.16, 0.16)):
        """Initialize visualization state."""
        self.viewer = None
        self.raw_dir = ""
        self.mask_dir = ""
        self.available_positions = []
        self.current_scene_id = ""  # Currently loaded scene identifier
        self.current_track_data = None
        self.current_tracks_layer = None
        self.available_track_ids = []
        self.track_filter_widget = None
        self.arboretum_widget = None
        self.lineage_tree_widget = None
        self.lineage_tree_dock = None
        self.original_track_graph = {}
        self.voxel_size = voxel_size
        self.image_channels = None  # List[int] or None for all
        self.mask_channels = None  # List[int] or None for all
        self.selected_positions = None  # List[str] - filtered list from Streamlit
        self.current_selected_track_id = None  # Track ID from annotation widget selection
        self.additional_mask_dirs: list[str] = []  # Extra mask dirs for multi-source
        self.additional_raw_dirs: list[str] = []  # Extra raw dirs for multi-source
        self.on_scene_loaded_callbacks: list = []  # Callbacks fired after scene loads
        # Scene-selector widget reference, set by launch_annotator after the
        # widget is created. Annotation/prediction row-click handlers use this
        # to programmatically switch scenes when the user clicks a row that
        # belongs to a scene other than the one currently loaded.
        self.position_selector_widget = None
        self._class_colors: dict = {}  # Class name -> hex color, populated by launch_annotator
        self._predictions_df = None  # pd.DataFrame or None, populated by launch_annotator
        # OME-Zarr source support
        # source_type: "tif" (legacy folder of TIFs), "zarr" (OME-Zarr postprocessed),
        # or "auto" (detect from contents)
        self.source_type: str = "tif"
        self.zarr_raw_dir: str = ""
        self.zarr_mask_dir: str = ""
        # Resolved tracking_data.json for the loaded scene. Set for zarr sources,
        # where the TIF layout ({mask_dir}/{scene}/tracking_data.json) does not apply.
        self.current_tracking_json_path: str | None = None

        # Attached later, from outside this module. Declared here for the same
        # reason as AnnotationState's block: `state.X = ...` from another file
        # leaves the attribute invisible to both the reader and the checker.
        #: Per-layer napari display settings captured across a scene switch.
        self._layer_settings_memory: dict[str, Any] = {}
        #: Explicit Track ID LUT directory (launch_annotator GUI/CLI override).
        self.tracking_dir: Path | str | None = None
        #: Predictions CSV chosen in launch_annotator, alongside _predictions_df.
        self._predictions_path: Path | str | None = None


def create_position_selector_widget(state: VisualizationState, available_scene_ids: list[str]):
    """
    Create scene ID selector widget with magicgui.

    Parameters
    ----------
    state : VisualizationState
        Visualization state manager
    available_scene_ids : List[str]
        List of valid scene identifiers

    Returns
    -------
    widget : magicgui widget
        Scene ID selector widget with ComboBox and Load button

    Notes
    -----
    Original function: create_position_selector() at line 1115

    The widget loads all data for selected scene and creates
    three Napari layers: raw image, tracked labels, and tracks.

    Examples
    --------
    >>> state = VisualizationState()
    >>> state.viewer = napari.Viewer()
    >>> scene_ids = ["pos1", "pos2", "pos3"]
    >>> widget = create_position_selector_widget(state, scene_ids)
    >>> viewer.window.add_dock_widget(widget, area='left')
    """
    from magicgui import magicgui

    @magicgui(
        scene_id={"widget_type": "ComboBox", "choices": available_scene_ids, "label": "Scene ID"},
        call_button="Load Scene",
        layout="vertical",
    )
    def scene_id_selector_widget(scene_id: str = available_scene_ids[0] if available_scene_ids else ""):
        """Select and load a specific scene for visualization."""
        print(f"[DEBUG] scene_id_selector called with: '{scene_id}'")

        if not scene_id or scene_id not in available_scene_ids:
            print(f"[DEBUG] Skipping invalid scene_id: '{scene_id}'")
            return

        # Remember the current display mode so we can restore it after loading
        original_ndisplay = state.viewer.dims.ndisplay
        print(f"[DEBUG] Current display mode: {original_ndisplay}D")

        # CRITICAL: Switch to 2D mode BEFORE any layer operations
        # This prevents IndexError crashes when Napari tries to get cursor
        # position in 3D mode while layers are being modified
        try:
            state.viewer.dims.ndisplay = 2
            print("[DEBUG] Switched to 2D mode before layer operations")
        except Exception as e:
            print(f"[WARN] Could not switch to 2D mode: {e}")

        # Process Qt events to let the display mode change take effect
        process_qt_events()
        time.sleep(0.05)

        # Reset global track data first (before clearing layers)
        state.current_track_data = None
        state.current_tracks_layer = None
        state.available_track_ids = []
        state.arboretum_widget = None
        state.lineage_tree_widget = None
        state.lineage_tree_dock = None
        # Re-resolved per scene below (zarr only). Clearing it here — before the
        # early returns on a failed load — stops the previous scene's path from
        # leaking into the lineage tree's volume shading, which prefers it over
        # the mask_dir-derived path.
        state.current_tracking_json_path = None

        # Update track filter to show no tracks available
        update_track_filter_choices(state)

        # Snapshot display settings BEFORE the teardown below destroys them.
        # Contrast limits, which layers were toggled off, and the Labels
        # contour width all reverted to defaults on every scene change, so
        # walking a plate meant re-doing the same setup per position.
        try:
            from bfs2.visualization.layer_settings import capture_layer_settings

            previous_scene = getattr(state, "current_scene_id", "") or ""
            captured = capture_layer_settings(list(state.viewer.layers), previous_scene)
            if captured:
                state._layer_settings_memory = captured
                print(f"[INFO] Remembered display settings for {len(captured)} layer(s)")
        except Exception as exc:
            print(f"[WARN] Could not remember layer display settings: {exc}")

        # Clear existing layers safely (line 1135)
        # Remove layers one by one in reverse order to avoid index issues
        # and give Qt time to clean up
        try:
            while len(state.viewer.layers) > 0:
                layer = state.viewer.layers[-1]
                print(f"[DEBUG] Removing layer: {layer.name}")
                state.viewer.layers.remove(layer)
                # Process events after each layer removal
                process_qt_events()
        except Exception as e:
            print(f"[WARN] Error while clearing layers: {e}")
            # Fallback to clear() if individual removal fails
            try:
                state.viewer.layers.clear()
            except Exception as e2:
                print(f"[ERROR] Could not clear layers: {e2}")

        # Process events and delay to let Qt finish cleanup
        process_qt_events()
        time.sleep(0.1)
        print("[DEBUG] Layers cleared, loading new scene...")

        # Load data for selected scene (line 1146)
        # Dispatch to TIF or Zarr loader based on state.source_type
        zarr_tracking_json_path: str | None = None
        try:
            if state.source_type == "zarr":
                from .napari_viewer import load_position_data_auto
                from .zarr_loaders import find_tracking_json_for_zarr

                raw_source = state.zarr_raw_dir or state.raw_dir
                mask_source = state.zarr_mask_dir or state.mask_dir
                channel_data, resolved_voxel_size = load_position_data_auto(
                    position=scene_id,
                    raw_source=raw_source,
                    mask_source=mask_source,
                    source_type="zarr",
                    voxel_size=state.voxel_size,
                    image_channels=state.image_channels,
                    mask_channels=state.mask_channels,
                )
                # Update state's voxel size from zarr metadata
                state.voxel_size = resolved_voxel_size
                # Resolve the tracking JSON path for this zarr position so
                # the lineage graph can be built below. The legacy
                # ``{mask_dir}/{position}/tracking_data.json`` layout used by
                # the TIF loader does not exist for Zarr outputs.
                if mask_source:
                    zarr_tracking_json_path = find_tracking_json_for_zarr(mask_source, scene_id)
                # Publish it so the lineage tree's volume shading can use it too;
                # that code derives its own path from state.mask_dir, which is
                # empty for zarr sources.
                state.current_tracking_json_path = zarr_tracking_json_path
            else:
                channel_data = load_position_data(
                    scene_id,
                    state.raw_dir,
                    state.mask_dir,
                    state.voxel_size,
                    image_channels=state.image_channels,
                    mask_channels=state.mask_channels,
                )
        except Exception as e:
            print(f"[ERROR] Exception in load_position_data: {e}")
            import traceback

            traceback.print_exc()
            return

        if not channel_data:
            print(f"[ERROR] Could not load data for scene_id {scene_id}")
            return

        scale = state.voxel_size  # (z, y, x) - napari will prepend time axis

        # Extract folder name from raw_dir for image layer naming
        from pathlib import Path

        raw_folder_name = Path(state.raw_dir).name if state.raw_dir else "raw"
        mask_folder_name = source_folder_label(state.mask_dir, scene_id) if state.mask_dir else ""

        # Track data (shared across all channels)
        tr_data = None
        first_lbl_layer = None

        # Add layers for each channel (line 1196)
        try:
            for channel, (img, lbl, tr, is_tracked) in channel_data.items():
                # Store track data from first channel that has it
                if tr_data is None and tr is not None:
                    tr_data = tr

                # Add image layer if available
                if img is not None:
                    # img can be a single array or list of arrays (multiscale)
                    ref_img = img[0] if isinstance(img, list) else img
                    print(f"[INFO] Validating image dimensions for channel {channel}: {ref_img.shape}")
                    if ref_img.ndim != 4:
                        print(f"[ERROR] Image must be 4D (T,Z,Y,X), got {ref_img.ndim}D")
                        continue

                    add_image_layer(
                        state.viewer,
                        img,
                        f"{scene_id}_C{channel}",
                        scale,
                        blending="additive",
                        channel=channel,
                        layer_suffix=raw_folder_name,
                    )
                    print(f"[INFO] Added image layer: {scene_id}_C{channel} {raw_folder_name}")

                # Add labels layer if available
                if lbl is not None:
                    # lbl can be a single array or list of arrays (multiscale)
                    ref_lbl = lbl[0] if isinstance(lbl, list) else lbl
                    print(f"[INFO] Validating labels dimensions for channel {channel}: {ref_lbl.shape}")
                    if ref_lbl.ndim != 4:
                        print(f"[ERROR] Labels must be 4D (T,Z,Y,X), got {ref_lbl.ndim}D")
                        continue

                    lbl_layer = add_labels_layer(
                        state.viewer,
                        lbl,
                        f"{scene_id}_C{channel}",
                        scale,
                        blending="additive",
                        is_tracked=is_tracked,
                        layer_folder=mask_folder_name,
                    )
                    print(f"[INFO] Added labels layer: {lbl_layer.name}")

                    # On tracked layers selected_label IS the track_id. Wire a
                    # lightweight handler so picking a nucleus populates the
                    # Track Filter even when annotation mode is off (Visualize
                    # page). Annotation mode wires its own richer handler
                    # separately; both can coexist.
                    if is_tracked:

                        def _make_track_pick_handler(_layer):
                            def _on_pick(event=None):
                                sel = getattr(_layer, "selected_label", None)
                                if sel is None or int(sel) <= 0:
                                    return
                                tid = int(sel)
                                if tid not in state.available_track_ids:
                                    sample = state.available_track_ids[:5] if state.available_track_ids else []
                                    print(
                                        f"[WARN] Selected track ID {tid} not in available tracks "
                                        f"({len(state.available_track_ids)} total, e.g. {sample}). "
                                        f"Reload the scene if the tracking output changed."
                                    )
                                    return
                                state.current_selected_track_id = tid
                                tfw = getattr(state, "track_filter_widget", None)
                                if tfw is not None:
                                    try:
                                        tfw.track_id.value = str(tid)
                                    except Exception as exc:
                                        print(f"[DEBUG] Track filter sync failed: {exc}")
                                try:
                                    if hasattr(_layer, "show_selected_label") and not _layer.show_selected_label:
                                        _layer.show_selected_label = True
                                except Exception as exc:
                                    print(f"[DEBUG] Could not enable show_selected_label: {exc}")

                            return _on_pick

                        lbl_layer.events.selected_label.connect(_make_track_pick_handler(lbl_layer))

                    # Store first labels layer for track color synchronization
                    if first_lbl_layer is None:
                        first_lbl_layer = lbl_layer

            print(f"[INFO] Successfully added layers for {len(channel_data)} channel(s)")
        except Exception as e:
            print(f"[ERROR] Failed to add layers: {e}")
            import traceback

            traceback.print_exc()
            return

        # Add Tracks layer once if data available (line 1287)
        print(f"[DIAG] Track data check: tr_data={'None' if tr_data is None else f'shape={tr_data.shape}'}")
        if tr_data is not None and len(tr_data):
            try:
                print(f"[DIAG] Calling add_tracks_layer for scene={scene_id}, scale={scale}, mask_dir={state.mask_dir}")
                tracks_layer = add_tracks_layer(
                    state.viewer,
                    tr_data,
                    scene_id,
                    scale,
                    state.mask_dir,
                    blending="additive",
                    tracking_json_path=zarr_tracking_json_path,
                )

                # Store track data and layer globally (line 1377)
                state.current_track_data = tr_data.copy()
                state.current_tracks_layer = tracks_layer
                state.original_track_graph = dict(tracks_layer.graph)  # Save before clearing
                # Clear graph on initial load — full graph draws noisy white connectors.
                # Restored only in lineage mode (Branch A of track filter).
                tracks_layer.graph = {}
                # Convert to Python native ints (not numpy int64) for proper ComboBox display
                state.available_track_ids = sorted(int(x) for x in np.unique(tr_data[:, 0]))
                print(f"[INFO] Stored track data: {len(state.available_track_ids)} unique track IDs")

                # Update track filter widget choices (line 1389)
                update_track_filter_choices(state)

                # Synchronize track colors with first labels layer (line 1398)
                if first_lbl_layer is not None:
                    print("[INFO] Attempting to synchronize track colors with labels...")
                    try:
                        success = sync_track_colors_via_colormap(tracks_layer, first_lbl_layer, tr_data)
                        if success:
                            print("[INFO] Track colors successfully synchronized")
                        else:
                            print("[WARN] Could not sync colors, using default colormap")
                            tracks_layer.colormap = "tab20"
                            tracks_layer.color_by = "track_id"
                    except Exception as e:
                        print(f"[WARN] Color sync failed: {e}")

                    # Set up event listener for colormap changes (line 1418)
                    callback = create_colormap_change_callback(tracks_layer, first_lbl_layer, tr_data)
                    first_lbl_layer.events.colormap.connect(callback)

                # Add click-to-select callback on tracks layer so clicking a
                # track in the viewer auto-fills the track filter (works in
                # both Classify and Visualize paths)
                def _on_track_click(layer, event):
                    track_id_val = layer.get_value(event.position, world=True)
                    if track_id_val is not None:
                        track_id_int = int(track_id_val)
                        if track_id_int in state.available_track_ids:
                            state.current_selected_track_id = track_id_int
                            if state.track_filter_widget is not None:
                                state.track_filter_widget.track_id.value = str(track_id_int)
                                print(f"[INFO] Track clicked: {track_id_int}")

                tracks_layer.mouse_double_click_callbacks.append(_on_track_click)

                print(f"[INFO] Loaded {len(np.unique(tr_data[:, 0]))} tracks")

                # Add arboretum AFTER all color setup to avoid triggering its
                # update_edge_colors callback before a tree is drawn.
                # DISABLED by default (set BFS_NAPARI_ARBORETUM=1 to re-enable): the
                # matplotlib LineageTreeWidget below fully covers interactive lineage
                # browsing + SVG export, while arboretum costs ~50-200ms per scene
                # load, emits a constrained_layout warning, and needs the defensive
                # monkey-patching below. state.arboretum_widget stays None when off;
                # the sync block downstream already guards `if arb is not None`.
                _arboretum_enabled = bool(os.environ.get("BFS_NAPARI_ARBORETUM"))
                try:
                    if not _arboretum_enabled:
                        raise RuntimeError("disabled by default")
                    from napari_arboretum.plugin import Arboretum

                    arb = Arboretum(state.viewer)

                    # --- Guard all arboretum callbacks that crash before a tree is drawn ---

                    # draw_current_time_line fires on every z-slider move;
                    # crashes with ValueError if tree.tracks is empty
                    _orig_draw_line = arb.draw_current_time_line

                    def _safe_draw_line(event=None):
                        try:
                            if arb.plotter.tree.tracks:
                                _orig_draw_line(event)
                        except (ValueError, AttributeError):
                            pass

                    arb.draw_current_time_line = _safe_draw_line
                    # Re-connect the patched version on the dims event
                    try:
                        arb.viewer.dims.events.current_step.disconnect(_orig_draw_line)
                        arb.viewer.dims.events.current_step.connect(_safe_draw_line)
                    except Exception:
                        pass

                    # update_edge_colors crashes on missing 'edges' attribute
                    _orig_update = arb.plotter.update_edge_colors

                    def _safe_update(*args, **kwargs):
                        if hasattr(arb.plotter, "edges"):
                            _orig_update(*args, **kwargs)

                    arb.plotter.update_edge_colors = _safe_update

                    # export_tree crashes if no track selected
                    _orig_export = arb.export_tree

                    def _safe_export():
                        if not hasattr(arb, "_track_id") or not arb.plotter.tree.tracks:
                            from qtpy.QtWidgets import QMessageBox

                            QMessageBox.information(
                                arb,
                                "No track selected",
                                "Select a track first: use 'Show Selected Track Only' in the track filter, "
                                "or double-click a track in the viewer.",
                            )
                            return
                        _orig_export()

                    arb.export_button.clicked.disconnect()
                    arb.export_button.clicked.connect(_safe_export)

                    # --- Pre-wire tracks AFTER all guards are in place ---
                    if arb.tracks_layers:
                        arb.tracks = arb.tracks_layers[0]

                    _arb_dw = state.viewer.window.add_dock_widget(
                        arb,
                        area="right",
                        name="Arboretum",
                        add_vertical_stretch=False,
                    )
                    from bfs2.visualization.resolution_scale_widget import _apply_dock_features

                    _apply_dock_features(_arb_dw)
                    state.arboretum_widget = arb
                    print("[INFO] Added napari-arboretum lineage tree widget")
                except Exception as e:
                    if _arboretum_enabled:
                        print(f"[DEBUG] napari-arboretum not available: {e}")
                    else:
                        print("[INFO] napari-arboretum disabled (set BFS_NAPARI_ARBORETUM=1 to enable)")

                # Add matplotlib lineage tree widget (clickable nodes, SVG export)
                try:
                    ltw = LineageTreeWidget(state)
                    dock = state.viewer.window.add_dock_widget(
                        ltw,
                        area="right",
                        name="Lineage Tree",
                        add_vertical_stretch=False,
                    )
                    from bfs2.visualization.resolution_scale_widget import _apply_dock_features

                    _apply_dock_features(dock)
                    state.lineage_tree_widget = ltw
                    # Keep a handle to the dock so the "Show Lineage Tree" toggle
                    # can hide/show it (only `ltw`, the inner content, was stored
                    # before — so unchecking the box left the dock on screen).
                    # Start hidden: the dock only makes sense with a selection.
                    state.lineage_tree_dock = dock
                    dock.setVisible(False)
                    print("[INFO] Added matplotlib lineage tree widget")
                except Exception as e:
                    print(f"[DEBUG] Could not add lineage tree widget: {e}")

            except Exception as e:
                print(f"[ERROR] Failed to add tracks layer: {e}")
                import traceback

                traceback.print_exc()
                print("[WARN] Continuing without tracks...")
        else:
            print(f"[WARN] No tracking data found for scene_id {scene_id}")
            update_track_filter_choices(state)

        # Process Qt events and reset camera to ensure clean state
        process_qt_events()
        try:
            state.viewer.reset_view()
            print("[DEBUG] Reset viewer camera")
        except Exception as e:
            print(f"[DEBUG] Could not reset view: {e}")

        # Final Qt event processing
        process_qt_events()

        # Restore the original display mode (2D or 3D)
        # This ensures the GUI button state matches the actual display mode
        try:
            state.viewer.dims.ndisplay = original_ndisplay
            print(f"[DEBUG] Restored display mode to {original_ndisplay}D")

            # Force refresh all layers to ensure proper slicing for the display mode
            # This is critical for 4D Dask arrays in 3D mode to avoid IndexError
            process_qt_events()
            for layer in state.viewer.layers:
                try:
                    layer.refresh()
                except Exception as layer_e:
                    print(f"[DEBUG] Could not refresh layer {layer.name}: {layer_e}")
            print("[DEBUG] Refreshed all layers for display mode")
        except Exception as e:
            print(f"[WARN] Could not restore display mode to {original_ndisplay}D: {e}")
            # Fallback to 2D mode if restoration fails
            state.viewer.dims.ndisplay = 2
            print("[DEBUG] Fell back to 2D mode")

        # Final Qt event processing after mode restoration
        process_qt_events()

        # Store current scene_id in state for annotation tracking
        state.current_scene_id = scene_id
        print(f"[INFO] Set current_scene_id to: {scene_id}")

        # Load additional mask/image layers for the new scene
        if state.additional_mask_dirs or state.additional_raw_dirs:
            load_additional_layers(state, scene_id)

        # Re-apply the settings captured before teardown (visibility, contour,
        # opacity, blending), then auto-contrast EVERY layer that supports it.
        # Contrast limits are deliberately not remembered: a previous scene's
        # range is usually wrong for the next one. Runs after the
        # additional layers load so those are covered too, and before the
        # scene-loaded callbacks so annotation colouring gets the last word on
        # the Labels colormap.
        try:
            from bfs2.visualization.layer_settings import apply_layer_settings

            outcome = apply_layer_settings(
                list(state.viewer.layers),
                scene_id,
                getattr(state, "_layer_settings_memory", None),
            )
            print(
                f"[INFO] Layer display: restored {len(outcome['restored'])}, "
                f"auto-contrasted {len(outcome['auto_contrast'])}"
            )
        except Exception as exc:
            print(f"[WARN] Could not re-apply layer display settings: {exc}")

        # Fire scene-loaded callbacks (annotation handler reconnection)
        for callback in state.on_scene_loaded_callbacks:
            try:
                callback(scene_id)
            except Exception as e:
                print(f"[WARN] Error in on_scene_loaded callback: {e}")

        print(f"[INFO] Loaded scene_id {scene_id} with {len(channel_data)} channel(s)")
        print(f"[INFO] Display mode: {original_ndisplay}D. Use Ctrl+Y to toggle between 2D/3D")

    return scene_id_selector_widget


def _get_subtree_track_ids(graph: dict, track_id: int) -> set[int]:
    """Get the selected track + all its descendants.

    If the track is a leaf (no children), step up one level to include its
    parent + siblings so the user sees the division context.
    If the track IS a parent (has children), start from it directly.
    """
    if not graph:
        return {track_id}

    # Build reverse graph: parent -> [children]
    reverse_graph: dict[int, list[int]] = {}
    for child, parents in graph.items():
        for parent in parents if isinstance(parents, list) else [parents]:
            reverse_graph.setdefault(parent, []).append(child)

    # Only step up if this track is a leaf (no children)
    start = track_id
    is_leaf = track_id not in reverse_graph
    if is_leaf and track_id in graph:
        parents = graph[track_id]
        start = parents[0] if isinstance(parents, list) else parents

    # BFS down from start
    all_ids: set[int] = set()
    queue = [start]
    while queue:
        node = queue.pop(0)
        if node in all_ids:
            continue
        all_ids.add(node)
        if node in reverse_graph:
            queue.extend(reverse_graph[node])

    return all_ids


def _set_lineage_dock_visible(state, visible: bool) -> bool:
    """Show or hide the persistent Lineage Tree dock.

    The dock is created once per scene (a long-lived ``QDockWidget``); the
    "Show Lineage Tree" checkbox toggles its visibility rather than recreating
    it. Returns ``True`` if a toggle was applied, ``False`` if there is no dock
    handle or the Qt call failed (so the caller never crashes the callback).
    """
    dock = getattr(state, "lineage_tree_dock", None)
    if dock is None:
        return False
    try:
        dock.setVisible(bool(visible))
        return True
    except Exception as e:  # pragma: no cover - defensive, Qt-only
        print(f"[DEBUG] Could not set lineage dock visibility: {e}")
        return False


def create_track_filter_widget(state: VisualizationState):
    """
    Create track filtering widget for selecting individual tracks.

    Parameters
    ----------
    state : VisualizationState
        Visualization state manager

    Returns
    -------
    widget : magicgui widget
        Track filter widget with checkbox and ComboBox

    Notes
    -----
    Original function: create_track_filter_widget() at line 1535

    Allows filtering to show only a single selected track or all tracks.
    Updates automatically when show_selected or track_id changes.

    Examples
    --------
    >>> state = VisualizationState()
    >>> widget = create_track_filter_widget(state)
    >>> viewer.window.add_dock_widget(widget, area='left')
    """
    from magicgui import magicgui

    @magicgui(
        show_selected={"widget_type": "CheckBox", "text": "Show Selected Track Only"},
        show_lineage={"widget_type": "CheckBox", "text": "Show Lineage Tree"},
        track_id={"widget_type": "LineEdit", "label": "Track ID"},
        auto_call=True,
        layout="vertical",
    )
    def track_filter_widget(show_selected: bool = False, show_lineage: bool = False, track_id: str = ""):
        """Filter tracks to show only selected track, its lineage, or all tracks."""
        if state.current_track_data is None or state.current_tracks_layer is None:
            print("[WARN] No track data loaded. Load a scene first.")
            return

        # Lineage requires a selected track — auto-uncheck if show_selected is off
        if show_lineage and not show_selected:
            if track_filter_widget.show_lineage.value:
                track_filter_widget.show_lineage.value = False
            # Fall through to Branch C to restore all tracks

        # Parse track_id from string field
        parsed_track_id = None
        if track_id and track_id.strip():
            try:
                parsed_track_id = int(track_id.strip())
            except ValueError:
                print(f"[WARN] Invalid track ID: {track_id}")
                parsed_track_id = None

        print(
            f"[DEBUG] Track filter called: show_selected={show_selected}, "
            f"show_lineage={show_lineage}, track_id={parsed_track_id}"
        )

        # Hide the Lineage Tree dock whenever the box is (or was just forced)
        # off. Read the LIVE widget value, not the arg: the coupling above may
        # have flipped it False after the callback was invoked with True.
        # Branch A re-shows it below, so hide-then-maybe-show is safe.
        if not track_filter_widget.show_lineage.value:
            _set_lineage_dock_visible(state, False)

        try:
            # If show_selected but no track_id entered, try annotation widget state
            if show_selected and parsed_track_id is None:
                stored_track_id = getattr(state, "current_selected_track_id", None)
                if stored_track_id is not None and stored_track_id in state.available_track_ids:
                    parsed_track_id = stored_track_id
                    track_filter_widget.track_id.value = str(parsed_track_id)
                    print(f"[INFO] Using track_id from annotation widget: {parsed_track_id}")
                else:
                    # Fallback for Visualize page (no annotation widget wired):
                    # read selected_label off any visible "tracked" labels layer.
                    # In tracked layers, selected_label IS the track_id.
                    viewer = getattr(state, "viewer", None)
                    if viewer is not None:
                        for layer in viewer.layers:
                            if not getattr(layer, "visible", True):
                                continue
                            name = getattr(layer, "name", "")
                            if "tracked" not in name.lower():
                                continue
                            sel = getattr(layer, "selected_label", None)
                            if sel is None or int(sel) <= 0:
                                continue
                            sel_int = int(sel)
                            if sel_int in state.available_track_ids:
                                parsed_track_id = sel_int
                                state.current_selected_track_id = sel_int
                                track_filter_widget.track_id.value = str(sel_int)
                                print(f"[INFO] Using track_id from labels layer '{name}': {sel_int}")
                                break
                    if parsed_track_id is None:
                        print(
                            "[WARN] Show selected is enabled but no track ID selected. "
                            "Click a nucleus in a 'tracked' labels layer, or type a Track ID."
                        )
                        return

            orig_graph = getattr(state, "original_track_graph", {}) or {}

            if show_lineage and parsed_track_id is not None and parsed_track_id in state.available_track_ids:
                # --- Branch A: Show selected track + descendants (subtree below it) ---
                lineage_ids = _get_subtree_track_ids(orig_graph, parsed_track_id)
                print(f"[INFO] Filtering to subtree of track {parsed_track_id} ({len(lineage_ids)} tracks)")

                track_mask = np.isin(state.current_track_data[:, 0].astype(int), list(lineage_ids))
                filtered_track_data = state.current_track_data[track_mask]

                if len(filtered_track_data) == 0:
                    print(f"[WARN] No track points found for track ID {parsed_track_id}")
                    return

                filtered_properties = {
                    "z_position": filtered_track_data[:, 2].copy(),
                    "track_id": filtered_track_data[:, 0].astype(int),
                    "time": filtered_track_data[:, 1].copy(),
                }

                state.current_tracks_layer.data = filtered_track_data
                state.current_tracks_layer.properties = filtered_properties

                # Re-apply lineage graph (napari clears graph on data assignment)
                filtered_ids = set(filtered_track_data[:, 0].astype(int))
                filtered_graph = {
                    k: [p for p in v if p in filtered_ids] for k, v in orig_graph.items() if k in filtered_ids
                }
                filtered_graph = {k: v for k, v in filtered_graph.items() if v}
                state.current_tracks_layer.graph = filtered_graph

                # Sync arboretum
                arb = state.arboretum_widget
                if arb is not None:
                    try:
                        arb.tracks = state.current_tracks_layer
                        arb.track_id = parsed_track_id
                        # Override title to show both root and selected track
                        from napari_arboretum.graph import get_root_id

                        root_id = get_root_id(state.current_tracks_layer, parsed_track_id)
                        if root_id != parsed_track_id:
                            arb.title.setText(f"Lineage Tree #{root_id} (Track {parsed_track_id})")
                    except Exception as e:
                        print(f"[DEBUG] Arboretum sync failed: {e}")

                # Sync matplotlib lineage tree widget
                ltw = state.lineage_tree_widget
                if ltw is not None:
                    try:
                        ltw.show_tree(parsed_track_id)
                    except Exception as e:
                        print(f"[DEBUG] Lineage tree widget sync failed: {e}")
                # Show the lineage dock now that it has a tree to display.
                _set_lineage_dock_visible(state, True)
                # Move the highlighted mask + annotation fields to this track too,
                # so selecting via the filter/lineage stays in sync with the canvas.
                select_track_at_timepoint(state, parsed_track_id)

                print(
                    f"[INFO] Lineage of track {parsed_track_id}: "
                    f"{len(filtered_track_data)} points, {len(filtered_graph)} graph edges"
                )

            elif show_selected and parsed_track_id is not None and parsed_track_id in state.available_track_ids:
                # --- Branch B: Show single track only ---
                track_mask = state.current_track_data[:, 0].astype(int) == parsed_track_id
                filtered_track_data = state.current_track_data[track_mask]

                if len(filtered_track_data) == 0:
                    print(f"[WARN] No track points found for track ID {parsed_track_id}")
                    return

                filtered_properties = {
                    "z_position": filtered_track_data[:, 2].copy(),
                    "track_id": filtered_track_data[:, 0].astype(int),
                    "time": filtered_track_data[:, 1].copy(),
                }

                state.current_tracks_layer.data = filtered_track_data
                state.current_tracks_layer.properties = filtered_properties
                state.current_tracks_layer.graph = {}  # Single track, no lineage edges
                # Move the highlighted mask + annotation fields to this track too.
                select_track_at_timepoint(state, parsed_track_id)

                print(f"[INFO] Showing single track {parsed_track_id}: {len(filtered_track_data)} points")

            else:
                # --- Branch C: Show all tracks ---
                print(f"[INFO] Showing all tracks ({len(state.available_track_ids)} track IDs)")

                original_properties = {
                    "z_position": state.current_track_data[:, 2].copy(),
                    "track_id": state.current_track_data[:, 0].astype(int),
                    "time": state.current_track_data[:, 1].copy(),
                }

                state.current_tracks_layer.data = state.current_track_data
                state.current_tracks_layer.properties = original_properties
                # Clear graph when showing all tracks — the full graph draws
                # thousands of white connector lines which is visually noisy.
                # Graph is only useful in lineage mode (Branch A).
                state.current_tracks_layer.graph = {}

                print(f"[INFO] Restored all tracks: {len(state.current_track_data)} points")

            state.current_tracks_layer.refresh()

        except Exception as e:
            print(f"[ERROR] Failed to filter tracks: {e}")
            import traceback

            traceback.print_exc()

    return track_filter_widget


def apply_track_filter(state: VisualizationState, track_ids: list[int], mode: str = "overlay") -> int:
    """Filter the tracks layer to one or more track ids (multi-track).

    Generalizes the single-track filter branch of ``create_track_filter_widget``
    so an external caller (the Data Viewer over IPC) can highlight an arbitrary
    set of tracks. Passing an empty ``track_ids`` restores all tracks.

    Parameters
    ----------
    state : VisualizationState
        Holds ``current_track_data`` (N×5: track_id, t, z, y, x),
        ``current_tracks_layer`` and ``original_track_graph``.
    track_ids : list[int]
        Track ids to display. Empty -> show all tracks.
    mode : str
        ``"overlay"`` (default) shows the selected tracks together with the
        subset of the lineage graph connecting them; any other value behaves
        the same for now (reserved for future modes).

    Returns
    -------
    int
        Number of track points displayed after filtering (0 if no layer/data).
    """
    if state.current_track_data is None or state.current_tracks_layer is None:
        return 0

    layer = state.current_tracks_layer
    data = state.current_track_data

    wanted = {int(t) for t in track_ids}
    if not wanted:
        # Restore all tracks.
        layer.data = data
        layer.properties = {
            "z_position": data[:, 2].copy(),
            "track_id": data[:, 0].astype(int),
            "time": data[:, 1].copy(),
        }
        layer.graph = {}
        layer.refresh()
        return int(len(data))

    mask = np.isin(data[:, 0].astype(int), list(wanted))
    filtered = data[mask]
    if len(filtered) == 0:
        return 0

    layer.data = filtered
    layer.properties = {
        "z_position": filtered[:, 2].copy(),
        "track_id": filtered[:, 0].astype(int),
        "time": filtered[:, 1].copy(),
    }

    # Restrict the lineage graph to edges fully inside the selected set.
    # Parent values may be stored as a scalar or a list; normalize to a list
    # first (same pattern as _get_subtree_track_ids) before filtering edges.
    orig_graph = getattr(state, "original_track_graph", {}) or {}

    def _parents_list(parents):
        return parents if isinstance(parents, (list, tuple)) else [parents]

    layer.graph = {
        int(child): [int(p) for p in _parents_list(parents) if int(p) in wanted]
        for child, parents in orig_graph.items()
        if int(child) in wanted and any(int(p) in wanted for p in _parents_list(parents))
    }
    layer.refresh()
    return int(len(filtered))


def select_track_at_timepoint(state: VisualizationState, track_id: int, timepoint: int | None = None) -> bool:
    """Highlight one track's mask and drive the annotation widget to it.

    The single place that "selects a track" so a Data Viewer click (over IPC), the
    Track-ID filter field, and a lineage-node click all converge here. It sets the
    tracked-Labels layer's ``selected_label`` (its pixel value IS the track id),
    which fires napari's ``selected_label`` event — and THAT is what populates the
    annotation widget's object_id/track_id fields and the summary-table row (via the
    handlers wired in :func:`create_full_annotation_interface`). ``timepoint`` is
    reserved: the time slider is driven separately (the IPC focus handler / dims),
    and the annotation handler reads the current frame from the viewer dims.

    Returns ``True`` when a tracked-Labels layer was found and updated.
    """
    tid = int(track_id)
    if tid not in (state.available_track_ids or []):
        return False
    viewer = getattr(state, "viewer", None)
    if viewer is None:
        return False
    # Resolve the TRACKED labels layer only (its value is the track id). Never a
    # "… masks"/segmentation layer (value is object_id) — that would highlight the
    # wrong cell.
    layer = next(
        (
            lyr
            for lyr in viewer.layers
            if hasattr(lyr, "selected_label") and "tracked" in (getattr(lyr, "name", "") or "").lower()
        ),
        None,
    )
    if layer is None:
        return False
    try:
        layer.show_selected_label = True
        # Force the selected_label event even when the value is unchanged (a repeat
        # click, or the cold-launch seed): napari only emits on a CHANGE, so bounce
        # through the background label (0) so the annotation handlers always re-fire
        # and refresh object_id/track_id/table row.
        if int(getattr(layer, "selected_label", -1)) == tid:
            layer.selected_label = 0
        layer.selected_label = tid
    except Exception as exc:
        print(f"[DEBUG] Could not select track {tid} mask: {exc}")
        return False
    state.current_selected_track_id = tid
    # Reflect the selection in the track-filter field, COMPARE-BEFORE-WRITE so we
    # never re-enter the magicgui auto_call that may have called us.
    tfw = getattr(state, "track_filter_widget", None)
    if tfw is not None:
        try:
            if str(getattr(tfw.track_id, "value", "")) != str(tid):
                tfw.track_id.value = str(tid)
        except Exception as exc:
            print(f"[DEBUG] Could not sync track-filter field: {exc}")
    return True


def track_focus_coord(track_data: Any, track_id: int, timepoint: int) -> tuple[float, float, float] | None:
    """Return the ``(z, y, x)`` coordinate for ``(track_id, timepoint)``.

    ``track_data`` is an ``(N, 5)`` array of ``[track_id, t, z, y, x]`` rows (the
    napari Tracks layer's ``.data``). Returns the trailing three coordinates of
    the first matching row, or ``None`` when no row matches or the data is empty
    / malformed. Pure helper so the IPC zoom-to-track logic is unit-testable
    without a live napari viewer.
    """
    if track_data is None:
        return None
    try:
        arr = np.asarray(track_data)
    except Exception:
        return None
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 5:
        return None
    mask = (arr[:, 0].astype(int) == int(track_id)) & (arr[:, 1].astype(int) == int(timepoint))
    rows = arr[mask]
    if len(rows) == 0:
        return None
    z, y, x = rows[0, 2], rows[0, 3], rows[0, 4]
    return (float(z), float(y), float(x))


def label_centroid(volume: Any, label: int) -> tuple[float, ...] | None:
    """Return the mean voxel coordinate of ``label`` in ``volume`` (``(z, y, x)`` or ``(y, x)``).

    ``volume`` is one timepoint of a labels layer (3-D or 2-D). Returns ``None`` when
    the label has no voxel there, or the volume is empty or not an array. Pure helper so
    the IPC focus-by-object logic is unit-testable without a live napari viewer.
    """
    try:
        arr = np.asarray(volume)
    except Exception:
        return None
    if arr.ndim < 2 or arr.size == 0:
        return None
    hits = np.nonzero(arr == int(label))
    if not len(hits[0]):
        return None
    return tuple(float(axis.mean()) for axis in hits)


def segmentation_labels_layer(viewer: Any) -> Any:
    """The labels layer whose pixel values are object ids (a ``... masks`` layer), or ``None``.

    A tracked layer's values are track ids, so it never answers an object-id focus
    (:func:`select_track_at_timepoint` is its counterpart).
    """
    for layer in getattr(viewer, "layers", []) or []:
        name = (getattr(layer, "name", "") or "").lower()
        if hasattr(layer, "selected_label") and name.endswith("masks") and "tracked" not in name:
            return layer
    return None


def focus_object_label(
    state: VisualizationState,
    object_id: int,
    timepoint: int | None = None,
    *,
    zoom: bool = True,
    zoom_level: float = 8.0,
) -> bool:
    """Centre napari on one untracked object and select its label (the Data Viewer's object focus).

    ``timepoint`` is the 1-based feature-table timepoint the dashboard sends (the
    layer's time axis is 0-based). Steps the time and Z sliders to the object's
    centroid, centres (and with ``zoom`` zooms) the camera on it and selects the label
    in the segmentation layer. Returns ``False`` when there is no segmentation layer or
    the label is not in that frame, so the caller can say so.
    """
    viewer = getattr(state, "viewer", None)
    layer = segmentation_labels_layer(viewer) if viewer is not None else None
    if layer is None:
        print(f"[BFS IPC] no segmentation labels layer to focus object {object_id}")
        return False
    data = layer.data[0] if getattr(layer, "multiscale", False) else layer.data
    timed = getattr(data, "ndim", 0) >= 3
    step = list(viewer.dims.current_step)
    tp0 = max(0, int(timepoint) - 1) if timepoint is not None else (int(step[0]) if step else 0)
    if timed and tp0 >= int(data.shape[0]):
        print(f"[BFS IPC] timepoint {timepoint} is outside the segmentation layer ({data.shape[0]} frames)")
        return False
    coord = label_centroid(data[tp0] if timed else data, int(object_id))
    if coord is None:
        print(f"[BFS IPC] object {object_id} is not in the segmentation layer at t={tp0}")
        return False
    if timed and step:
        step[0] = tp0
    if len(coord) == 3 and len(step) > 1:
        step[1] = int(round(coord[0]))
    viewer.dims.current_step = tuple(step)
    # napari's scale/translate are numpy arrays: never truth-test them (ambiguous for 2+ elements).
    raw_scale, raw_translate = getattr(layer, "scale", None), getattr(layer, "translate", None)
    scale = (tuple(raw_scale) if raw_scale is not None else ())[-len(coord) :]
    translate = (tuple(raw_translate) if raw_translate is not None else ())[-len(coord) :]
    scale = scale if len(scale) == len(coord) else (1.0,) * len(coord)
    translate = translate if len(translate) == len(coord) else (0.0,) * len(coord)
    world = tuple(float(c) * float(s) + float(t) for c, s, t in zip(coord, scale, translate, strict=True))
    if int(getattr(viewer.dims, "ndisplay", 2)) == 3:
        viewer.camera.center = world
    else:
        viewer.camera.center = world[-2:]
    if zoom:
        viewer.camera.zoom = zoom_level
    layer.show_selected_label = True
    # napari only emits selected_label on a change: bounce through the background so a
    # repeat focus re-fires the annotation handlers too.
    if int(getattr(layer, "selected_label", -1)) == int(object_id):
        layer.selected_label = 0
    layer.selected_label = int(object_id)
    return True


def update_track_filter_choices(state: VisualizationState):
    """
    Update track filter widget when new track data is loaded.

    Parameters
    ----------
    state : VisualizationState
        Visualization state manager

    Notes
    -----
    Called after loading new position data to enable/disable the track filter
    widget based on whether tracks are available.

    Examples
    --------
    >>> state = VisualizationState()
    >>> state.available_track_ids = [1, 2, 3, 5, 8]
    >>> update_track_filter_choices(state)
    [DEBUG] Successfully updated track filter: 5 track IDs available
    """
    print(f"[DEBUG] update_track_filter_choices called with {len(state.available_track_ids)} track IDs")

    if state.track_filter_widget is None:
        print("[ERROR] track_filter_widget is None - widget not stored correctly")
        return

    try:
        if state.available_track_ids:
            # Reset all fields
            state.track_filter_widget.track_id.value = ""
            state.track_filter_widget.show_selected.value = False
            state.track_filter_widget.show_lineage.value = False
            state.track_filter_widget.show_selected.enabled = True
            state.track_filter_widget.show_lineage.enabled = True
            state.track_filter_widget.track_id.enabled = True

            # Add autocomplete so users can discover track IDs
            try:
                from qtpy.QtCore import Qt
                from qtpy.QtWidgets import QCompleter

                completer = QCompleter([str(tid) for tid in state.available_track_ids])
                completer.setFilterMode(Qt.MatchContains)
                completer.setMaxVisibleItems(10)
                native_widget = state.track_filter_widget.track_id.native
                native_widget.setCompleter(completer)
                native_widget.setPlaceholderText(f"Type to search ({len(state.available_track_ids)} tracks)")
            except Exception as e:
                print(f"[DEBUG] Could not add track ID completer: {e}")

            print(f"[DEBUG] Successfully updated track filter: {len(state.available_track_ids)} track IDs available")
        else:
            # Disable the widget when no tracks available
            print("[DEBUG] No track IDs available - disabling widget")
            state.track_filter_widget.track_id.value = ""
            state.track_filter_widget.show_selected.value = False
            state.track_filter_widget.show_lineage.value = False
            state.track_filter_widget.show_selected.enabled = False
            state.track_filter_widget.show_lineage.enabled = False
            state.track_filter_widget.track_id.enabled = False
            print("[DEBUG] Disabled track filter - no tracks available")
    except Exception as e:
        print(f"[ERROR] Failed to update track filter: {e}")
        import traceback

        traceback.print_exc()


def _full_scale_for_4d(arr_ref: Any, base_scale: tuple) -> tuple:
    """Return a 4D-compatible scale tuple by prepending 1 for the time axis.

    Matches the scale handling in napari_viewer.add_image_layer for 4D
    (T, Z, Y, X) data. If the reference array is not 4D or ``base_scale``
    is already 4-element, ``base_scale`` is returned unchanged.
    """
    try:
        ndim = getattr(arr_ref, "ndim", None)
        if ndim == 4 and len(base_scale) == 3:
            return (1,) + tuple(base_scale)
    except Exception:
        pass
    return tuple(base_scale)


def _primary_timepoint_origin(raw_dir: str, mask_dir: str, scene_id: str) -> int | None:
    """First timepoint shown at index 0 of the *primary* stack for ``scene_id``.

    Additional (derived) layers are placed on the same time axis as the primary
    image/label layers, so they must be anchored on the primary series' first
    timepoint -- not on their own. A plugin whose T001 failed writes T002 first,
    and anchoring on itself puts T002 at index 0 while the primary shows T001
    there, shifting the whole overlay by one (N27).

    The primary loader packs positionally after filtering raw and mask files to
    their *common* timepoints (:func:`~bfs2.visualization.dask_loaders.validate_file_alignment`),
    so index 0 is the lowest timepoint present in *every* configured primary
    source -- the minimum of the intersection, not the maximum of the per-directory
    minima. Those differ whenever the primary series have different gaps: for raw
    ``{T001, T003}`` and masks ``{T002, T003}`` the max-of-minima is T002, but the
    primary stack starts at the only shared timepoint, T003. Directories with no
    tokenized TIFF contribute nothing.

    Returns ``None`` when no primary file carries a ``_T<n>`` token, or when the
    configured directories share no timepoint at all, in which case callers leave
    each derived series anchored on itself.
    """
    import re
    from pathlib import Path

    from .dask_loaders import tp_re

    timepoint_sets: list[set[int]] = []
    for base_dir in (raw_dir, mask_dir):
        if not base_dir:
            continue
        base = Path(base_dir)
        scene_dir = base / scene_id if scene_id else base
        if scene_dir.is_dir():
            candidates = list(scene_dir.glob("*.tif")) + list(scene_dir.glob("*.tiff"))
        elif base.is_dir():
            # Flat layout: keep only this scene's files so another scene's
            # timepoint range cannot set the origin.
            candidates = list(base.glob("*.tif")) + list(base.glob("*.tiff"))
            if scene_id:
                scene_token = re.compile(rf"(?<![A-Za-z0-9]){re.escape(scene_id)}(?![A-Za-z0-9])")
                candidates = [f for f in candidates if scene_token.search(f.stem)]
        else:
            continue
        timepoints = {int(m.group(1)) for f in candidates if (m := tp_re.search(f.name))}
        if timepoints:
            timepoint_sets.append(timepoints)

    if not timepoint_sets:
        return None
    common_timepoints = set.intersection(*timepoint_sets)
    return min(common_timepoints) if common_timepoints else None


def _load_additional_tif_mask(
    viewer: Any, add_mask_dir: str, scene_id: str, scale: tuple, origin_timepoint: int | None = None
) -> None:
    """Load a TIF-format additional mask directory as labels layer(s).

    Supports four layouts:
      * Per-scene subdirectory: ``{add_mask_dir}/{scene_id}/*.tif`` (standard
        BFS2 segmented/tracked outputs).
      * Flat single-scene series: ``{add_mask_dir}/*_cp_masks.tif`` /
        ``*_tracked.tif`` (a segment/track run over one stitched scene),
        stacked as timepoints like the per-scene layout.
      * Per-kind/per-scene subdirectory:
        ``{add_mask_dir}/<kind>/{scene_id}/*.tif`` (plugin outputs using
        :meth:`bfs2.plugins.PluginOutputLayout.kind_scene_dir`, e.g.
        ``plugin_output/spheroid_thickness/labels/cc_labels/scene_S0/``).
      * Flat directory: ``{add_mask_dir}/*.tif`` (legacy plugin output
        layout). Files whose names contain ``scene_id`` are preferred;
        otherwise all TIFs in the directory are loaded so the user can
        still see the layer for single-scene projects.
    """
    import re
    from pathlib import Path

    from .dask_loaders import create_lazy_stack

    add_mask_path = Path(add_mask_dir)
    layer_name_base = source_folder_label(add_mask_path, scene_id)
    pos_dir = add_mask_path / scene_id

    # Per-kind/per-scene layout: ``{add_mask_dir}/<kind>/<scene_id>/`` —
    # auto-discover when no direct per-scene subdir exists. Each <kind>
    # contributes its own layer so the napari side panel can toggle
    # ``cc_labels`` vs ``classification`` independently.
    nested_scene_dirs: list[Path] = []
    if scene_id and not pos_dir.exists():
        nested_scene_dirs = [p for p in add_mask_path.glob(f"*/{scene_id}") if p.is_dir()]

    # A segment/track run over a single stitched scene writes its timepoint
    # series flat into the folder (``segmented/<scene>/*_cp_masks.tif``), as the
    # primary loader already resolves. Without this the legacy flat branch
    # below made every timepoint its own layer. Only when EVERY TIF is a mask
    # series file with a _T timepoint token: a legacy plugin folder mixing
    # *_masks.tif with other derived masks (*_classification.tif), or holding
    # distinct mask kinds (*_cell_masks.tif, *_nucleus_masks.tif), keeps one
    # layer per file below.
    flat_tifs = [] if pos_dir.exists() or nested_scene_dirs else sorted(add_mask_path.glob("*.tif"))
    flat_series = bool(flat_tifs) and all(
        f.name.lower().endswith(("_tracked.tif", "_masks.tif")) and re.search(r"_T\d+", f.stem) for f in flat_tifs
    )

    if pos_dir.exists() or flat_series:
        # Per-scene BFS2 convention: group files across channels and stack as
        # timepoints into one labels layer per channel.
        series_dir = pos_dir if pos_dir.exists() else add_mask_path
        candidates = sorted(series_dir.glob("*.tif"))
        if flat_series and scene_id:
            # Narrow to this scene BEFORE picking a suffix, or another scene's
            # *_tracked.tif would win over this scene's *_cp_masks.tif. Fall back
            # to every file only when none names the scene (a stage-renamed
            # single-scene run), as the legacy flat branch below does.
            scene_token = re.compile(rf"(?<![A-Za-z0-9]){re.escape(scene_id)}(?![A-Za-z0-9])")
            candidates = [f for f in candidates if scene_token.search(f.stem)] or candidates
        all_mask_files = (
            [f for f in candidates if f.name.lower().endswith("_tracked.tif")]
            or [f for f in candidates if f.name.lower().endswith("_cp_masks.tif")]
            or candidates
        )
        if not all_mask_files:
            print(f"[WARN] No mask files found in {series_dir}")
            return

        channel_files: dict[int, list] = {}
        for mf in all_mask_files:
            ch = parse_channel_index(mf.name)
            channel = ch if ch is not None else 0
            channel_files.setdefault(channel, []).append(mf)

        for channel, mask_files in sorted(channel_files.items()):
            # Lazy Dask stack: only the displayed timepoint is read (see
            # _load_additional_tif_image for why eager loading exhausted RAM).
            # align_timepoints: index by the filename's _T token, not by
            # position, so a timepoint the writer skipped does not shift every
            # later timepoint one place earlier (N27). origin_timepoint anchors
            # index 0 on the primary series, so a *leading* gap is padded too.
            masks_stack = create_lazy_stack(
                [str(mf) for mf in mask_files], align_timepoints=True, origin_timepoint=origin_timepoint
            )
            if masks_stack is None:
                continue
            full_scale = _full_scale_for_4d(masks_stack, scale)
            layer_name = f"{scene_id} {layer_name_base} C{channel}"
            try:
                # cache=True is required for proper 3D-mode support with lazy Dask arrays.
                viewer.add_labels(masks_stack, name=layer_name, scale=full_scale, blending="additive", cache=True)
                print(f"[INFO] Added mask layer: {layer_name} with shape {masks_stack.shape}")
            except Exception as e:
                print(f"[WARN] Could not add mask layer {layer_name} (shape {masks_stack.shape}): {e}")
                continue
        return

    # Per-kind/per-scene layout (PluginOutputLayout.kind_scene_dir). Each
    # kind contributes its own layer so multiple derived mask types for the
    # same scene (e.g. ``cc_labels`` and ``classification``) can be toggled
    # independently in napari.
    if nested_scene_dirs:
        # Group by ``_T<n>`` across all kinds. Files in each kind directory
        # are the time-series for that derived mask.
        for kind_scene_dir in sorted(nested_scene_dirs):
            kind_name = kind_scene_dir.parent.name  # e.g. "cc_labels"
            kind_files = sorted(kind_scene_dir.glob("*.tif")) + sorted(kind_scene_dir.glob("*.tiff"))
            # Lazy Dask stack of the kind's time-series (4D T,Z,Y,X); only the
            # displayed timepoint is read. Eager loading of every kind's full
            # series at once is what exhausted system RAM on launch.
            # align_timepoints: plugin writers skip timepoints they failed on,
            # so positional stacking mis-registers the overlay (N27).
            masks_stack = create_lazy_stack(
                [str(f) for f in kind_files], align_timepoints=True, origin_timepoint=origin_timepoint
            )
            if masks_stack is None:
                continue
            full_scale = _full_scale_for_4d(masks_stack, scale)
            layer_name = f"{scene_id} {layer_name_base} {kind_name}".strip()
            try:
                # cache=True is required for proper 3D-mode support with lazy Dask arrays.
                viewer.add_labels(masks_stack, name=layer_name, scale=full_scale, blending="additive", cache=True)
                print(f"[INFO] Added plugin mask layer: {layer_name} with shape {masks_stack.shape}")
            except Exception as e:
                print(f"[WARN] Could not add mask layer {layer_name} (shape {masks_stack.shape}): {e}")
        return

    # Flat layout (legacy, e.g. plugin_output/<plugin_name>/labels/): each
    # TIF is a distinct derived mask (e.g. *_cc_labels.tif,
    # *_classification.tif, *_cell_interface_mask.tif), not a timepoint
    # series. Prefer files whose name contains the active scene_id; fall
    # back to all TIFs for single-scene projects. Each file becomes its
    # own labels layer so they don't collide on a phantom T axis.
    flat_files = sorted(add_mask_path.glob("*.tif")) + sorted(add_mask_path.glob("*.tiff"))
    if not flat_files:
        print(f"[WARN] Position {scene_id} not found in {add_mask_dir} (no flat TIFs either)")
        return
    if scene_id:
        scene_token = re.compile(rf"(?<![A-Za-z0-9]){re.escape(scene_id)}(?![A-Za-z0-9])")
        scene_matches = [f for f in flat_files if scene_token.search(f.stem)]
    else:
        scene_matches = []
    mask_files_to_load = scene_matches or flat_files
    if not scene_matches:
        print(
            f"[INFO] Flat mask dir {add_mask_dir}: no files matched scene '{scene_id}'; "
            f"loading all {len(flat_files)} TIF(s)"
        )

    def _derive_suffix(fname: str) -> str:
        """Pick a short label suffix from the filename to distinguish layers."""
        stem = Path(fname).stem
        # Strip channel/timepoint cruft (e.g., "_C0_T0001_cp_masks") so we keep
        # only the semantic tail (e.g., "cc_labels", "cell_interface_mask").
        stripped = re.sub(r".*_T\d+_cp_masks_?", "", stem)
        if stripped == stem:
            stripped = re.sub(r".*_T\d+_?", "", stem)
        return stripped or stem

    from .dask_loaders import create_lazy_array

    for mf in mask_files_to_load:
        # U5/U32: load each flat mask lazily (Dask) instead of an eager
        # tifffile.imread, and pass cache=True to add_labels so 3D mode works
        # with the lazy array. Flat files are distinct derived masks (not a
        # timepoint series), so each gets its own lazy array/layer rather than
        # being stacked via create_lazy_stack.
        arr = create_lazy_array(str(mf))
        if arr is None:
            print(f"[WARN] Could not load {mf}")
            continue

        # Promote 3D (Z, Y, X) to 4D (T=1, Z, Y, X) so it aligns with the
        # time-axis convention used by the primary mask layer.
        stack = arr[np.newaxis, ...] if arr.ndim == 3 else arr
        full_scale = _full_scale_for_4d(stack, scale)
        ch_of_mf = parse_channel_index(mf.name)
        channel_tag = f" C{ch_of_mf}" if ch_of_mf is not None else ""
        suffix = _derive_suffix(mf.name)
        layer_name = f"{scene_id} {layer_name_base}{channel_tag} {suffix}".strip()
        try:
            viewer.add_labels(stack, name=layer_name, scale=full_scale, blending="additive", cache=True)
            print(f"[INFO] Added mask layer: {layer_name} with shape {stack.shape}")
        except Exception as e:
            print(f"[WARN] Could not add mask layer {layer_name} (shape {stack.shape}): {e}")
            continue


def _add_overlay_image_layer(
    viewer: Any, stack: np.ndarray, layer_name: str, full_scale: tuple, kind_scene_dir
) -> None:
    """Add a plugin overlay image with the colormap / contrast hints from its
    ``overlay_render.json`` sidecar (falls back to a grey image)."""
    import json

    cmap = "turbo"
    contrast = None
    side = kind_scene_dir / "overlay_render.json"
    try:
        meta = json.loads(side.read_text()) if side.exists() else {}
    except Exception:
        meta = {}
    # Derive contrast limits from a single representative timepoint so a lazy
    # Dask stack is not fully materialised (which would re-introduce the OOM
    # this lazy path is meant to avoid). stack is 4D (T, Z, Y, X). Fall back to
    # the first timepoint, never to the whole stack — np.asarray(stack) would
    # load every timepoint into RAM and defeat the purpose of lazy loading.
    try:
        sample = np.asarray(stack[stack.shape[0] // 2])
    except (IndexError, TypeError, AttributeError, ValueError) as e:
        print(f"[WARN] Could not sample middle timepoint for contrast ({e}); using first timepoint")
        try:
            sample = np.asarray(stack[0])
        except Exception as e2:  # noqa: BLE001 - degrade to default contrast, never load full stack
            print(f"[WARN] Could not sample first timepoint ({e2}); using default contrast")
            sample = None
    nz = sample[sample > 0] if sample is not None else np.array([])
    if "offset" in meta:  # diverging (signed) overlay, e.g. vorticity
        off = float(meta["offset"])
        cmap = meta.get("colormap", "RdBu")
        if nz.size:
            span = max(abs(float(np.percentile(nz, 1)) - off), abs(float(np.percentile(nz, 99)) - off), 1.0)
            contrast = (off - span, off + span)
    else:
        cmap = meta.get("colormap", "turbo")
        if nz.size:
            contrast = (1.0, max(float(np.percentile(nz, 99)), 2.0))
    # cache=True is required for proper 3D-mode support with lazy Dask arrays.
    kwargs = {"name": layer_name, "scale": full_scale, "blending": "additive", "cache": True}
    if contrast is not None:
        kwargs["contrast_limits"] = contrast
    try:
        viewer.add_image(stack, colormap=cmap, **kwargs)
    except Exception as e:  # napari may not know a given colormap name
        print(f"[WARN] colormap {cmap!r} rejected ({e}); using gray for {layer_name}")
        viewer.add_image(stack, colormap="gray", **kwargs)
    print(f"[INFO] Added overlay image layer: {layer_name} ({cmap}) shape {stack.shape}")


def _load_additional_tif_image(
    viewer: Any, add_raw_dir: str, scene_id: str, scale: tuple, origin_timepoint: int | None = None
) -> None:
    """Load a TIF-format additional raw directory as image layer(s).

    Supports the per-scene ``{dir}/{scene_id}/*.tif`` layout and the plugin
    per-kind/per-scene overlay layout ``{dir}/<kind>/{scene_id}/*.tif`` (each
    kind becomes its own colour-encoded image layer).
    """
    from pathlib import Path

    from .dask_loaders import create_lazy_stack

    add_raw_path = Path(add_raw_dir)
    layer_name_base = add_raw_path.name
    pos_dir = add_raw_path / scene_id

    # Plugin overlay layout: {dir}/<kind>/<scene_id>/ -> one image layer per kind.
    if not pos_dir.exists():
        nested = [p for p in add_raw_path.glob(f"*/{scene_id}") if p.is_dir()] if scene_id else []
        if nested:
            for kind_scene_dir in sorted(nested):
                kind_name = kind_scene_dir.parent.name
                files = sorted(kind_scene_dir.glob("*.tif")) + sorted(kind_scene_dir.glob("*.tiff"))
                # Lazy Dask stack: only the displayed timepoint is read. Eager
                # loading here (tifffile.imread on every file) loaded all of a
                # plugin's overlay kinds' full time-series into RAM at once and
                # exhausted system memory on launch.
                # align_timepoints: the overlay writer skips timepoints whose
                # computation failed, so stacking the surviving files
                # positionally silently shifts the overlay one timepoint
                # earlier from the first gap onward (N27). origin_timepoint
                # anchors index 0 on the primary series so a *leading* gap
                # (the overlay's own first timepoint failed) is padded too.
                stack = create_lazy_stack(
                    [str(f) for f in files], align_timepoints=True, origin_timepoint=origin_timepoint
                )
                if stack is None:
                    continue
                full_scale = _full_scale_for_4d(stack, scale)
                _add_overlay_image_layer(
                    viewer, stack, f"{scene_id} {layer_name_base} {kind_name}".strip(), full_scale, kind_scene_dir
                )
            return
        print(f"[WARN] Position {scene_id} not found in {add_raw_dir}")
        return

    img_files = sorted(pos_dir.glob("*.tif"))
    if not img_files:
        print(f"[WARN] No image files found in {pos_dir}")
        return

    channel_files: dict[int, list] = {}
    for imf in img_files:
        ch = parse_channel_index(imf.name)
        channel = ch if ch is not None else -1
        channel_files.setdefault(channel, []).append(imf)

    # A colour-encoded plugin overlay (e.g. a single kind selected as its own
    # source: images/<kind>) carries an overlay_render.json sidecar in the
    # scene dir; honour its colormap/contrast instead of plain grey.
    is_overlay = (pos_dir / "overlay_render.json").exists()
    for channel, files in sorted(channel_files.items()):
        # align_timepoints: index by the _T token so a gap in this derived
        # series does not mis-register it against the primary stack (N27).
        images_stack = create_lazy_stack(
            [str(f) for f in files], align_timepoints=True, origin_timepoint=origin_timepoint
        )
        if images_stack is None:
            continue
        full_scale = _full_scale_for_4d(images_stack, scale)
        if channel >= 0:
            layer_name = f"{scene_id} {layer_name_base} C{channel}"
        else:
            layer_name = f"{scene_id} {layer_name_base}"
        if is_overlay:
            _add_overlay_image_layer(viewer, images_stack, layer_name, full_scale, pos_dir)
        else:
            viewer.add_image(
                images_stack,
                name=layer_name,
                scale=full_scale,
                colormap="gray",
                blending="additive",
                cache=True,  # required for proper 3D-mode support with lazy Dask arrays
            )
            print(f"[INFO] Added image layer: {layer_name} with shape {images_stack.shape}")


def _load_additional_zarr_mask(viewer: Any, add_mask_dir: str, scene_id: str, scale: tuple) -> None:
    """Load an OME-Zarr-format additional mask directory as labels layer(s).

    Expects the directory to contain ``{scene_id}.zarr`` subdirectories
    (the standard BFS2 ZarrOut layout).
    """
    from pathlib import Path

    from .zarr_loaders import find_position_zarr, load_zarr_channel_multiscale, read_zarr_metadata

    add_mask_path = Path(add_mask_dir)
    layer_name_base = add_mask_path.name
    zarr_path = find_position_zarr(add_mask_dir, scene_id)
    if zarr_path is None:
        print(f"[WARN] Position {scene_id}.zarr not found in {add_mask_dir}")
        return

    try:
        metadata = read_zarr_metadata(str(zarr_path))
    except Exception as e:
        print(f"[WARN] Could not read zarr metadata at {zarr_path}: {e}")
        return
    n_channels = max(1, len(metadata.get("channels") or []))

    for channel in range(n_channels):
        try:
            levels = load_zarr_channel_multiscale(str(zarr_path), channel=channel)
        except Exception as e:
            print(f"[WARN] Could not load zarr mask channel {channel} from {zarr_path}: {e}")
            continue
        if not levels:
            continue
        full_scale = _full_scale_for_4d(levels[0], scale)
        layer_name = f"{scene_id} {layer_name_base} C{channel}"
        # A one-level "pyramid" is not multiscale; see napari_viewer._unwrap_single_level
        is_multiscale = len(levels) > 1
        try:
            viewer.add_labels(
                levels if is_multiscale else levels[0],
                name=layer_name,
                scale=full_scale,
                multiscale=is_multiscale,
                blending="additive",
                cache=True,  # required for proper 3D-mode support with lazy Dask arrays
            )
            print(f"[INFO] Added zarr mask layer: {layer_name} (levels={len(levels)})")
        except Exception as e:
            print(f"[WARN] Could not add zarr mask layer {layer_name}: {e}")


def _load_additional_zarr_image(viewer: Any, add_raw_dir: str, scene_id: str, scale: tuple) -> None:
    """Load an OME-Zarr-format additional raw directory as image layer(s)."""
    from pathlib import Path

    from .zarr_loaders import find_position_zarr, load_zarr_channel_multiscale, read_zarr_metadata

    add_raw_path = Path(add_raw_dir)
    layer_name_base = add_raw_path.name
    zarr_path = find_position_zarr(add_raw_dir, scene_id)
    if zarr_path is None:
        print(f"[WARN] Position {scene_id}.zarr not found in {add_raw_dir}")
        return

    try:
        metadata = read_zarr_metadata(str(zarr_path))
    except Exception as e:
        print(f"[WARN] Could not read zarr metadata at {zarr_path}: {e}")
        return
    n_channels = max(1, len(metadata.get("channels") or []))

    for channel in range(n_channels):
        try:
            levels = load_zarr_channel_multiscale(str(zarr_path), channel=channel)
        except Exception as e:
            print(f"[WARN] Could not load zarr raw channel {channel} from {zarr_path}: {e}")
            continue
        if not levels:
            continue
        full_scale = _full_scale_for_4d(levels[0], scale)
        layer_name = f"{scene_id} {layer_name_base} C{channel}"
        # A one-level "pyramid" is not multiscale; see napari_viewer._unwrap_single_level
        is_multiscale = len(levels) > 1
        try:
            viewer.add_image(
                levels if is_multiscale else levels[0],
                name=layer_name,
                scale=full_scale,
                colormap="gray",
                blending="additive",
                multiscale=is_multiscale,
                cache=True,  # required for proper 3D-mode support with lazy Dask arrays
            )
            print(f"[INFO] Added zarr image layer: {layer_name} (levels={len(levels)})")
        except Exception as e:
            print(f"[WARN] Could not add zarr image layer {layer_name}: {e}")


def load_additional_layers(state: VisualizationState, scene_id: str):
    """Load additional mask/image layers for a scene from state.additional_*_dirs.

    Called after a scene change to reload extra mask and image sources
    that are not covered by the primary mask_dir/raw_dir. Dispatches
    per-directory to TIF or OME-Zarr loader based on
    :func:`detect_source_type`, so a mixed selection (some TIF, some
    zarr) still loads correctly.

    Parameters
    ----------
    state : VisualizationState
        Visualization state with viewer and additional_*_dirs set
    scene_id : str
        Scene identifier (position folder name for TIF, ``.zarr`` stem
        for OME-Zarr)
    """
    from .zarr_loaders import detect_source_type

    viewer = state.viewer
    if viewer is None:
        return

    scale = state.voxel_size
    # Index 0 of every additional layer must be the same timepoint the primary
    # stack shows at index 0, or a derived series whose leading timepoints
    # failed sits one (or more) timepoints too early (N27).
    origin_timepoint = _primary_timepoint_origin(state.raw_dir, state.mask_dir, scene_id)

    for add_mask_dir in state.additional_mask_dirs:
        src_type = detect_source_type(add_mask_dir)
        if src_type == "zarr":
            _load_additional_zarr_mask(viewer, add_mask_dir, scene_id, scale)
        else:
            _load_additional_tif_mask(viewer, add_mask_dir, scene_id, scale, origin_timepoint)

    for add_raw_dir in state.additional_raw_dirs:
        src_type = detect_source_type(add_raw_dir)
        if src_type == "zarr":
            _load_additional_zarr_image(viewer, add_raw_dir, scene_id, scale)
        else:
            _load_additional_tif_image(viewer, add_raw_dir, scene_id, scale, origin_timepoint)
