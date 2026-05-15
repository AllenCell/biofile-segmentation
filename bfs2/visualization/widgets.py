"""
MagicGUI widgets for interactive Napari track visualization.

Implements position selection and track filtering widgets for exploring
multi-position time-lapse datasets with tracked nuclei.

Original source: view_tracked_nuclei_magicgui_fast_nojson_ViewSingleTrack_SetBlending_additive2.py
Lines: 1115-1657
"""

import time

import numpy as np
from magicgui import magicgui

from .napari_viewer import (
    add_image_layer,
    add_labels_layer,
    add_tracks_layer,
    load_position_data,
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
        self.voxel_size = voxel_size
        self.image_channels = None  # List[int] or None for all
        self.mask_channels = None  # List[int] or None for all
        self.selected_positions = None  # List[str] - filtered list from Streamlit
        self.current_selected_track_id = None  # Track ID from annotation widget selection
        self.additional_mask_dirs: list[str] = []  # Extra mask dirs for multi-source
        self.additional_raw_dirs: list[str] = []  # Extra raw dirs for multi-source
        self.on_scene_loaded_callbacks: list = []  # Callbacks fired after scene loads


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

        # Update track filter to show no tracks available
        update_track_filter_choices(state)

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
        try:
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
                    print(f"[INFO] Validating image dimensions for channel {channel}: {img.shape}")
                    if img.ndim != 4:
                        print(f"[ERROR] Image must be 4D (T,Z,Y,X), got {img.ndim}D")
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
                    print(f"[INFO] Validating labels dimensions for channel {channel}: {lbl.shape}")
                    if lbl.ndim != 4:
                        print(f"[ERROR] Labels must be 4D (T,Z,Y,X), got {lbl.ndim}D")
                        continue

                    lbl_layer = add_labels_layer(
                        state.viewer, lbl, f"{scene_id}_C{channel}", scale, blending="additive", is_tracked=is_tracked
                    )
                    layer_type = "tracked" if is_tracked else "masks"
                    print(f"[INFO] Added labels layer: {scene_id}_C{channel} {layer_type}")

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
        if tr_data is not None and len(tr_data):
            try:
                tracks_layer = add_tracks_layer(
                    state.viewer, tr_data, scene_id, scale, state.mask_dir, blending="additive"
                )

                # Store track data and layer globally (line 1377)
                state.current_track_data = tr_data.copy()
                state.current_tracks_layer = tracks_layer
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

                print(f"[INFO] Loaded {len(np.unique(tr_data[:, 0]))} tracks")

            except Exception as e:
                print(f"[ERROR] Failed to add tracks layer: {e}")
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

        # Fire scene-loaded callbacks (annotation handler reconnection)
        for callback in state.on_scene_loaded_callbacks:
            try:
                callback(scene_id)
            except Exception as e:
                print(f"[WARN] Error in on_scene_loaded callback: {e}")

        print(f"[INFO] Loaded scene_id {scene_id} with {len(channel_data)} channel(s)")
        print(f"[INFO] Display mode: {original_ndisplay}D. Use Ctrl+Y to toggle between 2D/3D")

    return scene_id_selector_widget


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

    @magicgui(
        show_selected={"widget_type": "CheckBox", "text": "Show Selected Track Only"},
        track_id={"widget_type": "LineEdit", "label": "Track ID"},
        auto_call=True,  # Automatically call when parameters change
        layout="vertical",
    )
    def track_filter_widget(show_selected: bool = False, track_id: str = ""):
        """Filter tracks to show only selected track or all tracks."""
        if state.current_track_data is None or state.current_tracks_layer is None:
            print("[WARN] No track data loaded. Load a scene first.")
            return

        # Parse track_id from string field
        parsed_track_id = None
        if track_id and track_id.strip():
            try:
                parsed_track_id = int(track_id.strip())
            except ValueError:
                print(f"[WARN] Invalid track ID: {track_id}")
                parsed_track_id = None

        print(f"[DEBUG] Track filter called: show_selected={show_selected}, track_id={parsed_track_id}")

        try:
            # If show_selected but no track_id entered, try to get from visualization state
            # (set by annotation widget when a tracked object is selected)
            if show_selected and parsed_track_id is None:
                stored_track_id = getattr(state, "current_selected_track_id", None)
                if stored_track_id is not None and stored_track_id in state.available_track_ids:
                    parsed_track_id = stored_track_id
                    # Update the text field to reflect this selection
                    track_filter_widget.track_id.value = str(parsed_track_id)
                    print(f"[INFO] Using track_id from annotation widget: {parsed_track_id}")
                else:
                    print("[WARN] Show selected is enabled but no track ID selected. Select a tracked object first.")
                    return

            if show_selected and parsed_track_id is not None and parsed_track_id in state.available_track_ids:
                # Filter to show only the selected track (line 1562)
                print(f"[INFO] Filtering to show only track ID: {parsed_track_id}")

                # Filter track data to only include the selected track ID
                track_mask = state.current_track_data[:, 0] == parsed_track_id
                filtered_track_data = state.current_track_data[track_mask]

                print(f"[DEBUG] Filtered {len(state.current_track_data)} points to {len(filtered_track_data)} points")

                if len(filtered_track_data) == 0:
                    print(f"[WARN] No track points found for track ID {parsed_track_id}")
                    return

                # Create filtered properties (line 1576)
                filtered_properties = {
                    "z_position": filtered_track_data[:, 2].copy(),
                    "track_id": filtered_track_data[:, 0].astype(int),
                    "time": filtered_track_data[:, 1].copy(),
                }

                # Update the tracks layer data
                state.current_tracks_layer.data = filtered_track_data
                state.current_tracks_layer.properties = filtered_properties

                print(f"[INFO] Successfully filtered to track {parsed_track_id}: {len(filtered_track_data)} points")

            else:
                # Show all tracks (line 1594)
                print(f"[INFO] Showing all tracks ({len(state.available_track_ids)} track IDs)")

                # Restore original track data
                original_properties = {
                    "z_position": state.current_track_data[:, 2].copy(),
                    "track_id": state.current_track_data[:, 0].astype(int),
                    "time": state.current_track_data[:, 1].copy(),
                }

                # Update the tracks layer data
                state.current_tracks_layer.data = state.current_track_data
                state.current_tracks_layer.properties = original_properties

                print(f"[INFO] Successfully restored all tracks: {len(state.current_track_data)} points")

            # Force refresh of the tracks layer (line 1610)
            state.current_tracks_layer.refresh()
            print("[DEBUG] Tracks layer refreshed")

        except Exception as e:
            print(f"[ERROR] Failed to filter tracks: {e}")
            import traceback

            traceback.print_exc()

    return track_filter_widget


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
            # Enable the widget - track_id field will be set by mouse click
            state.track_filter_widget.track_id.value = ""  # Clear the field
            state.track_filter_widget.show_selected.value = False  # Uncheck
            state.track_filter_widget.show_selected.enabled = True
            state.track_filter_widget.track_id.enabled = True
            print(f"[DEBUG] Successfully updated track filter: {len(state.available_track_ids)} track IDs available")
        else:
            # Disable the widget when no tracks available
            print("[DEBUG] No track IDs available - disabling widget")
            state.track_filter_widget.track_id.value = ""
            state.track_filter_widget.show_selected.value = False
            state.track_filter_widget.show_selected.enabled = False
            state.track_filter_widget.track_id.enabled = False
            print("[DEBUG] Disabled track filter - no tracks available")
    except Exception as e:
        print(f"[ERROR] Failed to update track filter: {e}")
        import traceback

        traceback.print_exc()


def load_additional_layers(state: VisualizationState, scene_id: str):
    """Load additional mask/image layers for a scene from state.additional_*_dirs.

    Called after a scene change to reload extra mask and image sources
    that are not covered by the primary mask_dir/raw_dir.

    Parameters
    ----------
    state : VisualizationState
        Visualization state with viewer and additional_*_dirs set
    scene_id : str
        Scene identifier (position folder name)
    """
    import re
    from pathlib import Path

    import tifffile

    viewer = state.viewer
    if viewer is None:
        return

    scale = state.voxel_size

    # Load additional mask directories as labels layers
    for add_mask_dir in state.additional_mask_dirs:
        add_mask_path = Path(add_mask_dir)
        layer_name_base = add_mask_path.name
        pos_dir = add_mask_path / scene_id
        if not pos_dir.exists():
            print(f"[WARN] Position {scene_id} not found in {add_mask_dir}")
            continue

        all_mask_files = (
            sorted(pos_dir.glob("*_tracked.tif"))
            or sorted(pos_dir.glob("*_cp_masks.tif"))
            or sorted(pos_dir.glob("*.tif"))
        )
        if not all_mask_files:
            print(f"[WARN] No mask files found in {pos_dir}")
            continue

        channel_files: dict[int, list] = {}
        for mf in all_mask_files:
            match = re.search(r"_C(\d+)[_.]", mf.name)
            channel = int(match.group(1)) if match else 0
            channel_files.setdefault(channel, []).append(mf)

        for channel, mask_files in sorted(channel_files.items()):
            masks_data = []
            for mf in mask_files:
                try:
                    masks_data.append(tifffile.imread(str(mf)))
                except Exception as e:
                    print(f"[WARN] Could not load {mf}: {e}")
            if masks_data:
                masks_stack = np.stack(masks_data, axis=0) if len(masks_data) > 1 else masks_data[0][np.newaxis, ...]
                layer_name = f"{scene_id} {layer_name_base} C{channel}"
                viewer.add_labels(masks_stack, name=layer_name, scale=scale, blending="additive")
                print(f"[INFO] Added mask layer: {layer_name} with shape {masks_stack.shape}")

    # Load additional raw directories as image layers
    for add_raw_dir in state.additional_raw_dirs:
        add_raw_path = Path(add_raw_dir)
        layer_name_base = add_raw_path.name
        pos_dir = add_raw_path / scene_id
        if not pos_dir.exists():
            print(f"[WARN] Position {scene_id} not found in {add_raw_dir}")
            continue

        img_files = sorted(pos_dir.glob("*.tif"))
        if not img_files:
            print(f"[WARN] No image files found in {pos_dir}")
            continue

        channel_files = {}
        for imf in img_files:
            match = re.search(r"_C(\d+)[_.]", imf.name)
            channel = int(match.group(1)) if match else -1
            channel_files.setdefault(channel, []).append(imf)

        for channel, files in sorted(channel_files.items()):
            images_data = []
            for imf in files:
                try:
                    images_data.append(tifffile.imread(str(imf)))
                except Exception as e:
                    print(f"[WARN] Could not load {imf}: {e}")
            if images_data:
                images_stack = (
                    np.stack(images_data, axis=0) if len(images_data) > 1 else images_data[0][np.newaxis, ...]
                )
                if channel >= 0:
                    layer_name = f"{scene_id} {layer_name_base} C{channel}"
                else:
                    layer_name = f"{scene_id} {layer_name_base}"
                viewer.add_image(
                    images_stack,
                    name=layer_name,
                    scale=scale,
                    colormap="gray",
                    blending="additive",
                )
                print(f"[INFO] Added image layer: {layer_name} with shape {images_stack.shape}")
