"""
Napari annotation widget for interactive cell labeling.

Provides a MagicGUI-based widget for annotating objects with customizable
class labels from annotation templates. Integrates with the classification
module for training supervised classifiers.

Features:
- Customizable annotation classes via templates
- Keyboard shortcuts for rapid annotation
- Click-to-annotate on labels layer
- Annotation persistence and export
- Integration with classification training
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from magicgui import magicgui
from magicgui.widgets import Container, Label, Table

if TYPE_CHECKING:
    import napari

logger = logging.getLogger(__name__)


def create_annotation_summary_widget(state: AnnotationState, template: Any):
    """
    Create a summary widget showing annotations table and class totals.

    Parameters
    ----------
    state : AnnotationState
        Annotation state with manager
    template : AnnotationTemplate
        Template with class definitions

    Returns
    -------
    container : Container
        Widget containing summary table and totals
    update_func : callable
        Function to call to refresh the display
    """
    # Create labels for totals
    totals_label = Label(value="Class Totals: (none)")
    count_label = Label(value="Total annotations: 0")

    # Create table widget for annotations
    # Table columns: Scene ID, Object ID, Track ID, Timepoint, Training Class
    annotations_table = Table(
        value={"Scene ID": [], "Object ID": [], "Track ID": [], "Timepoint": [], "Training Class": []}
    )

    # Configure table to expand and show more rows
    try:
        native = annotations_table.native
        from qtpy.QtWidgets import QAbstractItemView, QSizePolicy

        # Set minimum height but allow expanding
        native.setMinimumHeight(200)
        # Enable stretching to fill available space
        native.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Stretch last column to fill width
        header = native.horizontalHeader()
        if header is not None:
            header.setStretchLastSection(True)
        # Enable extended selection mode (Ctrl+click, Shift+click for multi-select)
        native.setSelectionMode(QAbstractItemView.ExtendedSelection)
        native.setSelectionBehavior(QAbstractItemView.SelectRows)
    except Exception as e:
        logger.debug(f"Could not configure table size: {e}")

    def update_summary():
        """Update the summary display with current annotations."""
        if state.annotation_manager is None:
            return

        # Get all annotations
        all_annotations = state.annotation_manager.get_all_annotations()
        n_total = len(all_annotations)

        # Build table data
        scene_ids = []
        object_ids = []
        track_ids = []
        timepoints = []
        classes = []

        for ann in all_annotations:
            scene_ids.append(str(ann.get("scene_id", "")))
            object_ids.append(str(ann.get("object_id", "")))
            # Track ID may be None/missing in older annotations
            track_id = ann.get("track_id")
            track_ids.append(str(track_id) if track_id is not None else "")
            timepoints.append(str(ann.get("timepoint", "")))
            classes.append(ann.get("label", ""))

        # Update table
        try:
            annotations_table.value = {
                "Scene ID": scene_ids,
                "Object ID": object_ids,
                "Track ID": track_ids,
                "Timepoint": timepoints,
                "Training Class": classes,
            }
        except Exception as e:
            logger.debug(f"Could not update table: {e}")

        # Get class distribution
        class_dist = state.annotation_manager.get_class_distribution()

        # Format totals string
        if class_dist:
            totals_parts = [f"{cls}: {count}" for cls, count in sorted(class_dist.items())]
            totals_str = " | ".join(totals_parts)
        else:
            totals_str = "(none)"

        totals_label.value = f"Class Totals: {totals_str}"
        count_label.value = f"Total annotations: {n_total}"

    # Build container
    container = Container(
        widgets=[
            count_label,
            totals_label,
            annotations_table,
        ],
        layout="vertical",
    )  # type: ignore[type-var]

    # Configure container to expand and fill available space
    try:
        from qtpy.QtWidgets import QSizePolicy

        container.native.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Set a stretch factor for the table within the layout
        layout = container.native.layout()
        if layout is not None:
            # Table is the 3rd widget (index 2), give it high stretch factor
            layout.setStretch(2, 1)  # Table gets stretch
    except Exception as e:
        logger.debug(f"Could not configure container size: {e}")

    # Store update function reference
    container._update_summary = update_summary
    # Store table reference for click handling
    container._annotations_table = annotations_table

    return container, update_summary


class AnnotationState:
    """
    State manager for annotation widget.

    Tracks current annotation session state including selected object,
    current timepoint, position, and annotation manager.
    """

    def __init__(self):
        self.viewer: napari.Viewer | None = None
        self.labels_layer: Any = None  # napari.layers.Labels
        self.annotation_manager: Any = None  # AnnotationManager
        self.current_object_id: int | None = None
        self.current_track_id: int | None = None  # Track ID from tracked layer
        self.current_timepoint: int = 0
        self.current_scene_id: str = ""  # Scene identifier
        self.annotation_callback: Callable | None = None
        self.features_df: Any = None  # pandas DataFrame
        self._click_callback_connected: bool = False
        self.template: Any = None  # AnnotationTemplate
        # Object ID to Track ID lookup table (loaded from object_id_to_track_id.csv)
        # Format: {(scene_id, timepoint, object_id): track_id}
        self.object_id_to_track_id_lut: dict = {}
        # Reverse lookup: {(scene_id, timepoint, track_id): object_id}
        self.track_id_to_object_id_lut: dict = {}


def load_object_id_track_id_lut(mask_dir: Path, scene_id: str, state: AnnotationState) -> bool:
    """
    Load the object_id_to_track_id.csv LUT for a scene.

    Parameters
    ----------
    mask_dir : Path
        Root directory containing tracked masks (e.g., tracked/{name}_tracked)
    scene_id : str
        Scene identifier (position name)
    state : AnnotationState
        Annotation state to store the LUT

    Returns
    -------
    bool
        True if LUT was loaded successfully, False otherwise
    """
    import csv

    # Clear existing LUT
    state.object_id_to_track_id_lut.clear()
    state.track_id_to_object_id_lut.clear()

    # Look for object_id_to_track_id.csv in the scene directory
    lut_path = Path(mask_dir) / scene_id / "object_id_to_track_id.csv"
    if not lut_path.exists():
        logger.debug(f"No object_id_to_track_id.csv found at {lut_path}")
        print(f"[DEBUG] No object_id_to_track_id.csv found at {lut_path}")
        return False

    try:
        with open(lut_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # CSV columns: scene_id, timepoint, object_id, track_id, parent_id
                csv_scene_id = row.get("scene_id", scene_id)
                timepoint = int(row.get("timepoint", 0))
                object_id = int(row.get("object_id", 0))
                track_id = int(row.get("track_id", 0))

                # Build forward lookup: (scene_id, timepoint, object_id) -> track_id
                key = (csv_scene_id, timepoint, object_id)
                state.object_id_to_track_id_lut[key] = track_id

                # Build reverse lookup: (scene_id, timepoint, track_id) -> object_id
                # Note: multiple object_ids can map to same track_id (across timepoints)
                # This reverse lookup is for finding object_id from a tracked layer selection
                reverse_key = (csv_scene_id, timepoint, track_id)
                state.track_id_to_object_id_lut[reverse_key] = object_id

        n_entries = len(state.object_id_to_track_id_lut)
        print(f"[INFO] Loaded object_id_to_track_id LUT with {n_entries} entries from {lut_path}")
        return True

    except Exception as e:
        logger.warning(f"Failed to load object_id_to_track_id.csv: {e}")
        print(f"[WARN] Failed to load object_id_to_track_id.csv: {e}")
        return False


def lookup_track_id(state: AnnotationState, scene_id: str, timepoint: int, object_id: int) -> int | None:
    """
    Look up track_id from object_id using the LUT.

    Parameters
    ----------
    state : AnnotationState
        Annotation state with loaded LUT
    scene_id : str
        Scene identifier
    timepoint : int
        Timepoint (1-based as stored in LUT)
    object_id : int
        Object ID (label from segmentation mask)

    Returns
    -------
    int or None
        Track ID if found, None otherwise
    """
    key = (scene_id, timepoint, object_id)
    return state.object_id_to_track_id_lut.get(key)


def lookup_object_id(state: AnnotationState, scene_id: str, timepoint: int, track_id: int) -> int | None:
    """
    Look up object_id from track_id using the reverse LUT.

    Parameters
    ----------
    state : AnnotationState
        Annotation state with loaded LUT
    scene_id : str
        Scene identifier
    timepoint : int
        Timepoint (1-based as stored in LUT)
    track_id : int
        Track ID from tracked layer

    Returns
    -------
    int or None
        Object ID if found, None otherwise
    """
    key = (scene_id, timepoint, track_id)
    return state.track_id_to_object_id_lut.get(key)


def create_annotation_widgets(
    viewer: Any,  # napari.Viewer
    labels_layer: Any,  # napari.layers.Labels
    template: Any,  # AnnotationTemplate
    save_path: Path | None = None,
    on_annotation_change: Callable | None = None,
    update_summary_func: Callable | None = None,
) -> tuple[Any, Any, AnnotationState]:
    """
    Create annotation widgets using @magicgui decorator pattern.

    This follows the working pattern from view_tracked_nuclei_feats_annotations2.py
    where @magicgui decorated functions are added directly as dock widgets.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    labels_layer : napari.layers.Labels
        Labels layer for annotation
    template : AnnotationTemplate
        Annotation template defining classes
    save_path : Path, optional
        Path for saving annotations
    on_annotation_change : callable, optional
        Callback when annotation is added/changed
    update_summary_func : callable, optional
        Function to update summary display after annotation changes

    Returns
    -------
    annotation_widget : magicgui widget
        Main annotation widget
    save_widget : magicgui widget
        Save annotations widget
    state : AnnotationState
        Annotation state manager
    """
    from bfs2.classification.annotations import AnnotationManager

    # Create state
    state = AnnotationState()
    state.viewer = viewer
    state.labels_layer = labels_layer
    state.template = template

    # Create manager with save path
    state.annotation_manager = AnnotationManager(
        template=template,
        save_path=save_path,
    )

    # Get class choices for dropdown
    class_choices = [c.name for c in template.classes]
    default_class = class_choices[0] if class_choices else ""

    # Create the main annotation widget using @magicgui
    @magicgui(
        call_button="Apply Annotation",
        layout="vertical",
        object_id={"label": "Object ID"},
        track_id={"label": "Track ID", "enabled": False},
        timepoint={"label": "Timepoint"},
        scene_id={"label": "Scene ID", "enabled": False},
        selected_class={"widget_type": "ComboBox", "choices": class_choices, "label": "Class"},
        notes={"widget_type": "TextEdit", "label": "Notes"},
    )
    def annotation_widget(
        object_id: str = "",
        track_id: str = "",
        timepoint: int = 0,
        scene_id: str = "",
        selected_class: str = default_class,
        notes: str = "",
    ):
        """Record an annotation for the selected cell."""
        if not object_id:
            print("[WARN] No object selected - click on a cell first")
            return

        try:
            obj_id = int(object_id)
        except ValueError:
            print(f"[WARN] Invalid object ID: {object_id}")
            return

        # Add annotation with scene_id and track_id
        # Convert from 0-based napari timepoint to 1-based storage timepoint
        storage_timepoint = timepoint + 1
        print(f"[DEBUG] Timepoint conversion: viewer_t={timepoint} -> storage_t={storage_timepoint}")

        # Parse track_id if available
        trk_id = None
        if track_id:
            try:
                trk_id = int(track_id)
            except ValueError:
                trk_id = None

        state.annotation_manager.add_annotation(
            object_id=obj_id,
            timepoint=storage_timepoint,
            label=selected_class,
            scene_id=scene_id,
            notes=notes,
            track_id=trk_id,
        )

        track_info = f", track={trk_id}" if trk_id is not None else ""
        print(
            f"[INFO] Annotated object {obj_id}{track_info} at t={storage_timepoint} (viewer t={timepoint}) scene={scene_id} as '{selected_class}'"
        )

        # Clear notes after recording
        annotation_widget.notes.value = ""

        # Update summary display
        if update_summary_func:
            update_summary_func()

        # Call callback if provided
        if on_annotation_change:
            on_annotation_change(obj_id, storage_timepoint, selected_class)

    # Create save widget
    @magicgui(call_button="Save Annotations")
    def save_widget():
        """Save all annotations to a new timestamped file.

        Each save creates a fresh file with the current timestamp so
        previous annotations are never overwritten.
        """
        import re
        from datetime import datetime

        if state.annotation_manager.save_path:
            # Sync class colors from state to annotation_manager before saving
            state_colors = getattr(state, "_class_colors", {})
            if state_colors:
                state.annotation_manager.class_colors = state_colors.copy()

            # Build a new path with a fresh timestamp.  Strip any
            # existing ``_YYYYMMDD_HHMMSS`` suffix first so we don't
            # accumulate multiple timestamps.
            original = state.annotation_manager.save_path
            stem = original.stem
            stem = re.sub(r"_\d{8}_\d{6}$", "", stem)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            new_path = original.parent / f"{stem}_{timestamp}{original.suffix}"

            state.annotation_manager.save(new_path)
            # Update save_path so the UI reflects the latest file
            state.annotation_manager.save_path = new_path
            n_annotations = len(state.annotation_manager)
            print(f"[INFO] Saved {n_annotations} annotations to {new_path}")
        else:
            print("[WARN] No save path configured")

    # Create load widget
    @magicgui(call_button="Load Annotations")
    def load_widget():
        """Load annotations from file via file dialog."""
        from qtpy.QtWidgets import QApplication, QFileDialog

        # Ensure Qt app is processing events
        app = QApplication.instance()
        if app:
            app.processEvents()

        # Determine starting directory for file dialog
        start_dir = ""
        if state.annotation_manager.save_path:
            start_dir = str(state.annotation_manager.save_path.parent)
        elif save_path:
            start_dir = str(Path(save_path).parent)

        print(f"[INFO] Opening file dialog from: {start_dir}")

        # Open file dialog - always let user choose
        file_path, _ = QFileDialog.getOpenFileName(
            None, "Load Annotations", start_dir, "JSON Files (*.json);;All Files (*)"
        )

        # User cancelled dialog
        if not file_path:
            print("[INFO] Load cancelled - no file selected")
            return

        load_path = Path(file_path)

        # Check file exists
        if not load_path.exists():
            print(f"[ERROR] File does not exist: {load_path}")
            return

        print(f"[INFO] Loading annotations from: {load_path}")

        # Load the new annotation manager
        try:
            new_manager = AnnotationManager.load(load_path)
        except Exception as e:
            print(f"[ERROR] Failed to load annotations: {e}")
            return

        # Replace the annotation manager
        state.annotation_manager = new_manager
        # Update save_path to the loaded file (so Save will save to the same file)
        state.annotation_manager.save_path = load_path

        n_annotations = len(state.annotation_manager)
        print(f"[INFO] Successfully loaded {n_annotations} annotations from {load_path}")

        # Restore class colors from annotation_manager to state
        class_colors = getattr(state.annotation_manager, "class_colors", None)
        if class_colors is None:
            class_colors = getattr(state.annotation_manager, "colors", {})
        if class_colors:
            if not hasattr(state, "_class_colors"):
                state._class_colors = {}
            state._class_colors.update(class_colors)
            print(f"[INFO] Restored {len(class_colors)} class colors: {class_colors}")
        else:
            print("[INFO] No class colors found in loaded file")

        # Update class dropdown with loaded class names
        loaded_classes = [c for c in state.annotation_manager.class_names if c != "unlabeled"]
        if loaded_classes:
            try:
                annotation_widget.selected_class.choices = loaded_classes
                if annotation_widget.selected_class.value not in loaded_classes:
                    annotation_widget.selected_class.value = loaded_classes[0]
                print(f"[INFO] Updated class dropdown with: {loaded_classes}")
            except Exception as e:
                print(f"[WARN] Could not update class dropdown: {e}")

        # Update summary display
        summary_update = getattr(state, "_update_summary", None)
        if summary_update is None:
            summary_update = update_summary_func
        if summary_update:
            summary_update()

        print(f"[INFO] Annotation manager now has {len(state.annotation_manager)} annotations")

    # Create clear widget
    @magicgui(call_button="Clear Annotation")
    def clear_widget():
        """Clear annotations for ALL selected table rows OR the current object_id field."""
        # First, try to get selection from the annotation summary table
        # This is set up in create_full_annotation_interface
        native_table = getattr(state, "_annotations_table_native", None)

        annotations_to_clear = []  # List of (object_id, timepoint) tuples

        # Try to get from table selection first (using annotation_manager directly)
        if native_table is not None:
            selection_model = native_table.selectionModel()
            if selection_model is not None:
                selected_indexes = selection_model.selectedRows()
                if selected_indexes:
                    all_annotations = state.annotation_manager.get_all_annotations()
                    # Collect ALL selected rows
                    for idx in selected_indexes:
                        row_idx = idx.row()
                        if row_idx < len(all_annotations):
                            ann = all_annotations[row_idx]
                            obj_id = ann.get("object_id", ann.get("track_id"))
                            timepoint = ann.get("timepoint")
                            if obj_id is not None and timepoint is not None:
                                annotations_to_clear.append((obj_id, timepoint))

        # Fall back to annotation widget fields if no table selection
        if not annotations_to_clear:
            if not annotation_widget.object_id.value:
                print("[WARN] No object selected - select row(s) in the table or an object first")
                return

            try:
                obj_id = int(annotation_widget.object_id.value)
                # Convert 0-based viewer timepoint to 1-based storage timepoint
                storage_timepoint = int(annotation_widget.timepoint.value) + 1
                annotations_to_clear.append((obj_id, storage_timepoint))
            except (ValueError, TypeError) as e:
                print(f"[ERROR] Could not parse object_id or timepoint: {e}")
                return

        # Clear all selected annotations
        cleared_count = 0
        for obj_id, timepoint in annotations_to_clear:
            existing = state.annotation_manager.get_annotation(obj_id, timepoint)
            if existing is not None:
                state.annotation_manager.remove_annotation(object_id=obj_id, timepoint=timepoint)
                cleared_count += 1

        if cleared_count > 0:
            print(f"[INFO] Cleared {cleared_count} annotation(s)")
        else:
            print("[WARN] No annotations found to clear")

        # Update summary display - use state._update_summary since update_summary_func may be None
        summary_update = getattr(state, "_update_summary", None)
        if summary_update is None:
            summary_update = update_summary_func
        if summary_update:
            summary_update()

    # Create bulk annotation widget - assign all objects in current timepoint to selected class
    @magicgui(call_button="Assign All to Selected Class")
    def bulk_assign_widget():
        """Assign all unannotated objects in current timepoint to the currently selected class."""
        import numpy as np

        try:
            # Get the currently selected class from the annotation widget dropdown
            selected_class = annotation_widget.selected_class.value
            if not selected_class:
                print("[WARN] No class selected - select a class first")
                return

            # Get current timepoint
            if viewer.dims.ndim >= 1:
                current_t = int(viewer.dims.current_step[0])
            else:
                current_t = 0

            # Get current position
            vis_state = getattr(state, "_visualization_state", None)
            current_pos = ""
            if vis_state is not None:
                current_pos = getattr(vis_state, "current_scene_id", "")

            print(
                f"[DEBUG] bulk_assign_widget: current_t={current_t}, current_pos='{current_pos}', class='{selected_class}'"
            )

            # Get all unique label IDs from the current timepoint in labels_layer
            # Use state.labels_layer to get the current reference (survives scene changes)
            current_labels_layer = state.labels_layer
            if current_labels_layer is None:
                print("[WARN] No labels layer available")
                return

            # Get the data at current timepoint
            # labels_layer.data is typically 4D: (T, Z, Y, X)
            print(f"[DEBUG] labels_layer.data.ndim={current_labels_layer.data.ndim}")
            print(f"[DEBUG] labels_layer.data.shape={current_labels_layer.data.shape}")

            # For dask arrays, we need to compute the slice
            data = current_labels_layer.data
            if hasattr(data, "compute"):
                print("[DEBUG] Data is a dask array, will compute slice")

            if data.ndim == 4:
                # 4D data: T, Z, Y, X
                current_slice = data[current_t]
                if hasattr(current_slice, "compute"):
                    print("[DEBUG] Computing dask slice...")
                    current_slice = current_slice.compute()
            elif data.ndim == 3:
                # 3D data: Z, Y, X (no time dimension)
                current_slice = data
                if hasattr(current_slice, "compute"):
                    current_slice = current_slice.compute()
            else:
                print(f"[WARN] Unexpected labels data dimensions: {data.ndim}")
                return

            # Get unique labels (excluding 0 which is background)
            unique_labels = np.unique(current_slice)
            unique_labels = unique_labels[unique_labels > 0]  # Remove background

            print(f"[DEBUG] Found {len(unique_labels)} unique labels at t={current_t}")

            if len(unique_labels) == 0:
                print(f"[WARN] No objects found at timepoint {current_t}")
                return

            # Count how many are already annotated vs new
            already_annotated = 0
            newly_annotated = 0

            # Convert from 0-based napari timepoint to 1-based storage timepoint
            storage_t = current_t + 1

            for label_id in unique_labels:
                label_id_int = int(label_id)
                # Check if already annotated (use storage timepoint)
                existing = state.annotation_manager.get_annotation(label_id_int, storage_t)
                if existing is None:
                    # Add annotation with selected class
                    state.annotation_manager.add_annotation(
                        object_id=label_id_int,
                        timepoint=storage_t,
                        label=selected_class,
                        scene_id=current_pos,
                    )
                    newly_annotated += 1
                else:
                    already_annotated += 1

            print(
                f"[INFO] Bulk annotation at t={storage_t} (viewer t={current_t}): "
                f"assigned {newly_annotated} objects to '{selected_class}', "
                f"{already_annotated} already annotated (skipped)"
            )

            # Update summary display - use state._update_summary since update_summary_func may be None
            summary_update = getattr(state, "_update_summary", None)
            if summary_update is None:
                summary_update = update_summary_func
            if summary_update:
                summary_update()
            else:
                print("[WARN] No summary update function available")

        except Exception as e:
            print(f"[ERROR] Bulk annotation failed: {e}")
            import traceback

            traceback.print_exc()

    # Store custom class colors in state (initialized from template)
    state._class_colors = {}
    for cls in template.classes:
        hex_color = getattr(cls, "color", "#808080")
        state._class_colors[cls.name] = hex_color

    # Create class color editor widget showing all classes at once
    from magicgui.widgets import Container as MagicContainer
    from magicgui.widgets import PushButton

    def _is_light_color(hex_color):
        """Check if color is light (for text contrast)."""
        try:
            hex_color = hex_color.lstrip("#")
            r = int(hex_color[0:2], 16)
            g = int(hex_color[2:4], 16)
            b = int(hex_color[4:6], 16)
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            return luminance > 128
        except Exception:
            return False

    def _style_color_button(btn, hex_color):
        """Apply background color styling to a button."""
        try:
            text_color = "#000000" if _is_light_color(hex_color) else "#FFFFFF"
            btn.native.setStyleSheet(
                f"background-color: {hex_color}; color: {text_color}; padding: 4px 8px; text-align: left;"
            )
        except Exception:
            pass

    def _make_color_picker(cls_name, btn):
        """Create a color picker callback for a specific class."""

        def _open_picker():
            from qtpy.QtGui import QColor
            from qtpy.QtWidgets import QColorDialog

            current_hex = state._class_colors.get(cls_name, "#808080")
            initial_color = QColor(current_hex)
            color = QColorDialog.getColor(initial_color, None, f"Select color for '{cls_name}'")

            if color.isValid():
                new_hex = color.name()
                state._class_colors[cls_name] = new_hex
                for cls in template.classes:
                    if cls.name == cls_name:
                        cls.color = new_hex
                        break
                _style_color_button(btn, new_hex)
                print(f"[INFO] Set color for '{cls_name}' to {new_hex}")

        return _open_picker

    class_color_buttons = []
    for cls in template.classes:
        hex_color = state._class_colors.get(cls.name, "#808080")
        btn = PushButton(text=cls.name)
        _style_color_button(btn, hex_color)
        btn.changed.connect(_make_color_picker(cls.name, btn))
        class_color_buttons.append(btn)

    edit_class_color_widget = MagicContainer(
        widgets=class_color_buttons,
        layout="vertical",
    )

    # Connect to labels layer selected_label event to auto-populate object_id and track_id
    # Create a factory to make handlers for each labels layer (supports C0, C1, tracked, etc.)
    def make_update_object_id_handler(layer):
        """Create a handler for a specific labels layer."""

        def _update_object_id_on_select(event=None):
            """Update object_id and track_id fields when a label is selected in napari.

            For segmentation layers: selected_label = object_id, look up track_id
            For tracked layers: selected_label = track_id, look up object_id

            Note: Bidirectional table sync is handled separately in create_full_annotation_interface
            via the sync_table_to_canvas_selection handler connected to labels_layer.events.selected_label.
            This function only updates the annotation widget fields.
            """
            layer_name = getattr(layer, "name", "unknown")
            print(f"[DEBUG] _update_object_id_on_select called for layer: {layer_name}")

            # Check if we're syncing from table to avoid redundant updates
            syncing_flag = getattr(state, "_syncing", None)
            if syncing_flag is not None and syncing_flag[0]:
                print("[DEBUG] Returning early due to syncing flag")
                return

            try:
                selected_label = getattr(layer, "selected_label", None)
                print(f"[DEBUG] selected_label from layer {layer_name} = {selected_label}")
                if selected_label is not None and selected_label > 0:
                    selected_label_int = int(selected_label)

                    # Determine if this is a tracked layer
                    is_tracked_layer = "tracked" in layer_name.lower()

                    # Get current timepoint (0-based viewer, then convert to 1-based for LUT)
                    current_t = 0
                    if viewer.dims.ndim >= 1:
                        current_t = int(viewer.dims.current_step[0])
                        annotation_widget.timepoint.value = current_t
                    storage_timepoint = current_t + 1

                    # Update position from visualization state if available
                    vis_state = getattr(state, "_visualization_state", None)
                    current_pos = ""
                    if vis_state is not None:
                        current_pos = getattr(vis_state, "current_scene_id", "")
                        if hasattr(annotation_widget, "scene_id"):
                            annotation_widget.scene_id.value = current_pos
                        state.current_scene_id = current_pos

                    # Helper function to update track filter field
                    def update_track_filter_field(track_id_value):
                        """Update the track filter field to show the selected track_id."""
                        if vis_state is not None and track_id_value is not None:
                            vis_state.current_selected_track_id = track_id_value
                            # Also update the track filter widget field directly
                            track_filter = getattr(vis_state, "track_filter_widget", None)
                            if track_filter is not None:
                                available_ids = getattr(vis_state, "available_track_ids", [])
                                if track_id_value in available_ids:
                                    try:
                                        track_filter.track_id.value = str(track_id_value)
                                        print(f"[INFO] Updated track filter field to: {track_id_value}")
                                    except Exception as e:
                                        print(f"[DEBUG] Could not update track filter field: {e}")

                    # Update object_id and track_id based on layer type
                    if is_tracked_layer:
                        # Tracked layer: selected_label is track_id
                        track_id_val = selected_label_int
                        annotation_widget.track_id.value = str(track_id_val)
                        state.current_track_id = track_id_val

                        # Update track filter dropdown
                        update_track_filter_field(track_id_val)

                        # Look up corresponding object_id from LUT
                        object_id_val = lookup_object_id(state, current_pos, storage_timepoint, track_id_val)
                        if object_id_val is not None:
                            annotation_widget.object_id.value = str(object_id_val)
                            state.current_object_id = object_id_val
                            print(f"[INFO] Tracked layer: track_id={track_id_val} -> object_id={object_id_val}")
                        else:
                            annotation_widget.object_id.value = ""
                            state.current_object_id = None
                            print(f"[WARN] Tracked layer: track_id={track_id_val}, no object_id mapping found")
                    else:
                        # Segmentation layer: selected_label is object_id
                        object_id_val = selected_label_int
                        annotation_widget.object_id.value = str(object_id_val)
                        state.current_object_id = object_id_val

                        # Look up corresponding track_id from LUT
                        track_id_val = lookup_track_id(state, current_pos, storage_timepoint, object_id_val)
                        if track_id_val is not None:
                            annotation_widget.track_id.value = str(track_id_val)
                            state.current_track_id = track_id_val
                            # Update track filter dropdown
                            update_track_filter_field(track_id_val)
                            print(f"[INFO] Segmentation layer: object_id={object_id_val} -> track_id={track_id_val}")
                        else:
                            annotation_widget.track_id.value = ""
                            state.current_track_id = None
                            if vis_state is not None:
                                vis_state.current_selected_track_id = None
                            print(f"[DEBUG] Segmentation layer: object_id={object_id_val}, no track_id mapping found")

                    # Auto-enable "show selected" when an object is clicked
                    # This keeps all masks visible on startup but highlights when selecting
                    try:
                        if hasattr(layer, "show_selected_label") and not layer.show_selected_label:
                            layer.show_selected_label = True
                            print(f"[INFO] Enabled 'show selected' on labels layer: {layer_name}")
                    except Exception:
                        pass

                    # Check for existing annotation using object_id (use 1-based storage timepoint)
                    obj_id_for_lookup = state.current_object_id
                    if obj_id_for_lookup is not None:
                        existing = state.annotation_manager.get_annotation(obj_id_for_lookup, storage_timepoint)
                        if existing:
                            # Don't change selected_class - user controls it via shortcuts/dropdown
                            print(
                                f"[INFO] Selected object {obj_id_for_lookup} from {layer_name} (annotated: {existing})"
                            )
                        else:
                            print(f"[INFO] Selected object {obj_id_for_lookup} from {layer_name} (not annotated)")
            except Exception as e:
                print(f"[ERROR] Error in _update_object_id_on_select: {e}")
                import traceback

                traceback.print_exc()
                logger.debug(f"Error updating object_id: {e}")

        return _update_object_id_on_select

    # Connect to viewer dims to auto-update timepoint when slider changes
    def _update_timepoint_on_slider(event=None):
        """Update timepoint field when the time slider changes."""
        try:
            if viewer.dims.ndim >= 1:
                current_t = int(viewer.dims.current_step[0])
                annotation_widget.timepoint.value = current_t
        except Exception as e:
            logger.debug(f"Error updating timepoint: {e}")

    # Try to connect the events to ALL labels layers in the viewer (supports C0, C1, etc.)
    # First, get all Labels layers from the viewer
    import napari

    connected_layers = []
    for layer in viewer.layers:
        if isinstance(layer, napari.layers.Labels):
            try:
                handler = make_update_object_id_handler(layer)
                layer.events.selected_label.connect(handler)
                connected_layers.append(layer.name)
                print(f"[INFO] Connected label selection handler for layer: {layer.name}")
            except Exception as e:
                logger.warning(f"Could not connect label selection handler for {layer.name}: {e}")

    # Store connected layer names in state for reference
    state._connected_labels_layers = connected_layers

    if not connected_layers:
        # Fallback: connect to the passed-in labels_layer
        try:
            handler = make_update_object_id_handler(labels_layer)
            labels_layer.events.selected_label.connect(handler)
            print(f"[INFO] Connected label selection handler (fallback) for: {labels_layer.name}")
        except Exception as e:
            logger.warning(f"Could not connect label selection handler: {e}")
    else:
        print(f"[INFO] Connected label selection handlers for {len(connected_layers)} layers: {connected_layers}")

    try:
        viewer.dims.events.current_step.connect(_update_timepoint_on_slider)
        print("[INFO] Connected timepoint slider handler")
    except Exception as e:
        logger.warning(f"Could not connect timepoint slider handler: {e}")

    # Store widget reference in state for keyboard shortcuts
    state._annotation_widget = annotation_widget

    # Store handler factory for reconnection after scene change
    state._make_update_object_id_handler = make_update_object_id_handler

    return annotation_widget, save_widget, load_widget, clear_widget, bulk_assign_widget, edit_class_color_widget, state


def setup_keyboard_shortcuts(
    state: AnnotationState,
    update_summary_func: Callable | None = None,
):
    """
    Set up keyboard shortcuts for rapid annotation.

    Parameters
    ----------
    state : AnnotationState
        Annotation state with viewer and template
    update_summary_func : callable, optional
        Function to update summary display after annotation changes
    """
    if state.viewer is None or state.template is None:
        return

    shortcuts = state.template.shortcuts
    annotation_widget = getattr(state, "_annotation_widget", None)

    for shortcut, class_name in shortcuts.items():
        # Create closure to capture class_name
        def make_handler(cn):
            def handler(viewer):
                if annotation_widget is None:
                    return

                # Always update the class selector dropdown when shortcut is pressed
                try:
                    annotation_widget.selected_class.value = cn
                except Exception as e:
                    logger.debug(f"Could not update class selector: {e}")

                # If an object is selected, also record the annotation
                if annotation_widget.object_id.value:
                    try:
                        obj_id = int(annotation_widget.object_id.value)
                        timepoint = annotation_widget.timepoint.value
                        # Convert from 0-based napari timepoint to 1-based storage timepoint
                        storage_timepoint = timepoint + 1
                        scene_id_widget = getattr(annotation_widget, "scene_id", None)
                        scene_id_value = scene_id_widget.value if scene_id_widget else state.current_scene_id
                        state.annotation_manager.add_annotation(
                            object_id=obj_id,
                            timepoint=storage_timepoint,
                            label=cn,
                            scene_id=scene_id_value,
                        )
                        print(
                            f"[INFO] Quick annotated {obj_id} at t={storage_timepoint} scene={scene_id_value} as '{cn}'"
                        )
                        # Update summary display
                        if update_summary_func:
                            update_summary_func()
                    except ValueError:
                        pass
                else:
                    print(f"[INFO] Class set to '{cn}' (no object selected)")

            return handler

        try:
            state.viewer.bind_key(shortcut, make_handler(class_name), overwrite=True)
            logger.debug(f"Bound key '{shortcut}' to class '{class_name}'")
        except Exception as e:
            logger.warning(f"Could not bind key '{shortcut}': {e}")


def create_predictions_viewer_widget(
    viewer: Any,  # napari.Viewer
    labels_layer: Any,  # napari.layers.Labels
    predictions_df: Any,  # pandas DataFrame
    state: AnnotationState,
) -> Any:
    """
    Create a widget for viewing predicted cell classes with colors.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    labels_layer : napari.layers.Labels
        Labels layer to color
    predictions_df : DataFrame
        Predictions DataFrame with columns: object_id, timepoint, predicted_class
    state : AnnotationState
        Annotation state for accessing class colors

    Returns
    -------
    widget : Container
        Widget container with predictions controls
    """
    import numpy as np
    from magicgui.widgets import CheckBox, Container, Label, PushButton, Table

    # Store predictions in state for later access
    state._predictions_df = predictions_df

    # Store initial labels_layer on state if not already set (survives scene changes)
    if not hasattr(state, "labels_layer") or state.labels_layer is None:
        state.labels_layer = labels_layer

    def _get_labels_layer():
        """Get current labels layer (survives scene changes via state)."""
        return getattr(state, "labels_layer", labels_layer)

    def _get_current_scene_id():
        """Get current scene_id from state."""
        return getattr(state, "current_scene_id", None) or ""

    # Get unique predicted classes
    pred_classes = predictions_df["predicted_class"].unique().tolist()
    n_predictions = len(predictions_df)

    # Create info label
    info_label = Label(value=f"Loaded {n_predictions} predictions, {len(pred_classes)} classes")

    # Create class distribution label
    class_dist = predictions_df["predicted_class"].value_counts().to_dict()
    dist_parts = [f"{cls}: {count}" for cls, count in sorted(class_dist.items())]
    dist_label = Label(value=f"Classes: {' | '.join(dist_parts)}")

    # Check if scene_id column exists
    has_scene_id = "scene_id" in predictions_df.columns

    # Create predictions table - include scene_id if available
    table_data = {
        "Object ID": predictions_df["object_id"].astype(str).tolist(),
        "Timepoint": predictions_df["timepoint"].astype(str).tolist(),
        "Predicted Class": predictions_df["predicted_class"].tolist(),
        "Confidence": [f"{c:.2f}" for c in predictions_df["confidence"].tolist()],
    }
    if has_scene_id:
        table_data["Scene ID"] = predictions_df["scene_id"].astype(str).tolist()
        # Reorder to put Scene ID first
        table_data = {
            "Scene ID": table_data["Scene ID"],
            "Object ID": table_data["Object ID"],
            "Timepoint": table_data["Timepoint"],
            "Predicted Class": table_data["Predicted Class"],
            "Confidence": table_data["Confidence"],
        }
    pred_table = Table(value=table_data)

    # Configure table with sorting support
    _proxy_model = [None]  # Store proxy model for use in selection handler
    try:
        native = pred_table.native
        from qtpy.QtCore import QSortFilterProxyModel
        from qtpy.QtWidgets import QAbstractItemView, QSizePolicy

        native.setMinimumHeight(150)
        native.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Enable sorting via proxy model
        proxy_model = QSortFilterProxyModel()
        proxy_model.setSourceModel(native.model())
        native.setModel(proxy_model)
        native.setSortingEnabled(True)

        header = native.horizontalHeader()
        if header is not None:
            header.setStretchLastSection(True)
            header.setSectionsClickable(True)
        native.setSelectionMode(QAbstractItemView.ExtendedSelection)
        native.setSelectionBehavior(QAbstractItemView.SelectRows)
        _proxy_model[0] = proxy_model
    except Exception as e:
        logger.debug(f"Could not configure predictions table: {e}")

    # Create checkbox for enabling/disabling prediction coloring
    color_by_prediction_checkbox = CheckBox(value=False, text="Color cells by prediction")

    # Store reference to original colormap
    _original_colormap = [None]
    # Track whether we're showing selected rows only
    _showing_selected_rows = [False]

    def get_class_colors():
        """Get class-to-color mapping from state or defaults."""
        colors = {}

        def hex_to_rgba(hex_color):
            hex_color = hex_color.lstrip("#")
            try:
                r = int(hex_color[0:2], 16) / 255.0
                g = int(hex_color[2:4], 16) / 255.0
                b = int(hex_color[4:6], 16) / 255.0
                return (r, g, b, 1.0)
            except (ValueError, IndexError):
                return None

        # Use colors from state (same as annotation colors)
        state_colors = getattr(state, "_class_colors", {})
        for class_name, hex_color in state_colors.items():
            rgba = hex_to_rgba(hex_color)
            if rgba:
                colors[class_name] = rgba

        # Add default colors for any missing classes
        default_palette = [
            (1.0, 0.0, 0.0, 1.0),  # Red
            (0.0, 1.0, 0.0, 1.0),  # Green
            (0.0, 0.0, 1.0, 1.0),  # Blue
            (1.0, 1.0, 0.0, 1.0),  # Yellow
            (1.0, 0.0, 1.0, 1.0),  # Magenta
            (0.0, 1.0, 1.0, 1.0),  # Cyan
            (1.0, 0.5, 0.0, 1.0),  # Orange
            (0.5, 0.0, 1.0, 1.0),  # Purple
            (0.5, 0.5, 0.5, 1.0),  # Gray
        ]
        for i, cls in enumerate(pred_classes):
            if cls not in colors:
                colors[cls] = default_palette[i % len(default_palette)]

        return colors

    def apply_prediction_colors():
        """Apply prediction-based coloring to the labels layer."""
        from napari.utils.colormaps import DirectLabelColormap

        current_ll = _get_labels_layer()
        if current_ll is None:
            return

        try:
            # Store original colormap if not already stored
            if _original_colormap[0] is None:
                _original_colormap[0] = current_ll.colormap

            # Get current timepoint
            current_t = 0
            if viewer.dims.ndim >= 1:
                current_t = int(viewer.dims.current_step[0])
            # Convert to 1-based storage timepoint
            storage_t = current_t + 1

            # Get class colors
            class_colors = get_class_colors()

            # Build color map for all predictions at current timepoint and scene
            color_map = {}

            # Filter predictions for current timepoint
            filtered = predictions_df[predictions_df["timepoint"] == storage_t]

            # Also filter by scene_id if available
            current_scene = _get_current_scene_id()
            if has_scene_id and current_scene:
                scene_col = predictions_df["scene_id"].astype(str)
                filtered = filtered[scene_col.loc[filtered.index] == str(current_scene)]

            for _, row in filtered.iterrows():
                object_id = int(row["object_id"])
                pred_class = row["predicted_class"]
                color = class_colors.get(pred_class, (1.0, 1.0, 0.0, 1.0))  # Yellow default
                color_map[object_id] = np.array(color, dtype=np.float32)

            # Add default color for unlisted labels
            color_map[None] = np.array([0.5, 0.5, 0.5, 0.3], dtype=np.float32)

            scene_info = f", scene={current_scene}" if has_scene_id and current_scene else ""
            print(f"[DEBUG] Applying prediction colors for {len(color_map) - 1} objects at t={storage_t}{scene_info}")

            # Create DirectLabelColormap
            try:
                direct_cmap = DirectLabelColormap(color_dict=color_map)
                current_ll.colormap = direct_cmap
                print(f"[INFO] Applied prediction coloring for {len(filtered)} cells at t={storage_t}{scene_info}")
            except Exception as cmap_err:
                print(f"[WARN] Could not apply DirectLabelColormap: {cmap_err}")

        except Exception as e:
            print(f"[ERROR] Failed to apply prediction colors: {e}")
            import traceback

            traceback.print_exc()

    def restore_original_colors():
        """Restore the original colormap."""
        try:
            current_ll = _get_labels_layer()
            if _original_colormap[0] is not None and current_ll is not None:
                current_ll.colormap = _original_colormap[0]
                print("[INFO] Restored original colors")
        except Exception as e:
            print(f"[WARN] Could not restore original colormap: {e}")

    def on_checkbox_changed(value):
        """Handle checkbox state change."""
        if value:
            apply_prediction_colors()
        else:
            restore_original_colors()

    color_by_prediction_checkbox.changed.connect(on_checkbox_changed)

    # Update colors when timepoint changes (if checkbox is enabled)
    def on_timepoint_changed(event=None):
        if color_by_prediction_checkbox.value:
            apply_prediction_colors()

    try:
        viewer.dims.events.current_step.connect(on_timepoint_changed)
    except Exception as e:
        logger.debug(f"Could not connect timepoint change handler: {e}")

    def _filter_predictions_to_table(filtered, label_text):
        """Update the predictions table with filtered data."""
        if len(filtered) == 0:
            info_label.value = f"No predictions {label_text}"
            empty_data = {
                "Object ID": [],
                "Timepoint": [],
                "Predicted Class": [],
                "Confidence": [],
            }
            if has_scene_id:
                empty_data = {"Scene ID": [], **empty_data}
            pred_table.value = empty_data
        else:
            info_label.value = f"{len(filtered)} predictions {label_text}"
            new_data = {
                "Object ID": filtered["object_id"].astype(str).tolist(),
                "Timepoint": filtered["timepoint"].astype(str).tolist(),
                "Predicted Class": filtered["predicted_class"].tolist(),
                "Confidence": [f"{c:.2f}" for c in filtered["confidence"].tolist()],
            }
            if has_scene_id:
                new_data = {"Scene ID": filtered["scene_id"].astype(str).tolist(), **new_data}
            pred_table.value = new_data

    # Create button to show all predictions at current timepoint
    show_current_btn = PushButton(text="Show Current Timepoint")

    def show_current_timepoint():
        """Filter table to show only predictions at current timepoint."""
        current_t = 0
        if viewer.dims.ndim >= 1:
            current_t = int(viewer.dims.current_step[0])
        storage_t = current_t + 1

        filtered = predictions_df[predictions_df["timepoint"] == storage_t]
        _filter_predictions_to_table(filtered, f"at t={storage_t}")

    show_current_btn.changed.connect(show_current_timepoint)

    # Create button to show all predictions at current scene
    show_current_scene_btn = PushButton(text="Show Current Scene")

    def show_current_scene():
        """Filter table to show only predictions at current scene."""
        current_scene = _get_current_scene_id()
        if not has_scene_id or not current_scene:
            info_label.value = "No scene_id column in predictions or no scene loaded"
            return

        scene_col = predictions_df["scene_id"].astype(str)
        filtered = predictions_df[scene_col == str(current_scene)]
        _filter_predictions_to_table(filtered, f"for scene={current_scene}")

    show_current_scene_btn.changed.connect(show_current_scene)

    def highlight_selected_predictions(selected_object_ids, class_labels):
        """Highlight only selected predictions with class-specific colors.

        Non-selected objects are made semi-transparent gray.
        """
        import numpy as np
        from napari.utils.colormaps import DirectLabelColormap

        current_ll = _get_labels_layer()
        if current_ll is None or not selected_object_ids:
            return

        try:
            # Store original colormap if not already stored
            if _original_colormap[0] is None:
                _original_colormap[0] = current_ll.colormap

            # Get class colors
            class_colors = get_class_colors()

            # Build color map for selected objects only
            color_map = {}
            for obj_id, class_label in zip(selected_object_ids, class_labels):
                color = class_colors.get(class_label, (1.0, 1.0, 0.0, 1.0))  # Yellow default
                color_map[obj_id] = np.array(color, dtype=np.float32)

            # Non-selected objects get semi-transparent gray
            color_map[None] = np.array([0.5, 0.5, 0.5, 0.3], dtype=np.float32)

            # Apply the colormap
            try:
                direct_cmap = DirectLabelColormap(color_dict=color_map)
                current_ll.colormap = direct_cmap
                _showing_selected_rows[0] = True
                print(f"[INFO] Highlighting {len(selected_object_ids)} selected predictions")
            except Exception as cmap_err:
                print(f"[WARN] Could not apply DirectLabelColormap: {cmap_err}")

            # Set first selected as active
            if selected_object_ids:
                current_ll.selected_label = selected_object_ids[0]

        except Exception as e:
            print(f"[WARN] Could not highlight selected predictions: {e}")
            import traceback

            traceback.print_exc()

    # Handle table row click to navigate to cell and highlight selected
    def on_table_selection_changed():
        """Navigate to selected prediction and highlight only selected objects."""
        try:
            native = pred_table.native
            selection_model = native.selectionModel()
            if selection_model is None:
                return

            # Get unique rows from all selected indexes (more reliable method)
            all_selected = selection_model.selectedIndexes()
            if all_selected:
                selected_rows = sorted({idx.row() for idx in all_selected})
            else:
                # No selection - if we were showing selected rows, restore based on checkbox state
                if _showing_selected_rows[0]:
                    _showing_selected_rows[0] = False
                    if color_by_prediction_checkbox.value:
                        apply_prediction_colors()
                    else:
                        restore_original_colors()
                return

            # Read data from the view model (respects sort order via proxy model)
            # When sorting is active, visual row indices differ from source data indices
            model = native.model()

            # Find column indices by header name
            col_count = model.columnCount()
            col_names = {}
            for c in range(col_count):
                name = model.headerData(c, 1, 0)  # Qt.Horizontal=1, Qt.DisplayRole=0
                if name is not None:
                    col_names[str(name)] = c

            obj_col = col_names.get("Object ID")
            tp_col = col_names.get("Timepoint")
            cls_col = col_names.get("Predicted Class")

            if obj_col is None or tp_col is None or cls_col is None:
                # Fallback: assume standard column order
                obj_col, tp_col, cls_col = 0, 1, col_count - 2

            # Collect all selected objects
            selected_object_ids = []
            selected_class_labels = []
            first_timepoint = None

            for row_idx in selected_rows:
                try:
                    object_id = int(model.data(model.index(row_idx, obj_col)))
                    timepoint = int(model.data(model.index(row_idx, tp_col)))
                    pred_class = str(model.data(model.index(row_idx, cls_col)))

                    selected_object_ids.append(object_id)
                    selected_class_labels.append(pred_class)

                    if first_timepoint is None:
                        first_timepoint = timepoint
                except (ValueError, TypeError, IndexError):
                    continue

            if not selected_object_ids:
                return

            print(f"[INFO] Predictions: {len(selected_object_ids)} selected")

            # Navigate to first selected timepoint (convert 1-based to 0-based)
            if first_timepoint is not None and viewer.dims.ndim >= 1:
                viewer_t = first_timepoint - 1
                viewer.dims.set_current_step(axis=0, value=viewer_t)

            # Navigate to Z plane of the selected object
            if selected_object_ids:
                try:
                    data = _get_labels_layer().data
                    viewer_t_z = first_timepoint - 1 if first_timepoint is not None else 0
                    if data.ndim == 4:
                        vol = data[viewer_t_z]
                    else:
                        vol = data
                    if hasattr(vol, "compute"):
                        vol = vol.compute()
                    mask = vol == selected_object_ids[0]
                    if mask.any():
                        from scipy import ndimage

                        z_center = ndimage.center_of_mass(mask)[0]
                        viewer.dims.set_current_step(axis=1, value=int(round(z_center)))
                except Exception:
                    pass  # Z navigation is best-effort

            # Highlight only selected objects with class colors
            highlight_selected_predictions(selected_object_ids, selected_class_labels)

        except Exception as e:
            print(f"[ERROR] Failed to handle prediction selection: {e}")
            import traceback

            traceback.print_exc()

    # Store the selection handler in state so it can be connected after widget is docked
    # This mirrors how the annotation summary table works - connection happens in create_full_annotation_interface
    state._predictions_selection_handler = on_table_selection_changed
    state._predictions_table = pred_table

    def _on_predictions_scene_changed():
        """Reset prediction coloring state after scene change."""
        _original_colormap[0] = None
        _showing_selected_rows[0] = False
        if color_by_prediction_checkbox.value:
            apply_prediction_colors()

    state._on_predictions_scene_changed = _on_predictions_scene_changed

    # Create button to clear selection and restore colors
    clear_selection_btn = PushButton(text="Clear Selection")

    def clear_selection():
        """Clear table selection and restore colors based on checkbox state."""
        try:
            native = pred_table.native
            native.clearSelection()
            _showing_selected_rows[0] = False
            if color_by_prediction_checkbox.value:
                apply_prediction_colors()
            else:
                restore_original_colors()
            print("[INFO] Cleared selection")
        except Exception as e:
            print(f"[WARN] Could not clear selection: {e}")

    clear_selection_btn.changed.connect(clear_selection)

    # Build container
    container = Container(
        widgets=[
            info_label,
            dist_label,
            color_by_prediction_checkbox,
            show_current_btn,
            show_current_scene_btn,
            clear_selection_btn,
            pred_table,
        ],
        layout="vertical",
    )  # type: ignore[type-var]

    # Configure container size
    try:
        from qtpy.QtWidgets import QSizePolicy

        container.native.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    except Exception:
        pass

    return container


def create_full_annotation_interface(
    viewer: Any,  # napari.Viewer
    labels_layer: Any,  # napari.layers.Labels
    template: Any | None = None,  # AnnotationTemplate
    save_path: str | Path | None = None,
    features_df: Any | None = None,  # pandas DataFrame
    on_annotation_change: Callable | None = None,
    visualization_state: Any | None = None,  # VisualizationState for position tracking
    predictions_df: Any | None = None,  # pandas DataFrame with predictions
) -> tuple[Any, AnnotationState]:
    """
    Create complete annotation interface with viewer integration.

    Parameters
    ----------
    viewer : napari.Viewer
        Napari viewer instance
    labels_layer : napari.layers.Labels
        Labels layer for annotation
    template : AnnotationTemplate, optional
        Annotation template
    save_path : Path, optional
        Path for saving annotations
    features_df : DataFrame, optional
        Features DataFrame for training
    on_annotation_change : callable, optional
        Callback for annotation changes
    visualization_state : VisualizationState, optional
        Visualization state for tracking current position (scene_id)
    predictions_df : DataFrame, optional
        Predictions DataFrame with columns: object_id, timepoint, predicted_class
        Used for viewing predicted cell classes with class-specific colors

    Returns
    -------
    widget : magicgui widget
        Annotation widget
    state : AnnotationState
        Annotation state manager
    """
    from bfs2.classification.annotations import AnnotationTemplate

    # Use default template if needed
    if template is None:
        template = AnnotationTemplate()

    # Convert save_path to Path
    save_path_obj = Path(save_path) if save_path else None

    # Create widgets first (without summary update function - we'll add it after)
    annotation_widget, save_widget, load_widget, clear_widget, bulk_assign_widget, edit_class_color_widget, state = (
        create_annotation_widgets(
            viewer=viewer,
            labels_layer=labels_layer,
            template=template,
            save_path=save_path_obj,
            on_annotation_change=on_annotation_change,
            update_summary_func=None,  # Will be set below
        )
    )

    # Mutable reference to labels_layer so closures survive scene changes
    _labels_layer_ref = [labels_layer]

    # Store visualization_state reference for position tracking
    state._visualization_state = visualization_state

    # Now create summary widget with the actual state
    summary_widget, _ = create_annotation_summary_widget(state, template)

    # Set up scene_id field update when scene changes in visualization state
    if visualization_state is not None:
        # Track last loaded scene to avoid redundant LUT reloads
        _last_loaded_scene = [None]

        def update_scene_id_field():
            """Update scene_id field from visualization state and load LUT."""
            try:
                current_scene = getattr(visualization_state, "current_scene_id", "")
                if hasattr(annotation_widget, "scene_id"):
                    annotation_widget.scene_id.value = current_scene
                state.current_scene_id = current_scene

                # Load object_id_to_track_id LUT if scene changed
                if current_scene and current_scene != _last_loaded_scene[0]:
                    mask_dir = getattr(visualization_state, "mask_dir", None)
                    if mask_dir:
                        load_object_id_track_id_lut(Path(mask_dir), current_scene, state)
                        _last_loaded_scene[0] = current_scene
            except Exception as e:
                logger.debug(f"Could not update scene_id field or load LUT: {e}")

        # Initial scene_id update and LUT load
        update_scene_id_field()

        # Connect to viewer layer events to detect scene changes
        # The scene_id is updated after loading, so we can check on label selection
        for widget in annotation_widget:
            if hasattr(widget, "name") and widget.name == "object_id":
                # Found the object_id widget - scene updates are handled via state
                break

        # Store update function reference for later use
        state._update_scene_id = update_scene_id_field
    else:
        state._update_scene_id = None

    # Create update function that uses the real state and widgets
    def update_summary_with_state():
        """Update the summary display with current annotations from actual state."""
        if state.annotation_manager is None:
            return

        # Get all annotations
        all_annotations = state.annotation_manager.get_all_annotations()
        n_total = len(all_annotations)

        # Build table data
        scene_ids = []
        object_ids = []
        track_ids = []
        timepoints = []
        classes = []

        for ann in all_annotations:
            scene_ids.append(str(ann.get("scene_id", "")))
            object_ids.append(str(ann.get("object_id", "")))
            # Track ID may be None/missing in older annotations
            track_id = ann.get("track_id")
            track_ids.append(str(track_id) if track_id is not None else "")
            timepoints.append(str(ann.get("timepoint", "")))
            classes.append(ann.get("label", ""))

        # Update table - get reference from container
        try:
            annotations_table = summary_widget[2]  # Table is 3rd widget
            annotations_table.value = {
                "Scene ID": scene_ids,
                "Object ID": object_ids,
                "Track ID": track_ids,
                "Timepoint": timepoints,
                "Training Class": classes,
            }
        except Exception as e:
            logger.debug(f"Could not update table: {e}")

        # Get class distribution
        class_dist = state.annotation_manager.get_class_distribution()

        # Format totals string
        if class_dist:
            totals_parts = [f"{cls}: {count}" for cls, count in sorted(class_dist.items())]
            totals_str = " | ".join(totals_parts)
        else:
            totals_str = "(none)"

        # Update labels - get references from container
        try:
            count_label = summary_widget[0]  # Count is 1st widget
            totals_label = summary_widget[1]  # Totals is 2nd widget
            totals_label.value = f"Class Totals: {totals_str}"
            count_label.value = f"Total annotations: {n_total}"
        except Exception as e:
            logger.debug(f"Could not update labels: {e}")

    # Store the update function for use by other widgets
    summary_widget._update_summary = update_summary_with_state
    state._update_summary = update_summary_with_state

    # Now connect widgets to call update_summary after their actions
    # Monkey-patch the annotation_widget's call to include summary update
    original_annotation_call = annotation_widget.__call__

    def annotation_with_summary(*args, **kwargs):
        result = original_annotation_call(*args, **kwargs)
        update_summary_with_state()
        return result

    annotation_widget.__call__ = annotation_with_summary

    # Monkey-patch load_widget to update summary after loading
    original_load_call = load_widget.__call__

    def load_with_summary(*args, **kwargs):
        result = original_load_call(*args, **kwargs)
        update_summary_with_state()
        return result

    load_widget.__call__ = load_with_summary

    # Monkey-patch clear_widget to update summary after clearing
    original_clear_call = clear_widget.__call__

    def clear_with_summary(*args, **kwargs):
        result = original_clear_call(*args, **kwargs)
        update_summary_with_state()
        return result

    clear_widget.__call__ = clear_with_summary

    # Store features if provided
    state.features_df = features_df

    # Setup keyboard shortcuts with the summary update function
    setup_keyboard_shortcuts(state, update_summary_func=update_summary_with_state)

    # Setup table click handler to navigate to selected annotation
    def navigate_to_annotation(row: int):
        """Navigate viewer to annotation at the given row index."""
        print(f"[DEBUG] navigate_to_annotation called with row={row}")
        try:
            annotations_table = summary_widget[2]  # Table is 3rd widget

            # Get the annotation data from that row
            table_data = annotations_table.value
            print(f"[DEBUG] Table data keys: {table_data.keys() if table_data else 'None'}")
            if not table_data or row < 0:
                print(f"[DEBUG] Early return: table_data={bool(table_data)}, row={row}")
                return

            scene_ids = table_data.get("Scene ID", [])
            object_ids = table_data.get("Object ID", [])
            timepoints = table_data.get("Timepoint", [])

            print(
                f"[DEBUG] Data lengths: scene_ids={len(scene_ids)}, object_ids={len(object_ids)}, timepoints={len(timepoints)}"
            )

            if row >= len(object_ids):
                print(f"[DEBUG] Row {row} >= len(object_ids) {len(object_ids)}, returning")
                return

            selected_scene_id = scene_ids[row] if row < len(scene_ids) else ""
            selected_object_id = object_ids[row]
            selected_timepoint = timepoints[row]

            print(
                f"[INFO] Navigating to annotation: scene_id={selected_scene_id}, object={selected_object_id}, t={selected_timepoint}"
            )

            # Update the annotation widget fields - Object ID
            try:
                annotation_widget.object_id.value = str(selected_object_id)
                print(f"[DEBUG] Set annotation_widget.object_id.value = {selected_object_id}")
            except Exception as e:
                print(f"[ERROR] Failed to set object_id: {e}")

            # Update timepoint field (convert 1-based storage to 0-based viewer)
            try:
                viewer_timepoint = int(selected_timepoint) - 1
                annotation_widget.timepoint.value = viewer_timepoint
                print(
                    f"[DEBUG] Set annotation_widget.timepoint.value = {viewer_timepoint} (storage t={selected_timepoint})"
                )
            except (ValueError, TypeError) as e:
                print(f"[ERROR] Failed to set timepoint field: {e}")

            # Update scene_id field
            try:
                if hasattr(annotation_widget, "scene_id"):
                    annotation_widget.scene_id.value = str(selected_scene_id)
                    print(f"[DEBUG] Set annotation_widget.scene_id.value = {selected_scene_id}")
            except (AttributeError, TypeError) as e:
                print(f"[ERROR] Failed to set scene_id field: {e}")

            # Update the timepoint slider in napari viewer using set_current_step
            # Convert 1-based storage timepoint to 0-based viewer timepoint
            try:
                viewer_t = int(selected_timepoint) - 1
                print(f"[DEBUG] viewer.dims.ndim = {viewer.dims.ndim}")
                print(f"[DEBUG] viewer.dims.current_step before = {viewer.dims.current_step}")
                if viewer.dims.ndim >= 1:
                    # Use set_current_step for the time axis (axis 0)
                    viewer.dims.set_current_step(axis=0, value=viewer_t)
                    print(f"[INFO] Set timepoint slider to {viewer_t} (storage t={selected_timepoint})")
                    print(f"[DEBUG] viewer.dims.current_step after = {viewer.dims.current_step}")
            except (ValueError, TypeError) as e:
                print(f"[ERROR] Could not update timepoint slider: {e}")
                import traceback

                traceback.print_exc()

            # Set selected label on labels layer to highlight the object
            try:
                object_id_int = int(selected_object_id)
                _ll = _labels_layer_ref[0]
                print(f"[DEBUG] labels_layer = {_ll}, type = {type(_ll)}")
                if _ll is not None:
                    print(f"[DEBUG] labels_layer.selected_label before = {_ll.selected_label}")
                    _ll.selected_label = object_id_int
                    print(f"[INFO] Set labels_layer.selected_label = {object_id_int}")
                    print(f"[DEBUG] labels_layer.selected_label after = {_ll.selected_label}")
            except (ValueError, TypeError) as e:
                print(f"[ERROR] Could not set selected label: {e}")
                import traceback

                traceback.print_exc()

        except Exception as e:
            print(f"[ERROR] Error navigating to annotation: {e}")
            import traceback

            traceback.print_exc()

    # ========================================================================
    # BIDIRECTIONAL SYNC: Table <-> Canvas
    # ========================================================================
    # Track whether we're currently syncing to avoid infinite loops
    _syncing = [False]  # Use list for mutability in closures

    try:
        annotations_table = summary_widget[2]
        native_table = annotations_table.native
        print(f"[DEBUG] native_table type: {type(native_table)}")
        print(f"[DEBUG] native_table class name: {native_table.__class__.__name__}")

        # Store references in state
        state._annotations_table_native = native_table
        state._annotations_table = annotations_table
        state._syncing = _syncing

        # --------------------------------------------------------------------
        # SYNC 1: Table Row Selection -> Canvas (labels_layer.selected_label)
        # Supports multi-row selection with class-based coloring
        # --------------------------------------------------------------------
        # Store original colormap for restoration
        _original_colormap = [None]  # Use list for mutability in closure

        # Define class colors for visualization (uses state colors set by edit widget)
        def get_class_colors():
            """Get class-to-color mapping from state (editable) or template fallback."""
            colors = {}

            # Helper to convert hex to RGBA
            def hex_to_rgba(hex_color):
                hex_color = hex_color.lstrip("#")
                try:
                    r = int(hex_color[0:2], 16) / 255.0
                    g = int(hex_color[2:4], 16) / 255.0
                    b = int(hex_color[4:6], 16) / 255.0
                    return (r, g, b, 1.0)
                except (ValueError, IndexError):
                    return None

            # Priority 1: Use colors from state (set by edit_class_color_widget)
            state_colors = getattr(state, "_class_colors", {})
            for class_name, hex_color in state_colors.items():
                rgba = hex_to_rgba(hex_color)
                if rgba:
                    colors[class_name] = rgba

            # Priority 2: Template colors (for any classes not in state)
            if template is not None and hasattr(template, "classes"):
                for cls in template.classes:
                    if cls.name not in colors:
                        hex_color = getattr(cls, "color", "#808080")
                        rgba = hex_to_rgba(hex_color)
                        if rgba:
                            colors[cls.name] = rgba

            # Priority 3: Default fallback colors
            default_colors = {
                "interphase": (0.5, 0.5, 0.5, 1.0),
                "prophase": (1.0, 0.84, 0.0, 1.0),
                "prometaphase": (1.0, 0.65, 0.0, 1.0),
                "metaphase": (1.0, 0.27, 0.0, 1.0),
                "anaphase": (1.0, 0.0, 0.0, 1.0),
                "telophase": (0.86, 0.08, 0.24, 1.0),
                "cytokinesis": (0.55, 0.0, 0.0, 1.0),
                "apoptosis": (0.29, 0.0, 0.51, 1.0),
                "apoptotic": (0.29, 0.0, 0.51, 1.0),
                "artifact": (0.0, 0.0, 0.0, 1.0),
            }
            for cls, color in default_colors.items():
                if cls not in colors:
                    colors[cls] = color
            return colors

        def highlight_selected_objects(selected_object_ids, class_labels):
            """Highlight multiple objects with class-specific colors on labels layer.

            Uses napari's direct colormap (color dict) to set per-label colors.
            The color dict maps label values to RGBA colors.
            """
            import numpy as np
            from napari.utils.colormaps import DirectLabelColormap

            _ll = _labels_layer_ref[0]
            if _ll is None or not selected_object_ids:
                return

            try:
                # Get class colors
                class_colors = get_class_colors()

                # Build a custom color mapping for selected objects
                # Map label_id -> color based on class
                color_map = {}
                for obj_id, class_label in zip(selected_object_ids, class_labels):
                    color = class_colors.get(class_label, (1.0, 1.0, 0.0, 1.0))  # Yellow default
                    # Ensure it's a numpy array for napari
                    color_map[obj_id] = np.array(color, dtype=np.float32)

                # Add default color for unlisted labels (key=None)
                # This prevents the warning about missing keys being transparent
                # Use a semi-transparent gray for non-selected objects
                color_map[None] = np.array([0.5, 0.5, 0.5, 0.3], dtype=np.float32)

                print(f"[DEBUG] Color map for {len(selected_object_ids)} objects (+ default)")

                # Store original colormap if not already stored
                if _original_colormap[0] is None:
                    _original_colormap[0] = _ll.colormap

                # Create a DirectLabelColormap with the custom colors
                # This maps specific label IDs to specific colors
                try:
                    # Try using DirectLabelColormap (napari >= 0.4.18)
                    direct_cmap = DirectLabelColormap(color_dict=color_map)
                    _ll.colormap = direct_cmap
                    print(f"[DEBUG] Applied DirectLabelColormap with {len(color_map) - 1} colors + default")
                except Exception as cmap_err:
                    print(f"[DEBUG] DirectLabelColormap failed: {cmap_err}")
                    # Fallback: try setting color property directly
                    # In newer napari, this should work with a dict
                    try:
                        _ll.color = color_map
                        print("[DEBUG] Applied color dict directly")
                    except Exception as color_err:
                        print(f"[DEBUG] Direct color dict failed: {color_err}")

                # Set first selected as the "active" one
                _ll.selected_label = selected_object_ids[0]

                # Force refresh of the labels layer to ensure colormap is applied
                try:
                    _ll.refresh()
                    print("[DEBUG] Forced labels_layer.refresh()")
                except Exception as refresh_err:
                    print(f"[DEBUG] labels_layer.refresh() failed: {refresh_err}")

                print(f"[INFO] Highlighted {len(selected_object_ids)} objects with class colors")
                print(
                    f"[DEBUG] Color map sample: {[(k, list(v) if hasattr(v, '__iter__') else v) for k, v in list(color_map.items())[:3]]}"
                )

            except Exception as e:
                print(f"[WARN] Could not highlight objects with colors: {e}")
                import traceback

                traceback.print_exc()
                # Fallback: just select first object
                if selected_object_ids:
                    _labels_layer_ref[0].selected_label = selected_object_ids[0]

        def sync_canvas_to_table_selection():
            """When user clicks rows in the table, update the canvas selection."""
            print(f"[DEBUG] sync_canvas_to_table_selection called, _syncing[0]={_syncing[0]}")
            if _syncing[0]:
                print("[DEBUG] Returning early due to _syncing flag")
                return  # Prevent recursion

            selection_model = native_table.selectionModel()
            if selection_model is None:
                print("[DEBUG] selection_model is None")
                return

            selected_indexes = selection_model.selectedRows()
            print(f"[DEBUG] selected_indexes count: {len(selected_indexes)}")
            if not selected_indexes:
                print("[DEBUG] No rows selected")
                return

            # Get all selected row indices
            selected_rows = [idx.row() for idx in selected_indexes]

            # Get data directly from annotation_manager (most reliable source)
            all_annotations = state.annotation_manager.get_all_annotations()
            if not all_annotations:
                return

            # Collect all selected objects
            selected_object_ids = []
            selected_class_labels = []
            first_timepoint = None
            first_scene_id = None

            for row_idx in selected_rows:
                if row_idx >= len(all_annotations):
                    continue
                ann = all_annotations[row_idx]
                try:
                    obj_id = int(ann.get("object_id", ann.get("track_id", 0)))
                    timepoint = int(ann.get("timepoint", 0))
                    scene_id = str(ann.get("scene_id", ""))
                    class_label = ann.get("label", "")

                    selected_object_ids.append(obj_id)
                    selected_class_labels.append(class_label)

                    # Track first selection for navigation
                    if first_timepoint is None:
                        first_timepoint = timepoint
                        first_scene_id = scene_id
                except (ValueError, TypeError):
                    continue

            if not selected_object_ids:
                return

            print(f"[INFO] Table selection: {len(selected_object_ids)} objects selected")

            _syncing[0] = True
            try:
                # Update annotation widget fields with first selection
                annotation_widget.object_id.value = str(selected_object_ids[0])
                # Convert 1-based storage timepoint to 0-based viewer timepoint
                # Ensure non-negative (handle both 0-based and 1-based storage)
                if first_timepoint is not None:
                    viewer_timepoint = max(0, first_timepoint - 1)
                    annotation_widget.timepoint.value = viewer_timepoint

                # Update scene_id field if available
                if first_scene_id and hasattr(annotation_widget, "scene_id"):
                    annotation_widget.scene_id.value = first_scene_id

                # Update timepoint slider in napari viewer (navigate to first selected)
                # Convert 1-based storage timepoint to 0-based viewer timepoint
                # Ensure non-negative
                if first_timepoint is not None and viewer.dims.ndim >= 1:
                    viewer_t = max(0, first_timepoint - 1)
                    viewer.dims.set_current_step(axis=0, value=viewer_t)

                # Highlight all selected objects with class-specific colors
                highlight_selected_objects(selected_object_ids, selected_class_labels)

                # Update class dropdown if first annotation exists
                if selected_class_labels:
                    annotation_widget.selected_class.value = selected_class_labels[0]

            finally:
                _syncing[0] = False

        # Connect to itemSelectionChanged signal (fires when row selection changes)
        if hasattr(native_table, "itemSelectionChanged"):
            native_table.itemSelectionChanged.connect(sync_canvas_to_table_selection)
            print("[INFO] Connected table itemSelectionChanged handler (multi-select enabled)")
        else:
            print("[WARN] native_table does not have itemSelectionChanged signal")

        # --------------------------------------------------------------------
        # SYNC 2: Canvas Selection (labels_layer.selected_label) -> Table Row
        # Factory to create handlers for each labels layer (supports C0, C1, etc.)
        # --------------------------------------------------------------------
        def make_sync_table_to_canvas_handler(layer):
            """Create a sync handler for a specific labels layer."""

            def sync_table_to_canvas_selection(event=None):
                """When user selects a label on canvas (e.g., picker tool), highlight table row and apply class color."""
                layer_name = getattr(layer, "name", "unknown")
                print(
                    f"[DEBUG] sync_table_to_canvas_selection called for layer {layer_name}, _syncing[0]={_syncing[0]}"
                )
                if _syncing[0]:
                    print("[DEBUG] Returning early due to _syncing flag")
                    return  # Prevent recursion

                # Get selected label from the layer itself (napari events don't have .value)
                selected_id = layer.selected_label
                print(f"[DEBUG] sync_table_to_canvas ({layer_name}): selected_id={selected_id}")
                if selected_id is None or selected_id <= 0:
                    # Background selected - optionally clear table selection
                    print(f"[DEBUG] Background selected (id <= 0) on {layer_name}, clearing table selection")
                    native_table.clearSelection()
                    return

                # Get current timepoint (0-based from viewer)
                viewer_t = 0
                if viewer.dims.ndim >= 1:
                    viewer_t = int(viewer.dims.current_step[0])
                # Convert to 1-based storage timepoint
                storage_t = viewer_t + 1

                # Get data directly from annotation_manager (most reliable source)
                all_annotations = state.annotation_manager.get_all_annotations()
                if not all_annotations:
                    return

                _syncing[0] = True
                try:
                    # Look for matching row (object_id AND timepoint)
                    for row_idx, ann in enumerate(all_annotations):
                        obj_id = ann.get("object_id", ann.get("track_id"))
                        t = ann.get("timepoint")
                        if obj_id == selected_id and t == storage_t:
                            print(
                                f"[INFO] Canvas selection ({layer_name}): highlighting table row {row_idx} (object={selected_id}, storage_t={storage_t})"
                            )
                            native_table.selectRow(row_idx)
                            # Scroll to make visible
                            model = native_table.model()
                            if model is not None:
                                native_table.scrollTo(model.index(row_idx, 0))
                            # Apply class color to the selected object
                            class_label = ann.get("label", "")
                            if class_label:
                                highlight_selected_objects([selected_id], [class_label])
                            return

                    # No exact match found - try matching just object_id (any timepoint)
                    for row_idx, ann in enumerate(all_annotations):
                        obj_id = ann.get("object_id", ann.get("track_id"))
                        if obj_id == selected_id:
                            print(
                                f"[INFO] Canvas selection ({layer_name}): highlighting table row {row_idx} (object={selected_id}, any timepoint)"
                            )
                            native_table.selectRow(row_idx)
                            model = native_table.model()
                            if model is not None:
                                native_table.scrollTo(model.index(row_idx, 0))
                            # Apply class color to the selected object
                            class_label = ann.get("label", "")
                            if class_label:
                                highlight_selected_objects([selected_id], [class_label])
                            return

                    # No match - this object is not annotated yet
                    native_table.clearSelection()

                finally:
                    _syncing[0] = False

            return sync_table_to_canvas_selection

        # Connect to ALL labels layers in the viewer (supports C0, C1, etc.)
        import napari

        sync_connected_layers = []
        for layer in viewer.layers:
            if isinstance(layer, napari.layers.Labels):
                try:
                    handler = make_sync_table_to_canvas_handler(layer)
                    layer.events.selected_label.connect(handler)
                    sync_connected_layers.append(layer.name)
                except Exception as e:
                    print(f"[WARN] Could not connect sync handler for {layer.name}: {e}")

        if sync_connected_layers:
            print(
                f"[INFO] Connected canvas->table sync handlers for {len(sync_connected_layers)} layers: {sync_connected_layers}"
            )
        else:
            # Fallback: connect to the passed-in labels_layer
            _ll = _labels_layer_ref[0]
            handler = make_sync_table_to_canvas_handler(_ll)
            _ll.events.selected_label.connect(handler)
            print(f"[INFO] Connected canvas->table sync handler (fallback) for: {_ll.name}")

        # Store handler factory for reconnection after scene change
        state._make_sync_table_to_canvas_handler = make_sync_table_to_canvas_handler

    except Exception as e:
        print(f"[ERROR] Could not set up bidirectional sync: {e}")
        import traceback

        traceback.print_exc()

    # Register reconnection callback for scene changes
    if visualization_state is not None:

        def _on_scene_loaded(scene_id: str):
            """Reconnect annotation handlers after scene change."""
            import napari as _napari

            # Update labels_layer reference to first new labels layer
            for layer in viewer.layers:
                if isinstance(layer, _napari.layers.Labels):
                    _labels_layer_ref[0] = layer
                    state.labels_layer = layer
                    _original_colormap[0] = None
                    break

            # Reconnect selected_label handlers to ALL labels layers
            _handler_factory = getattr(state, "_make_update_object_id_handler", None)
            _sync_factory = getattr(state, "_make_sync_table_to_canvas_handler", None)
            for layer in viewer.layers:
                if isinstance(layer, _napari.layers.Labels):
                    if _handler_factory is not None:
                        handler = _handler_factory(layer)
                        layer.events.selected_label.connect(handler)
                    if _sync_factory is not None:
                        sync_handler = _sync_factory(layer)
                        layer.events.selected_label.connect(sync_handler)

            # Update scene_id and LUT
            if state._update_scene_id is not None:
                state._update_scene_id()

            # Re-apply prediction colors for the new scene
            _pred_scene_cb = getattr(state, "_on_predictions_scene_changed", None)
            if _pred_scene_cb is not None:
                _pred_scene_cb()

            print(f"[INFO] Reconnected annotation handlers after scene change to {scene_id}")

        visualization_state.on_scene_loaded_callbacks.append(_on_scene_loaded)

    # Note: show_selected_label is enabled when an object is clicked/selected
    # (handled in _update_object_id_on_select) to keep all masks visible on startup

    # Add widgets to viewer as separate dock widgets (following working example pattern)
    # Re-enable floating/movable on each dock widget so users can detach
    # and reposition panels away from the visualization viewport.
    def _add_floatable(widget, **kwargs):
        dw = viewer.window.add_dock_widget(widget, **kwargs)
        try:
            from qtpy.QtWidgets import QDockWidget

            dw.setFeatures(
                QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetClosable
            )
        except Exception:
            pass
        return dw

    _add_floatable(annotation_widget, area="right", name="Annotations")
    _add_floatable(summary_widget, area="right", name="Annotation Summary")
    _add_floatable(bulk_assign_widget, area="right", name="Bulk Assign")
    _add_floatable(edit_class_color_widget, area="right", name="Edit Class Colors")
    _add_floatable(save_widget, area="right", name="Save Annotations")
    _add_floatable(load_widget, area="right", name="Load Annotations")
    _add_floatable(clear_widget, area="right", name="Clear Annotation")

    # Create predictions viewer widget if predictions_df is provided
    if predictions_df is not None:
        predictions_widget = create_predictions_viewer_widget(
            viewer=viewer,
            labels_layer=_labels_layer_ref[0],
            predictions_df=predictions_df,
            state=state,
        )
        _add_floatable(predictions_widget, area="right", name="View Predictions")
        print(f"[INFO] Added predictions viewer with {len(predictions_df)} predictions")

        # Connect predictions table selection handler AFTER widget is added to dock
        try:
            # predictions_widget is a Container - table is at index 6
            # (info, dist, checkbox, show_timepoint, show_scene, clear, table)
            pred_table = predictions_widget[6]
            native_pred_table = pred_table.native
            state._predictions_table_native = native_pred_table

            # Get the handler function from state (set by create_predictions_viewer_widget)
            on_table_selection_changed = getattr(state, "_predictions_selection_handler", None)
            if on_table_selection_changed is not None:
                if hasattr(native_pred_table, "itemSelectionChanged"):
                    native_pred_table.itemSelectionChanged.connect(on_table_selection_changed)
        except Exception as e:
            print(f"[WARN] Could not connect predictions table selection: {e}")

    print(f"[INFO] Created annotation interface with {len(template.classes)} classes")
    print(f"[INFO] Keyboard shortcuts: {template.shortcuts}")
    print(f"[INFO] Default class for bulk annotation: '{template.class_names[0]}'")
    print("[INFO] Class colors can be edited in 'Edit Class Colors' panel")
    print("[TIP] To select objects: Press 'P' for picker tool, then click on a cell")
    print("[TIP] Or click a row in the Annotation Summary table to navigate to that cell")

    logger.info("Created annotation interface")

    return annotation_widget, state


def export_annotated_features(
    state: AnnotationState,
    output_path: str | Path | None = None,
) -> Any:  # pandas DataFrame
    """
    Export features with annotations for classifier training.

    Parameters
    ----------
    state : AnnotationState
        Annotation state with manager and features
    output_path : Path, optional
        Output CSV path

    Returns
    -------
    df : DataFrame
        Features with annotation column
    """
    if state.features_df is None:
        raise ValueError("No features DataFrame available")

    if state.annotation_manager is None:
        raise ValueError("No annotation manager available")

    df = state.annotation_manager.merge_with_features(state.features_df)

    if output_path:
        df.to_csv(output_path, index=False)
        logger.info(f"Exported annotated features to {output_path}")

    return df
