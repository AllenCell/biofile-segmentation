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
from magicgui.widgets import Container, Label, PushButton, TextEdit

if TYPE_CHECKING:
    import napari

logger = logging.getLogger(__name__)


class AnnotationState:
    """
    State manager for annotation widget.

    Tracks current annotation session state including selected object,
    current timepoint, and annotation manager.
    """

    def __init__(self):
        self.viewer: napari.Viewer | None = None
        self.labels_layer: Any = None  # napari.layers.Labels
        self.annotation_manager: Any = None  # AnnotationManager
        self.current_track_id: int | None = None
        self.current_timepoint: int = 0
        self.annotation_callback: Callable | None = None
        self.features_df: Any = None  # pandas DataFrame
        self._click_callback_connected: bool = False


def create_annotation_widget(
    state: AnnotationState,
    template: Any | None = None,  # AnnotationTemplate
    on_annotation_change: Callable | None = None,
):
    """
    Create annotation widget with MagicGUI.

    Parameters
    ----------
    state : AnnotationState
        Annotation state manager
    template : AnnotationTemplate, optional
        Annotation template defining classes
    on_annotation_change : callable, optional
        Callback when annotation is added/changed

    Returns
    -------
    widget : Container
        MagicGUI container widget
    """
    from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate

    # Use default template if not provided
    if template is None:
        template = AnnotationTemplate()

    # Create annotation manager if needed
    if state.annotation_manager is None:
        state.annotation_manager = AnnotationManager(template=template)

    # Get class options
    class_choices = [(c.name, c.name) for c in template.classes]

    @magicgui(
        call_button=False,
        selected_class={"choices": class_choices, "label": "Class"},
        track_id={"label": "Track ID", "enabled": False},
        timepoint={"label": "Timepoint", "enabled": False},
    )
    def annotation_panel(
        selected_class: str = template.classes[0].name if template.classes else "",
        track_id: int = 0,
        timepoint: int = 0,
    ):
        pass

    # Add buttons
    apply_btn = PushButton(text="Apply Annotation")
    clear_btn = PushButton(text="Clear Annotation")
    save_btn = PushButton(text="Save Annotations")
    load_btn = PushButton(text="Load Annotations")

    # Status label
    status_label = Label(value="Click on a cell to select")

    # Notes field
    notes_edit = TextEdit(value="", label="Notes")

    def apply_annotation():
        """Apply current annotation to selected object."""
        if state.current_track_id is None:
            status_label.value = "No cell selected"
            return

        class_name = annotation_panel.selected_class.value

        state.annotation_manager.add_annotation(
            track_id=state.current_track_id,
            timepoint=state.current_timepoint,
            label=class_name,
            notes=notes_edit.value,
        )

        status_label.value = f"Annotated {state.current_track_id} as '{class_name}'"

        # Update layer colors if possible
        _update_label_color(state, state.current_track_id, class_name, template)

        if on_annotation_change:
            on_annotation_change(state.current_track_id, state.current_timepoint, class_name)

        logger.info(f"Annotated track {state.current_track_id} at t={state.current_timepoint} as {class_name}")

    def clear_annotation():
        """Clear annotation for selected object."""
        if state.current_track_id is None:
            status_label.value = "No cell selected"
            return

        state.annotation_manager.remove_annotation(
            track_id=state.current_track_id,
            timepoint=state.current_timepoint,
        )

        status_label.value = f"Cleared annotation for {state.current_track_id}"

        if on_annotation_change:
            on_annotation_change(state.current_track_id, state.current_timepoint, None)

    def save_annotations():
        """Save annotations to file."""
        if state.annotation_manager.save_path:
            state.annotation_manager.save(state.annotation_manager.save_path)
            status_label.value = f"Saved {len(state.annotation_manager)} annotations"
        else:
            status_label.value = "No save path set"

    def load_annotations():
        """Load annotations from file."""
        if state.annotation_manager.save_path and state.annotation_manager.save_path.exists():
            from bfs2.classification.annotations import AnnotationManager
            state.annotation_manager = AnnotationManager.load(state.annotation_manager.save_path)
            status_label.value = f"Loaded {len(state.annotation_manager)} annotations"
        else:
            status_label.value = "No annotations file found"

    apply_btn.clicked.connect(apply_annotation)
    clear_btn.clicked.connect(clear_annotation)
    save_btn.clicked.connect(save_annotations)
    load_btn.clicked.connect(load_annotations)

    # Build container
    container = Container(widgets=[
        annotation_panel,
        notes_edit,
        Container(widgets=[apply_btn, clear_btn], layout="horizontal"),
        Container(widgets=[save_btn, load_btn], layout="horizontal"),
        status_label,
    ])

    # Store references for updates
    container._annotation_panel = annotation_panel
    container._status_label = status_label
    container._state = state
    container._template = template

    return container


def _update_label_color(
    state: AnnotationState,
    track_id: int,
    class_name: str,
    template: Any,
):
    """Update label layer color for annotated object."""
    if state.labels_layer is None:
        return

    try:
        colors = template.colors
        if class_name in colors:
            # Parse hex color
            hex_color = colors[class_name].lstrip('#')
            rgb = tuple(int(hex_color[i:i+2], 16) / 255 for i in (0, 2, 4))

            # Update colormap for this label
            # Note: This is a simplified approach - full implementation would
            # maintain a custom colormap for all annotations
            logger.debug(f"Would update color for label {track_id} to {rgb}")
    except Exception as e:
        logger.warning(f"Could not update label color: {e}")


def connect_labels_click(
    state: AnnotationState,
    widget: Any,  # Container from create_annotation_widget
):
    """
    Connect mouse click handler to labels layer for object selection.

    Parameters
    ----------
    state : AnnotationState
        Annotation state
    widget : Container
        Annotation widget container
    """
    if state.labels_layer is None or state.viewer is None:
        logger.warning("No labels layer or viewer available")
        return

    if state._click_callback_connected:
        return

    @state.labels_layer.mouse_drag_callbacks.append
    def on_click(layer, event):
        """Handle click on labels layer."""
        if event.type != 'mouse_press':
            return

        # Get clicked coordinates
        coords = layer.world_to_data(event.position)

        # Get current timepoint from viewer
        if state.viewer.dims.ndim >= 3:
            state.current_timepoint = int(state.viewer.dims.current_step[0])

        # Get label value at click position
        try:
            # Round coordinates to integers
            int_coords = tuple(int(round(c)) for c in coords)

            # Ensure within bounds
            data = layer.data
            if hasattr(data, '__getitem__'):
                # Handle different data shapes
                if len(int_coords) == len(data.shape):
                    label_value = data[int_coords]
                elif len(int_coords) == len(data.shape) - 1:
                    # Add time dimension
                    label_value = data[(state.current_timepoint,) + int_coords]
                else:
                    label_value = 0
            else:
                label_value = 0

            if label_value > 0:
                state.current_track_id = int(label_value)

                # Update widget display
                if hasattr(widget, '_annotation_panel'):
                    widget._annotation_panel.track_id.value = state.current_track_id
                    widget._annotation_panel.timepoint.value = state.current_timepoint

                # Check for existing annotation
                existing = state.annotation_manager.get_annotation(
                    state.current_track_id, state.current_timepoint
                )
                if existing:
                    widget._annotation_panel.selected_class.value = existing
                    widget._status_label.value = f"Selected {state.current_track_id} (annotated: {existing})"
                else:
                    widget._status_label.value = f"Selected {state.current_track_id} (not annotated)"

                logger.debug(f"Selected track {state.current_track_id} at t={state.current_timepoint}")
            else:
                widget._status_label.value = "Clicked on background"

        except Exception as e:
            logger.warning(f"Error getting label value: {e}")

    state._click_callback_connected = True
    logger.info("Connected click handler to labels layer")


def setup_keyboard_shortcuts(
    state: AnnotationState,
    widget: Any,
    template: Any,
):
    """
    Set up keyboard shortcuts for rapid annotation.

    Parameters
    ----------
    state : AnnotationState
        Annotation state
    widget : Container
        Annotation widget
    template : AnnotationTemplate
        Template with shortcut definitions
    """
    if state.viewer is None:
        return

    shortcuts = template.shortcuts

    for shortcut, class_name in shortcuts.items():
        # Create closure to capture class_name
        def make_handler(cn):
            def handler(viewer):
                if state.current_track_id is not None:
                    state.annotation_manager.add_annotation(
                        track_id=state.current_track_id,
                        timepoint=state.current_timepoint,
                        label=cn,
                    )
                    widget._status_label.value = f"Annotated {state.current_track_id} as '{cn}'"
                    widget._annotation_panel.selected_class.value = cn
                    logger.info(f"Quick annotated {state.current_track_id} as {cn}")
            return handler

        try:
            state.viewer.bind_key(shortcut, make_handler(class_name), overwrite=True)
            logger.debug(f"Bound key '{shortcut}' to class '{class_name}'")
        except Exception as e:
            logger.warning(f"Could not bind key '{shortcut}': {e}")


def create_full_annotation_interface(
    viewer: Any,  # napari.Viewer
    labels_layer: Any,  # napari.layers.Labels
    template: Any | None = None,  # AnnotationTemplate
    save_path: str | Path | None = None,
    features_df: Any | None = None,  # pandas DataFrame
    on_annotation_change: Callable | None = None,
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

    Returns
    -------
    widget : Container
        Annotation widget
    state : AnnotationState
        Annotation state manager
    """
    from bfs2.classification.annotations import AnnotationManager, AnnotationTemplate

    # Create state
    state = AnnotationState()
    state.viewer = viewer
    state.labels_layer = labels_layer
    state.features_df = features_df

    # Use default template if needed
    if template is None:
        template = AnnotationTemplate()

    # Create manager with save path
    state.annotation_manager = AnnotationManager(
        template=template,
        save_path=Path(save_path) if save_path else None,
    )

    # Create widget
    widget = create_annotation_widget(
        state=state,
        template=template,
        on_annotation_change=on_annotation_change,
    )

    # Connect click handler
    connect_labels_click(state, widget)

    # Setup keyboard shortcuts
    setup_keyboard_shortcuts(state, widget, template)

    # Add to viewer
    viewer.window.add_dock_widget(widget, name="Annotations", area="right")

    logger.info("Created annotation interface")

    return widget, state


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
