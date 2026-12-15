"""
Visualization module for tracked nuclei in Napari.

Provides lazy-loaded 4D microscopy visualization with interactive track exploration,
color synchronization, and multi-position support.

Public API
----------
Dask Loaders:
    create_lazy_stack : Create Dask array from TIFF files
    extract_timepoint : Extract timepoint from filename
    validate_file_alignment : Align raw and mask files to common timepoints

Napari Viewer:
    load_tracks_from_json : Load tracks from tracking_data.json
    load_lineage_graph_from_json : Load lineage graph from JSON
    load_position_data : Load all data for a position
    add_image_layer : Add raw image layer to viewer
    add_labels_layer : Add tracked labels layer to viewer
    add_tracks_layer : Add tracks layer with lineage
    discover_positions : Find all available positions
    discover_channels : Discover available image and mask channels

Track Coloring:
    sync_track_colors_via_colormap : Synchronize track and label colors
    sync_track_colors_direct : Direct color assignment fallback
    create_colormap_change_callback : Create callback for colormap changes

Widgets:
    VisualizationState : State manager for widgets
    create_position_selector_widget : Create position selector widget
    create_track_filter_widget : Create track filter widget
    update_track_filter_choices : Update track filter choices

Example Usage
-------------
Basic visualization::

    import napari
    from bfs2.visualization import (
        VisualizationState,
        discover_positions,
        create_position_selector_widget,
        create_track_filter_widget,
    )

    # Initialize state
    state = VisualizationState()
    state.viewer = napari.Viewer()
    state.raw_dir = "/path/to/raw"
    state.mask_dir = "/path/to/masks"

    # Discover positions
    state.available_positions = discover_positions(state.mask_dir)

    # Create widgets
    pos_widget = create_position_selector_widget(state, state.available_positions)
    track_widget = create_track_filter_widget(state)
    state.track_filter_widget = track_widget

    # Add to viewer (re-enable floating so panels can be detached)
    from bfs2.visualization.resolution_scale_widget import _apply_dock_features

    for _w, _a in [(pos_widget, 'left'), (track_widget, 'left')]:
        _dw = state.viewer.window.add_dock_widget(_w, area=_a)
        _apply_dock_features(_dw)

    # Run
    napari.run()

Programmatic data loading::

    from bfs2.visualization import load_position_data, add_image_layer

    img, lbl, tracks = load_position_data(
        "plate1_A1_P0", "/path/to/raw", "/path/to/masks"
    )

    viewer = napari.Viewer()
    img_layer = add_image_layer(viewer, img, "pos1", (0.5, 0.16, 0.16))
"""

from typing import TYPE_CHECKING

from bfs2.utils.wsl import prefer_wsl_gpu_opengl

# Every napari launcher imports this package before it opens a viewer.
prefer_wsl_gpu_opengl()

# Lazy import mapping: attribute name -> (module, attribute)
_LAZY_IMPORTS = {
    # Dask loaders
    "create_lazy_stack": (".dask_loaders", "create_lazy_stack"),
    "extract_timepoint": (".dask_loaders", "extract_timepoint"),
    "get_tiff_metadata": (".dask_loaders", "get_tiff_metadata"),
    "validate_file_alignment": (".dask_loaders", "validate_file_alignment"),
    # Zarr loaders (OME-Zarr postprocessed datasets)
    "discover_positions_zarr": (".zarr_loaders", "discover_positions_zarr"),
    "find_position_zarr": (".zarr_loaders", "find_position_zarr"),
    "read_zarr_metadata": (".zarr_loaders", "read_zarr_metadata"),
    "load_zarr_channel": (".zarr_loaders", "load_zarr_channel"),
    "load_zarr_channel_multiscale": (".zarr_loaders", "load_zarr_channel_multiscale"),
    "load_position_data_zarr": (".zarr_loaders", "load_position_data_zarr"),
    "find_tracking_json_for_zarr": (".zarr_loaders", "find_tracking_json_for_zarr"),
    "detect_source_type": (".zarr_loaders", "detect_source_type"),
    "discover_zarr_subdirs": (".zarr_loaders", "discover_zarr_subdirs"),
    "load_via_napari_ome_zarr": (".zarr_loaders", "load_via_napari_ome_zarr"),
    # Napari viewer
    "add_image_layer": (".napari_viewer", "add_image_layer"),
    "add_labels_layer": (".napari_viewer", "add_labels_layer"),
    "add_tracks_layer": (".napari_viewer", "add_tracks_layer"),
    "discover_channels": (".napari_viewer", "discover_channels"),
    "discover_positions": (".napari_viewer", "discover_positions"),
    "discover_positions_auto": (".napari_viewer", "discover_positions_auto"),
    "extract_tracks_from_masks_fast": (".napari_viewer", "extract_tracks_from_masks_fast"),
    "load_lineage_graph_from_json": (".napari_viewer", "load_lineage_graph_from_json"),
    "load_position_data": (".napari_viewer", "load_position_data"),
    "load_position_data_auto": (".napari_viewer", "load_position_data_auto"),
    "load_tracks_from_json": (".napari_viewer", "load_tracks_from_json"),
    # Track coloring
    "create_colormap_change_callback": (".track_coloring", "create_colormap_change_callback"),
    "create_direct_label_colormap": (".track_coloring", "create_direct_label_colormap"),
    "get_label_layer_colors": (".track_coloring", "get_label_layer_colors"),
    "sync_track_colors_direct": (".track_coloring", "sync_track_colors_direct"),
    "sync_track_colors_via_colormap": (".track_coloring", "sync_track_colors_via_colormap"),
    # Lineage tree
    "LineageTreeWidget": (".lineage_tree", "LineageTreeWidget"),
    # Widgets
    "VisualizationState": (".widgets", "VisualizationState"),
    "create_position_selector_widget": (".widgets", "create_position_selector_widget"),
    "create_track_filter_widget": (".widgets", "create_track_filter_widget"),
    "apply_track_filter": (".widgets", "apply_track_filter"),
    "build_napari_script": (".napari_launch", "build_napari_script"),
    "launch_napari": (".napari_launch", "launch_napari"),
    "export_track_movie": (".track_movie", "export_track_movie"),
    "load_additional_layers": (".widgets", "load_additional_layers"),
    "update_track_filter_choices": (".widgets", "update_track_filter_choices"),
    # Resolution scale widget
    "ResolutionScaleWidget": (".resolution_scale_widget", "ResolutionScaleWidget"),
    "add_resolution_widget": (".resolution_scale_widget", "add_resolution_widget"),
    "apply_dock_features_to_all_viewer_docks": (
        ".resolution_scale_widget",
        "apply_dock_features_to_all_viewer_docks",
    ),
    # Annotation widgets
    "AnnotationState": (".annotation_widget", "AnnotationState"),
    "create_annotation_widgets": (".annotation_widget", "create_annotation_widgets"),
    "create_annotation_summary_widget": (".annotation_widget", "create_annotation_summary_widget"),
    "create_full_annotation_interface": (".annotation_widget", "create_full_annotation_interface"),
    "create_predictions_viewer_widget": (".annotation_widget", "create_predictions_viewer_widget"),
    "setup_keyboard_shortcuts": (".annotation_widget", "setup_keyboard_shortcuts"),
    "export_annotated_features": (".annotation_widget", "export_annotated_features"),
    "load_object_id_track_id_lut": (".annotation_widget", "load_object_id_track_id_lut"),
    "lookup_track_id": (".annotation_widget", "lookup_track_id"),
    "lookup_object_id": (".annotation_widget", "lookup_object_id"),
}

__all__ = list(_LAZY_IMPORTS.keys())


def __getattr__(name: str):
    """Lazy import handler for module attributes."""
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        import importlib

        module = importlib.import_module(module_path, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    """Return list of available attributes for autocompletion."""
    return __all__


# Type checking imports for IDE support
if TYPE_CHECKING:
    from .annotation_widget import (
        AnnotationState,
        create_annotation_summary_widget,
        create_annotation_widgets,
        create_full_annotation_interface,
        create_predictions_viewer_widget,
        export_annotated_features,
        load_object_id_track_id_lut,
        lookup_object_id,
        lookup_track_id,
        setup_keyboard_shortcuts,
    )
    from .dask_loaders import (
        create_lazy_stack,
        extract_timepoint,
        get_tiff_metadata,
        validate_file_alignment,
    )
    from .napari_viewer import (
        add_image_layer,
        add_labels_layer,
        add_tracks_layer,
        discover_channels,
        discover_positions,
        extract_tracks_from_masks_fast,
        load_lineage_graph_from_json,
        load_position_data,
        load_tracks_from_json,
    )
    from .resolution_scale_widget import (
        ResolutionScaleWidget,
        add_resolution_widget,
        apply_dock_features_to_all_viewer_docks,
    )
    from .track_coloring import (
        create_colormap_change_callback,
        create_direct_label_colormap,
        get_label_layer_colors,
        sync_track_colors_direct,
        sync_track_colors_via_colormap,
    )
    from .widgets import (
        VisualizationState,
        create_position_selector_widget,
        create_track_filter_widget,
        load_additional_layers,
        update_track_filter_choices,
    )
    from .zarr_loaders import load_zarr_channel_multiscale
