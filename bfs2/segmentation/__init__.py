"""
BFS 2.0 Segmentation Module

GPU-accelerated 3D nuclei segmentation pipeline with merged nuclei detection.

This package provides modular, well-documented functions extracted from the
monolithic run_cellpose script (4432 lines -> 7 focused modules).

Modules
-------
cellpose_wrapper
    Cellpose model interface and evaluation wrappers
roi_detection
    GPU/CPU ROI detection algorithms
percentile_stretch
    GUI-matched preprocessing
merge_detection
    Merged nuclei detection (CROWN JEWEL)
merge_resegmentation
    Re-segmentation logic
postprocessing
    Object filtering and cleanup
channel_utils
    Multi-channel handling

Public API
----------
Channel Utilities:
    standardize_to_zcyx
    extract_roi_source_volume
    extract_visualization_volume

Preprocessing:
    preprocess_flow_volume
    preprocess_stitched_volume
    preprocess_merged_nucleus_crop
    normalize_then_filter

ROI Detection:
    detect_roi_smart
    detect_multi_roi_smart
    detect_roi_gpu
    detect_multi_roi_gpu
    detect_roi_connected_components
    detect_multi_roi_connected_components
    refine_roi_z_edges
    crop_volume

Merge Detection:
    detect_merged_nuclei_gpu
    calculate_merge_score_gpu
    analyze_z_intensity_profile_gpu
    find_peaks_gpu
    save_merged_analysis

Merge Re-segmentation:
    create_merged_nucleus_crop_gpu
    integrate_resegmented_results_gpu
    save_merged_nucleus_crops

Post-processing:
    filter_single_slice_objects
    filter_small_objects_gpu
    ensure_unique_labels

Cellpose Wrappers:
    eval_3d_flows
    eval_2d_stitched
    eval_3d_flows_for_resegmentation

Examples
--------
Basic usage (3D flows segmentation):

>>> from bfs2.segmentation import (
...     detect_roi_smart,
...     preprocess_flow_volume,
...     eval_3d_flows,
...     filter_single_slice_objects
... )
>>> from cellpose import models
>>> import numpy as np
>>> import tifffile
>>>
>>> # Load volume and model
>>> volume = tifffile.imread('input.tif')
>>> model = models.CellposeModel(pretrained_model='cpsam', gpu=True)
>>>
>>> # Detect ROI
>>> roi = detect_roi_smart(volume, method="percentile", roi_percentile_value=95)
>>>
>>> # Preprocess
>>> if roi is not None:
...     from bfs2.segmentation.roi_detection import crop_volume
...     volume_cropped = crop_volume(volume, roi)
... else:
...     volume_cropped = volume
>>>
>>> volume_preprocessed = preprocess_flow_volume(volume_cropped, enable=True)
>>>
>>> # Segment
>>> masks, flows, styles = eval_3d_flows(model, volume_preprocessed)
>>> del flows, styles  # Free memory
>>>
>>> # Filter
>>> masks_filtered = filter_single_slice_objects(masks, min_z_slices=4, min_volume=5000)
>>>
>>> # Save
>>> tifffile.imwrite('output_masks.tif', masks_filtered)

Merged nuclei detection and re-segmentation:

>>> from bfs2.segmentation import (
...     detect_merged_nuclei_gpu,
...     create_merged_nucleus_crop_gpu,
...     preprocess_merged_nucleus_crop,
...     eval_3d_flows_for_resegmentation,
...     integrate_resegmented_results_gpu,
...     save_merged_analysis
... )
>>>
>>> # Detect merged nuclei
>>> merged_nuclei = detect_merged_nuclei_gpu(
...     volume_cropped,
...     masks_filtered,
...     merged_volume_threshold=2.0,
...     merged_z_peak_threshold=2,
...     merged_score_threshold=0.4
... )
>>>
>>> # Re-segment each merged nucleus
>>> if merged_nuclei:
...     max_id = masks_filtered.max()
...     new_id_start = max_id + 1
...
...     for merged_info in merged_nuclei:
...         # Crop
...         crop, binary_mask, crop_coords = create_merged_nucleus_crop_gpu(
...             volume_cropped,
...             masks_filtered,
...             merged_info,
...             padding=(1, 1, 1)
...         )
...
...         # Preprocess
...         crop_preprocessed = preprocess_merged_nucleus_crop(
...             crop,
...             enable=True,
...             smooth_radius=2.0
...         )
...
...         # Re-segment
...         split_masks, flows, styles = eval_3d_flows_for_resegmentation(model, crop_preprocessed)
...         del flows, styles
...
...         # Integrate
...         masks_filtered, new_ids = integrate_resegmented_results_gpu(
...             masks_filtered,
...             split_masks,
...             crop_coords,
...             merged_info['obj_id'],
...             new_id_start
...         )
...
...         # Update for next iteration
...         merged_info['new_object_ids'] = new_ids
...         new_id_start = masks_filtered.max() + 1
...
...     # Save analysis
...     save_merged_analysis(merged_nuclei, '/output', 'volume_001')
"""

from typing import TYPE_CHECKING

# Lazy import mapping: attribute name -> (module, attribute)
_LAZY_IMPORTS = {
    # Cellpose wrappers
    "eval_2d_stitched": (".cellpose_wrapper", "eval_2d_stitched"),
    "eval_3d_flows": (".cellpose_wrapper", "eval_3d_flows"),
    "eval_3d_flows_for_resegmentation": (".cellpose_wrapper", "eval_3d_flows_for_resegmentation"),
    # Channel utilities
    "create_composite_image": (".channel_utils", "create_composite_image"),
    "extract_roi_source_volume": (".channel_utils", "extract_roi_source_volume"),
    "extract_visualization_volume": (".channel_utils", "extract_visualization_volume"),
    "select_segmentation_input_path": (".channel_utils", "select_segmentation_input_path"),
    "standardize_to_zcyx": (".channel_utils", "standardize_to_zcyx"),
    # Merge detection
    "analyze_z_intensity_profile_gpu": (".merge_detection", "analyze_z_intensity_profile_gpu"),
    "calculate_merge_score_gpu": (".merge_detection", "calculate_merge_score_gpu"),
    "detect_merged_nuclei_gpu": (".merge_detection", "detect_merged_nuclei_gpu"),
    "find_peaks_gpu": (".merge_detection", "find_peaks_gpu"),
    "save_merged_analysis": (".merge_detection", "save_merged_analysis"),
    # Merge re-segmentation
    "create_merged_nucleus_crop_gpu": (".merge_resegmentation", "create_merged_nucleus_crop_gpu"),
    "integrate_resegmented_results_gpu": (".merge_resegmentation", "integrate_resegmented_results_gpu"),
    "save_merged_nucleus_crops": (".merge_resegmentation", "save_merged_nucleus_crops"),
    # Nellie organelle segmentation
    "run_nellie_segmentation": (".nellie_wrapper", "run_nellie_segmentation"),
    # Orchestrator
    "filter_cyto_by_nuclei": (".orchestrator", "filter_cyto_by_nuclei"),
    "run_segmentation": (".orchestrator", "run_segmentation"),
    "run_segmentation_batch": (".orchestrator", "run_segmentation_batch"),
    "save_segmentation_results": (".orchestrator", "save_segmentation_results"),
    # Preprocessing
    "contrast_stretch_uint16": (".percentile_stretch", "contrast_stretch_uint16"),
    "normalize_then_filter": (".percentile_stretch", "normalize_then_filter"),
    "preprocess_flow_volume": (".percentile_stretch", "preprocess_flow_volume"),
    "preprocess_merged_nucleus_crop": (".percentile_stretch", "preprocess_merged_nucleus_crop"),
    "preprocess_stitched_volume": (".percentile_stretch", "preprocess_stitched_volume"),
    # Post-processing
    "ensure_unique_labels": (".postprocessing", "ensure_unique_labels"),
    "filter_single_slice_objects": (".postprocessing", "filter_single_slice_objects"),
    "filter_small_objects_gpu": (".postprocessing", "filter_small_objects_gpu"),
    # ROI detection
    "calculate_optimal_threshold": (".roi_detection", "calculate_optimal_threshold"),
    "crop_volume": (".roi_detection", "crop_volume"),
    "detect_multi_roi_connected_components": (".roi_detection", "detect_multi_roi_connected_components"),
    "detect_multi_roi_gpu": (".roi_detection", "detect_multi_roi_gpu"),
    "detect_multi_roi_smart": (".roi_detection", "detect_multi_roi_smart"),
    "detect_roi_connected_components": (".roi_detection", "detect_roi_connected_components"),
    "detect_roi_gpu": (".roi_detection", "detect_roi_gpu"),
    "detect_roi_smart": (".roi_detection", "detect_roi_smart"),
    "refine_roi_z_edges": (".roi_detection", "refine_roi_z_edges"),
    # Step functions (new API)
    "VolumeData": (".steps", "VolumeData"),
    "ROIResult": (".steps", "ROIResult"),
    "VolumePreprocessResult": (".steps", "VolumePreprocessResult"),
    "CellposeResult": (".steps", "CellposeResult"),
    "SegmentationStepResult": (".steps", "SegmentationStepResult"),
    "SegmentationConfig": (".steps", "SegmentationConfig"),
    "SegmentationPipeline": (".steps", "SegmentationPipeline"),
    "load_volume": (".steps", "load_volume"),
    "detect_roi": (".steps", "detect_roi"),
    "preprocess_for_cellpose": (".steps", "preprocess_for_cellpose"),
    "run_cellpose_step": (".steps", "run_cellpose_step"),
    "postprocess_masks": (".steps", "postprocess_masks"),
    "filter_objects": (".steps", "filter_objects"),
    "run_segmentation_pipeline": (".steps", "run_segmentation_pipeline"),
}

__all__ = [
    # Cellpose wrappers
    "eval_3d_flows",
    "eval_2d_stitched",
    "eval_3d_flows_for_resegmentation",
    # Channel utilities
    "standardize_to_zcyx",
    "extract_roi_source_volume",
    "extract_visualization_volume",
    "select_segmentation_input_path",
    "create_composite_image",
    # Merge detection
    "detect_merged_nuclei_gpu",
    "calculate_merge_score_gpu",
    "analyze_z_intensity_profile_gpu",
    "find_peaks_gpu",
    "save_merged_analysis",
    # Merge re-segmentation
    "create_merged_nucleus_crop_gpu",
    "integrate_resegmented_results_gpu",
    "save_merged_nucleus_crops",
    # Preprocessing
    "contrast_stretch_uint16",
    "preprocess_flow_volume",
    "preprocess_stitched_volume",
    "preprocess_merged_nucleus_crop",
    "normalize_then_filter",
    # Post-processing
    "filter_single_slice_objects",
    "filter_small_objects_gpu",
    "ensure_unique_labels",
    # ROI detection
    "detect_roi_smart",
    "detect_multi_roi_smart",
    "detect_roi_gpu",
    "detect_multi_roi_gpu",
    "detect_roi_connected_components",
    "detect_multi_roi_connected_components",
    "refine_roi_z_edges",
    "crop_volume",
    "calculate_optimal_threshold",
    # Nellie organelle segmentation
    "run_nellie_segmentation",
    # Orchestrator
    "run_segmentation",
    "run_segmentation_batch",
    "filter_cyto_by_nuclei",
    "save_segmentation_results",
    # Step functions (new API)
    "VolumeData",
    "ROIResult",
    "VolumePreprocessResult",
    "CellposeResult",
    "SegmentationStepResult",
    "SegmentationConfig",
    "SegmentationPipeline",
    "load_volume",
    "detect_roi",
    "preprocess_for_cellpose",
    "run_cellpose_step",
    "postprocess_masks",
    "filter_objects",
    "run_segmentation_pipeline",
]

__version__ = "2.0.0"
__author__ = "BFS 2.0 Team"
__description__ = "GPU-accelerated 3D nuclei segmentation with merged nuclei detection"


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
    return __all__ + ["__version__", "__author__", "__description__"]


# Type checking imports for IDE support
if TYPE_CHECKING:
    from .cellpose_wrapper import (
        eval_2d_stitched,
        eval_3d_flows,
        eval_3d_flows_for_resegmentation,
    )
    from .channel_utils import (
        create_composite_image,
        extract_roi_source_volume,
        extract_visualization_volume,
        select_segmentation_input_path,
        standardize_to_zcyx,
    )
    from .merge_detection import (
        analyze_z_intensity_profile_gpu,
        calculate_merge_score_gpu,
        detect_merged_nuclei_gpu,
        find_peaks_gpu,
        save_merged_analysis,
    )
    from .merge_resegmentation import (
        create_merged_nucleus_crop_gpu,
        integrate_resegmented_results_gpu,
        save_merged_nucleus_crops,
    )
    from .nellie_wrapper import run_nellie_segmentation
    from .orchestrator import (
        filter_cyto_by_nuclei,
        run_segmentation,
        run_segmentation_batch,
        save_segmentation_results,
    )
    from .percentile_stretch import (
        contrast_stretch_uint16,
        normalize_then_filter,
        preprocess_flow_volume,
        preprocess_merged_nucleus_crop,
        preprocess_stitched_volume,
    )
    from .postprocessing import (
        ensure_unique_labels,
        filter_single_slice_objects,
        filter_small_objects_gpu,
    )
    from .roi_detection import (
        calculate_optimal_threshold,
        crop_volume,
        detect_multi_roi_connected_components,
        detect_multi_roi_gpu,
        detect_multi_roi_smart,
        detect_roi_connected_components,
        detect_roi_gpu,
        detect_roi_smart,
        refine_roi_z_edges,
    )
