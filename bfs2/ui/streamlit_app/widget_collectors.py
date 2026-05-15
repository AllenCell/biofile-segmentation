"""Widget value collectors for batch parameter saving.

This module provides functions to collect widget values from st.session_state
for batch saving before running processing actions. This avoids race conditions
from per-widget saves and ensures all values are persisted atomically.

Usage:
    from bfs2.ui.streamlit_app.widget_collectors import collect_segment_widgets
    from bfs2.ui.streamlit_app.params import batch_update_params

    # Before running segmentation
    widget_values = collect_segment_widgets()
    batch_update_params(widget_values, save=True)
"""

from __future__ import annotations

import streamlit as st


def _collect_from_session(keys: list[str]) -> dict[str, str]:
    """Helper to collect values from session_state.

    Args:
        keys: List of parameter keys to collect.

    Returns:
        Dictionary of parameter names to string values.
    """
    values = {}
    for key in keys:
        if key in st.session_state:
            value = st.session_state[key]
            if isinstance(value, bool):
                values[key] = str(value).lower()
            elif value is None:
                values[key] = ""
            else:
                values[key] = str(value)
    return values


def collect_segment_widgets() -> dict[str, str]:
    """Collect all segmentation widget values from session_state.

    Returns:
        Dictionary of segmentation parameter names to string values.
    """
    keys = [
        # Debug and skip settings
        "seg_debug_mode",
        "seg_skip_if_exists",
        # Run flags
        "seg_run_nuclei",
        "seg_run_cyto",
        "seg_filter_cyto_by_nuclei",
        "seg_obj_filtering",
        # Input sources
        "seg_nuclei_input_source",
        "seg_cell_input_source",
        # Anisotropy override
        "seg_anisotropy_override",
        "seg_anisotropy_override_value",
        # Nuclei method and parameters
        "seg_nuclei_method",
        "seg_nuclei_flow_threshold",
        "seg_nuclei_cellprob_threshold",
        "seg_nuclei_flow3d_smooth_z",
        "seg_nuclei_flow3d_smooth_xy",
        "seg_nuclei_min_size",
        "seg_nuclei_stitch_threshold",
        "seg_nuclei_normalize",
        "seg_nuclei_niter",
        # Cell method and parameters
        "seg_cell_method",
        "seg_cell_flow_threshold",
        "seg_cell_cellprob_threshold",
        "seg_cell_flow3d_smooth_z",
        "seg_cell_flow3d_smooth_xy",
        "seg_cell_min_size",
        "seg_cell_stitch_threshold",
        "seg_cell_normalize",
        "seg_cell_niter",
        # Object filtering
        "seg_min_z_slices",
        "seg_min_object_volume",
        # Relabeling
        "seg_relabel_mode",
        "seg_boundary_mode",
        "seg_keep_unmatched",
        "seg_ensure_sequential",
        # Fragment fixing
        "seg_fix_fragments_before",
        "seg_fix_fragments_after",
        "seg_fragment_max_pct",
        # Load from saved masks (skip Cellpose)
        "seg_load_from_seg_crops",
        # ROI detection
        "seg_roi_enable",
        "seg_roi_source",
        "seg_roi_source_channel_index",
        "seg_roi_threshold_method",
        "seg_roi_percentile_value",
        "seg_roi_padding",
        "seg_roi_min_size",
        "seg_roi_timeout",
        "seg_roi_top_z_include_margin",
        "seg_skip_roi_if_slow",
        "seg_gpu_roi",
        "seg_save_roi_visualization",
        "seg_save_roi_binary_mask",
        "seg_roi_viz_every_n",
        # Multi-ROI
        "seg_multi_roi_enable",
        "seg_multi_roi_max_components",
        "seg_multi_roi_min_gap_vox",
        "seg_multi_roi_open_radius",
        "seg_roi_temporal_smoothing",
        "seg_roi_smoothing_window",
        # Nuclei 2D preprocessing
        "seg_nuclei_2d_stretch_method",
        "seg_nuclei_2d_enable_percentile_stretch",
        "seg_nuclei_2d_percentile_low",
        "seg_nuclei_2d_percentile_high",
        "seg_nuclei_2d_norm3d",
        "seg_nuclei_2d_invert",
        # Nuclei 3D preprocessing
        "seg_nuclei_3d_stretch_method",
        "seg_nuclei_3d_enable_percentile_stretch",
        "seg_nuclei_3d_percentile_low",
        "seg_nuclei_3d_percentile_high",
        "seg_nuclei_3d_norm3d",
        "seg_nuclei_3d_invert",
        # Cell 2D preprocessing
        "seg_cell_2d_stretch_method",
        "seg_cell_2d_enable_percentile_stretch",
        "seg_cell_2d_percentile_low",
        "seg_cell_2d_percentile_high",
        "seg_cell_2d_norm3d",
        "seg_cell_2d_invert",
        # Cell 3D preprocessing
        "seg_cell_3d_stretch_method",
        "seg_cell_3d_enable_percentile_stretch",
        "seg_cell_3d_percentile_low",
        "seg_cell_3d_percentile_high",
        "seg_cell_3d_norm3d",
        "seg_cell_3d_invert",
        # Merge detection
        "seg_enable_merged",
        "seg_merged_threshold",
        "seg_merged_min_volume",
        "seg_merged_max_volume",
        "seg_merged_reseg_method",
        "seg_merged_volume_threshold",
        "seg_merged_z_peak_threshold",
        "seg_merged_score_threshold",
        "seg_merged_smoothing_sigma",
        "seg_merged_peak_height_ratio",
        "seg_merged_peak_prominence_ratio",
        "seg_merged_peak_distance",
        "seg_merged_padding",
        "seg_merged_min_overlap_ratio",
        "seg_reseg_batch_size",
        # Crop preprocessing for re-segmentation
        "seg_enable_crop_preprocessing",
        "seg_crop_percentile_low",
        "seg_crop_percentile_high",
        # I/O and performance
        "seg_workers",
        "seg_io_max_workers",
        "seg_write_async",
        "seg_save_individual_slices",
        "seg_save_3d_masks",
        "seg_use_gpu",
        "seg_gpu_device",
        "seg_gpu_devices",
        "seg_gpu_slots_per_device",
        "seg_gpu_auto_tune",
        "seg_use_bfloat16",
        "seg_use_tensorrt",
        "seg_compile_model",
        "seg_generate_performance_report",
        "seg_use_gpu_filtering",
        "seg_resize_method",
        "seg_verbose_logging",
        "seg_save_preprocess_crops",
        "seg_save_preprocess_seg_crops",
        "seg_output_folder",
        # Models
        "seg_model_nuc",
        "seg_model_cyto",
        # Batch settings
        "seg_downsample",
        "seg_batch_size",
        "seg_batch_workers",
        # Legacy stitched params
        "seg_stitch_percentile_low",
        "seg_stitch_percentile_high",
        "seg_stitch_norm3d",
        "seg_stitch_invert",
        "seg_stitch_stretch_method",
        "seg_stitch_enable_percentile_stretch",
        "seg_stitch_noise_floor_enable",
        "seg_stitch_noise_floor_value",
        # Legacy 3D flow params
        "seg_flow_percentile_low",
        "seg_flow_percentile_high",
        "seg_flow_norm3d",
        "seg_flow_invert",
        "seg_flow_stretch_method",
        "seg_flow_enable_percentile_stretch",
        "seg_flow_noise_floor_enable",
        "seg_flow_noise_floor_value",
        "seg_flow3d_smooth",
    ]
    return _collect_from_session(keys)


def collect_preprocess_widgets() -> dict[str, str]:
    """Collect all preprocessing widget values from session_state.

    Returns:
        Dictionary of preprocessing parameter names to string values.
    """
    keys = [
        # General
        "debug_mode",
        # Crop settings
        "crop_enabled",
        "crop_percentage",
        "crop_xy_only",
        "crop_remove_zero_padding",
        "crop_use_specific_timepoint",
        "crop_timepoint",
        "crop_roi_channel",
        "crop_use_gpu",
        "crop_mode",
        "crop_z_min",
        "crop_z_max",
        "crop_y_min",
        "crop_y_max",
        "crop_x_min",
        "crop_x_max",
        # Black reference
        "blackref_enabled",
        "blackref_mode",
        "blackref_pixel_offset",
        "blackref_auto_detect",
        "blackref_nd2_pattern",
        "blackref_save_projections",
        "blackref_skip_if_exists",
        # Z-attenuation core
        "zatt_enabled",
        "zatt_input_source",
        "zatt_use_gpu",
        "zatt_z_model",
        "zatt_z_fit_auto",
        "zatt_time_model",
        "zatt_time_window",
        "zatt_max_gain",
        "zatt_boost_only",
        "zatt_save_plots",
        "zatt_save_fits",
        "zatt_skip_if_exists",
        # Z-attenuation advanced
        "zatt_channels",
        "zatt_apply_gain",
        "zatt_z_boost_min_auto",
        "zatt_time_edge_trim",
        "zatt_time_auto_exp_margin",
        "zatt_boost_only_z",
        "zatt_boost_only_t",
        "zatt_target_percentile",
        "zatt_z_chunk",
        "zatt_prepass_fast",
        "zatt_xy_stride",
        "zatt_save_z_fits",
        "zatt_nz_samples",
        "zatt_full_xy_stride",
        "zatt_z_apply_chunk",
        "zatt_safety_headroom",
        "zatt_snr_lo_q",
        "zatt_snr_hi_q",
        "zatt_stream_write",
        "zatt_read_memmap",
        "zatt_tiff_compress",
        # Denoise core
        "denoise_enabled",
        "denoise_model",
        "denoise_method",
        "denoise_eval_mode",
        "denoise_norm",
        "denoise_p_low",
        "denoise_p_high",
        "denoise_channels",
        "denoise_skip_if_exists",
        "denoise_use_gpu",
        # Denoise advanced
        "denoise_input_source",
        "denoise_input_path",
        "denoise_black_offset",
        "denoise_save_raw",
        "cp3_python",
        "cp3_env_name",
        "cp3_env_type",
        "cp3_env_path",
        # Denoise per-channel constant rescaling
        "const_ch0_raw_max",
        "const_ch0_out_min",
        "const_ch0_out_max",
        "const_ch1_raw_max",
        "const_ch1_out_min",
        "const_ch1_out_max",
        "const_ch2_raw_max",
        "const_ch2_out_min",
        "const_ch2_out_max",
        "const_ch3_raw_max",
        "const_ch3_out_min",
        "const_ch3_out_max",
        # Raw extraction
        "save_raw",
        "raw_skip_if_exists",
        # Thread pool settings
        "io_workers",
        "cpu_workers",
        "gpu_workers",
        "gpu_device",
        "gpu_devices",
        "gpu_slots_per_device",
        "gpu_auto_tune",
        "parallel_scenes",
        # Intensity analysis
        "intensity_sample_count",
    ]
    return _collect_from_session(keys)


def collect_track_widgets() -> dict[str, str]:
    """Collect all tracking widget values from session_state.

    Returns:
        Dictionary of tracking parameter names to string values.
    """
    keys = [
        # Core settings
        "track_method",
        "track_search_radius",
        "track_search_radius_um",
        "track_max_gap_dist",
        "track_max_gap_dist_um",
        "track_physical_units",
        "track_masks_folder",
        "track_max_tracking_distance",
        "track_cost_weights",
        "track_mitosis_detection",
        "track_gap_closing",
        "track_max_gap",
        "track_gap_frames",
        "track_anisotropy",
        # Cost weights
        "track_distance_weight",
        "track_size_weight",
        "track_intensity_weight",
        "track_shape_weight",
        "track_overlap_weight",
        "track_motion_weight",
        "track_normalize_costs",
        "track_min_track_length",
        "track_max_workers",
        # Advanced settings
        "track_solver_time_limit",
        "track_global_window",
        "track_max_jump_factor",
        "track_max_z_step",
        "track_z_scale",
        "track_dist_weight_in_cost",
        "track_min_overlap_fraction",
        "track_split_on_outlier_step",
        "track_outlier_k_sigma",
        "track_use_features",
        "track_relabel_cyto",
        "track_nuc_cell_enforcement",
        # Post-filtering
        "track_post_filter_enabled",
        "track_post_filter_min_length",
        "track_post_filter_max_gap",
        "track_post_filter_smooth",
        "track_post_filter_smooth_window",
        # Division & merge
        "track_allow_division",
        "track_division_penalty",
        "track_min_div_interval",
        "track_max_daughters",
        "track_div_size_ratio",
        "track_div_dist_factor",
        "track_div_intensity_drop",
        "track_allow_merge",
        "track_merge_penalty",
        "track_max_merge_parents",
        # Track filtering
        "track_min_length",
        "track_max_length",
        "track_min_displacement",
        "track_max_displacement",
        "track_start_before",
        "track_end_after",
        "track_max_gap_frac",
        "track_remove_edge",
        "track_remove_incomplete",
        "track_remove_div_artifacts",
        # Performance
        "track_use_gpu",
        "track_gpu_device",
        "track_gpu_devices",
        "track_gpu_slots_per_device",
        "track_gpu_auto_tune",
        "track_workers",
        "track_chunk_frames",
        "track_prefetch",
        "track_output_format",
        "track_save_lineage",
        "track_save_costs",
        "track_skip_existing",
        "track_debug",
        # I/O and output
        "track_save_visualization",
        "track_save_data",
        "track_save_csv",
        "track_verbose_logging",
        "track_debug_mode",
        "track_async_io",
        "track_io_workers",
        # Phenotype splitting
        "pheno_split_predictions_model",
        "pheno_split_preset",
        "pheno_split_from_labels",
        "pheno_split_to_labels",
        "pheno_split_confidence",
        "pheno_split_tracking_folder",
    ]
    return _collect_from_session(keys)


def collect_features_widgets() -> dict[str, str]:
    """Collect all features widget values from session_state.

    Returns:
        Dictionary of features parameter names to string values.
    """
    keys = [
        # GPU basic
        "feat_gpu_basic_enabled",
        "feat_basic_metrics",
        "feat_position_metrics",
        "feat_gpu_metrics",
        "feat_channels",
        "feat_all_timepoints",
        "feat_start_tp",
        "feat_end_tp",
        "feat_tp_step",
        "feat_workers",
        "feat_gpu_slots",
        "feat_input_source",
        "feat_masks_selected",
        "feat_all_channels",
        "feat_selected_channels",
        "feat_selected_channel_indices",
        "feat_normalize_channel",
        "feat_channel_prefix",
        # CellProfiler enable flags
        "feat_cp_enabled",
        "cp_use_gpu",
        "cp_enable_intensity",
        "cp_enable_sizeshape",
        "cp_enable_texture",
        "cp_enable_granularity",
        "cp_enable_radial_distribution",
        "cp_enable_radial_zernikes",
        "cp_enable_zernike",
        "cp_enable_ferret",
        "cp_enable_neighbors",
        "cp_enable_overlap",
        "cp_enable_pearson",
        "cp_enable_manders",
        "cp_enable_costes",
        "cp_enable_rwc",
        # CellProfiler parameters
        "cp_texture_scales",
        "cp_texture_gray_levels",
        "cp_granularity_subsample",
        "cp_granularity_element_size",
        "cp_granularity_spectrum_length",
        "cp_zernike_degree",
        "cp_radial_bin_count",
        "cp_radial_scaled",
        "cp_sizeshape_advanced",
        "cp_sizeshape_new_features",
        "cp_coloc_threshold",
        # Neighbor configuration
        "cp_neighbor_mask",
        "cp_neighbor_distance_method",
        "cp_neighbor_expand_distance",
        "cp_neighbor_mask_path",
        "cp_neighbor_mask_pattern",
        # Mask settings
        "feat_mask_type",
        # Output settings
        "feat_output_add_timestamp",
        "feat_compartment_encoding",
        "feature_output_format",
        "feat_split_tp",
        "feat_include_meta",
        "feat_physical_units",
        # Performance
        "feature_use_gpu",
        "feat_gpu_device",
        "feat_gpu_auto_tune",
        "feat_gpu_batch",
        "feat_clear_cache",
        "feat_io_workers",
        "feat_compute_workers",
        "feat_chunk_size",
        "feat_prefetch",
        "feat_memory_limit",
    ]
    return _collect_from_session(keys)


def collect_io_widgets() -> dict[str, str]:
    """Collect I/O and general widget values from session_state.

    Returns:
        Dictionary of I/O parameter names to string values.
    """
    keys = [
        # IO/General
        "raw",
        "input_mode",
        "project_root",
        "scene",
        "tp_range",
        "nuclei_channel_index",
        "cyto_channel_index",
        "debug_mode",
        "debug_auto_reload",
        "debug_params_csv_path",
        "debug_filelist_csv_path",
        "channel_count",
        # Channel names
        "ch0_name",
        "ch1_name",
        "ch2_name",
        "ch3_name",
        "channels_to_process",
        # Pixel sizes
        "voxel_xy_um",
        "voxel_z_um",
        "pixel_size_xy",
        "anisotropy_ratio",
    ]
    return _collect_from_session(keys)


def collect_postprocessing_widgets() -> dict[str, str]:
    """Collect all postprocessing widget values from session_state.

    Returns:
        Dictionary of postprocessing parameter names to string values.
    """
    keys = [
        # OME-Zarr conversion
        "post_xy_chunk",
        "post_z_chunk",
        "post_clevel",
        "post_threads",
        "post_workers",
        "post_zarr_format",
        "post_output_dir_name",
        # Network copy
        "post_network_base",
        "post_copy_workers",
        "post_overwrite",
        # Manifest generation
        "post_manifest_output",
        "post_manifest_format",
        "post_manifest_name",
        # Folder selection filters
        "post_include_image_folders",
        "post_include_mask_folders",
        "post_include_image_zarrs",
        "post_include_mask_zarrs",
        # Explicit folder selections
        "post_selected_tiff_folders",
        "post_selected_zarr_dirs",
    ]
    return _collect_from_session(keys)


def collect_classification_widgets() -> dict[str, str]:
    """Collect all classification widget values from session_state.

    Returns:
        Dictionary of classification parameter names to string values.
    """
    keys = [
        # Training settings
        "cls_model_type",
        "cls_cv_folds",
        "cls_normalize",
        "cls_custom_classes",
        "cls_use_top_features",
        "cls_n_top_features",
        # Prediction settings
        "cls_min_confidence",
        "cls_model_file",
        "cls_features_file",
        "cls_annotations_file",
        # Annotation settings
        "cls_template_source",
        "cls_annotation_save_name",
        "cls_annotation_image_sources",
        "cls_annotation_mask_sources",
        # Additional classification settings
        "classify_type",
        "classify_n_estimators",
        "cls_template_type",
        "cls_annotation_image_source",
        "cls_annotation_mask_source",
        "cls_ann_add_timestamp",
    ]
    return _collect_from_session(keys)


def collect_all_widgets() -> dict[str, str]:
    """Collect all widget values from all processing stages.

    Returns:
        Dictionary of all parameter names to string values.
    """
    all_widgets = {}
    all_widgets.update(collect_io_widgets())
    all_widgets.update(collect_preprocess_widgets())
    all_widgets.update(collect_segment_widgets())
    all_widgets.update(collect_track_widgets())
    all_widgets.update(collect_features_widgets())
    all_widgets.update(collect_postprocessing_widgets())
    all_widgets.update(collect_classification_widgets())
    return all_widgets
