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

import logging
from pathlib import Path
from typing import Any

import streamlit as st

from bfs2.config.params_io import get_param

from .stage_context import widgets_are_offscreen

logger = logging.getLogger(__name__)


def _session_has(key: str) -> bool:
    """``key in st.session_state``, but never while the widgets are offscreen."""
    return not widgets_are_offscreen() and key in st.session_state


def _session_value(key: str, default: Any = None) -> Any:
    """``st.session_state.get``, but ``default`` while the widgets are offscreen."""
    if widgets_are_offscreen():
        return default
    return st.session_state.get(key, default)


def get_widget_param(params: dict[str, str], name: str, default: Any) -> Any:
    """Read a param that a page also mirrors into a widget key.

    Prefers the live widget while its page is rendering (so an edit that has not
    been saved yet still takes effect), and the saved params dict otherwise.
    Replaces the bare ``st.session_state.get(name, get_param(params, name, ...))``
    idiom, which silently preferred a stale mirror on every other page.
    """
    if _session_has(name):
        return st.session_state[name]
    return get_param(params, name, default)


def _resolve_channel_checkboxes(values: dict[str, str], param_key: str, prefix: str) -> dict[str, str]:
    """Resolve a channel selection param from live checkbox widgets.

    The session_state mirror (e.g. "denoise_channels") can become stale when
    a full widget resync overwrites checkbox state.  This function reads the
    actual checkbox widgets (keyed as "{prefix}_ch_{proj_hash}_{i}") and
    rebuilds the comma-separated channel list from them.
    """
    project_root = Path(st.session_state.get("project_root", "project"))
    proj_hash = hash(str(project_root)) % 100000
    params = st.session_state.get("params", {})
    channel_count = 0
    try:
        channel_count = int(params.get("channel_count", 0))
    except (ValueError, TypeError):
        pass
    if channel_count <= 0:
        return values

    # Check if checkbox widgets exist in session state (never offscreen: the
    # checkboxes belong to the Preprocessing page, so on any other page they are
    # a stale snapshot and the collected param value already wins).
    first_key = f"{prefix}_ch_{proj_hash}_0"
    if not _session_has(first_key):
        return values

    selected = []
    for i in range(channel_count):
        if _session_value(f"{prefix}_ch_{proj_hash}_{i}", False):
            selected.append(str(i))

    if len(selected) == channel_count:
        values[param_key] = "all"
    elif selected:
        values[param_key] = ",".join(selected)
    # If none selected, leave whatever value was already collected

    return values


def _collect_from_session(keys: list[str]) -> dict[str, str]:
    """Collect parameter values, preferring widget state on current page.

    For each key, the widget's session_state value is used when available
    (it reflects the current UI).  For non-widget keys or when no widget
    has rendered for a key, the params dict value is used as fallback
    (maintained by set_param on every widget change).

    This prevents stale session_state mirrors from overwriting correct
    params dict values during batch_update_params.
    """
    values = {}
    offscreen = widgets_are_offscreen()
    # Keys whose session_state mirror disagrees with the value actually used.
    # Silent divergence here is what made the reverted model path so hard to
    # find, so name the keys once per offscreen stage instead.
    diverged: list[str] = []
    pipe_delimited_keys = {
        "post_selected_tiff_targets",
        "post_selected_zarr_dirs",
        "post_selected_artifact_items",
        "post_layer_name_components",
        "feat_input_source",
    }
    params = st.session_state.get("params", {})

    for key in keys:
        # Start with session_state value (widget source of truth on current page).
        # _session_value returns None while the widgets are offscreen, which drops
        # every key through to the params fallback below.
        value = _session_value(key)

        # Check if the params dict has a more recent value.
        # set_param() always updates params, but can only update session_state
        # for string-typed keys (params.py:176).  Non-string values
        # (bools, ints, floats from sync_widget_state_from_params) can become
        # stale when an aliased widget's on_change fires set_param().
        #
        # Mode-E guard (WPS-M-S3): only let the params dict override the live
        # session_state value when the session value is a NON-STRING mirror
        # (bool/int/float) — exactly the case set_param() cannot keep in sync,
        # so params is the fresher value.  For string-typed session values
        # set_param() re-mirrors them, so a divergence means the widget itself
        # was just edited and is the fresher value; reverting it to the stale
        # params value would silently discard the user's edit.
        if value is not None and key in params and not isinstance(value, str):
            params_val = params.get(key)
            if params_val is not None:
                # Normalize session_state value for comparison
                if isinstance(value, bool):
                    ss_str = str(value).lower()
                else:
                    ss_str = str(value)
                if params_val != ss_str:
                    value = params_val

        if value is None:
            # Key not in session_state — fall back to params dict
            if key in params and params.get(key) is not None:
                value = params[key]
            else:
                continue

        sep = "|" if key in pipe_delimited_keys else ","
        values[key] = _serialize_session_value(value, list_sep=sep)

        if offscreen:
            # Serialize the mirror the same way, or a list key would look like a
            # divergence purely from the separator and the log would cry wolf.
            mirror = st.session_state.get(key)
            if mirror is not None and _serialize_session_value(mirror, list_sep=sep) != values[key]:
                diverged.append(key)

    if diverged:
        shown = sorted(diverged)
        logger.info(
            "Widgets offscreen: used the saved params for %d key(s) whose session_state "
            "mirror disagrees (%s%s). The mirror belongs to a page that did not render "
            "in this run, so the saved value is the one the user chose.",
            len(shown),
            ", ".join(shown[:10]),
            ", ..." if len(shown) > 10 else "",
        )
    return values


def _serialize_session_value(value, *, list_sep: str = ",") -> str:
    """Serialize a session_state value to the canonical CSV representation.

    ``list_sep`` is the separator for list-valued params -- "," for almost all of
    them, "|" for the handful whose members can contain a comma (see
    ``pipe_delimited_keys``).
    """
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return list_sep.join(str(item) for item in value)
    if value is None:
        return ""
    return str(value)


def collect_segment_widgets() -> dict[str, str]:
    """Collect all segmentation widget values from session_state.

    Returns:
        Dictionary of segmentation parameter names to string values.
    """
    keys = [
        # Structure segmentation (Nellie / MegaSeg)
        "seg_structure_enable",
        "seg_structure_model",
        "seg_structure_input_source",
        "seg_structure_channel_index",
        "seg_structure_channels",
        "seg_structure_debris_filter",
        # MegaSeg (CytoDL semantic structure segmentation)
        "megaseg_model_path",
        "megaseg_threshold",
        "megaseg_min_volume_um3",
        "megaseg_overlap",
        "megaseg_sw_batch_size",
        "megaseg_roi_size",
        # SubCellSeg (semantic structure segmentation, released weights)
        "subcellseg_model_path",
        "subcellseg_threshold",
        "subcellseg_min_volume_um3",
        "subcellseg_overlap",
        "subcellseg_sw_batch_size",
        "seg_nellie_track",
        "seg_nellie_track_min_volume_um3",
        "seg_nellie_track_max_speed_um_min",
        "seg_nellie_track_max_gap",
        "seg_nellie_track_min_overlap_frac",
        "seg_nellie_features",
        "seg_nellie_device",
        "seg_nellie_low_memory",
        "seg_nellie_max_chunk_voxels",
        "seg_nellie_filter_remove_edges",
        "seg_nellie_filter_min_radius_um",
        "seg_nellie_filter_max_radius_um",
        "seg_nellie_min_volume_um3",
        "seg_nellie_workers",
        "seg_nellie_filter_alpha_sq",
        "seg_nellie_filter_beta_sq",
        "seg_nellie_filter_frob_thresh",
        "seg_nellie_filter_frob_thresh_division",
        "seg_nellie_filter_max_threshold_samples",
        "seg_nellie_label_threshold",
        "seg_nellie_label_otsu_thresh_intensity",
        "seg_nellie_label_chunk_z",
        "seg_nellie_label_flush_interval",
        "seg_nellie_label_min_radius_um",
        "seg_nellie_label_threshold_sampling_pixels",
        "seg_nellie_label_histogram_nbins",
        "seg_nellie_network_min_radius_um",
        "seg_nellie_network_max_radius_um",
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
        # (seg_lf_nuclei/seg_lf_cell removed — replaced by unified input source approach)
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
        "seg_fix_plane_bleed",
        "seg_mitotic_correction",
        "seg_mitotic_correction_membrane_dir",
        "seg_merge_fragments",
        "seg_merge_min_volume_um3",
        "seg_merge_union_max_um3",
        "seg_merge_rounds",
        # Load from saved masks (skip Cellpose)
        "seg_load_from_seg_crops",
        # ROI detection
        "seg_roi_enable",
        "seg_roi_source",
        "seg_roi_source_channel_index",
        "seg_roi_threshold_method",
        "seg_roi_percentile_value",
        "seg_roi_manual_threshold",
        "seg_roi_padding",
        "seg_roi_min_size",
        "seg_roi_top_z_include_margin",
        "seg_roi_extend_dim_edges",
        "seg_gpu_roi",
        "seg_roi_timeout",
        "seg_skip_roi_if_slow",
        "seg_save_roi_visualization",
        "seg_save_roi_binary_mask",
        "seg_roi_viz_every_n",
        # Multi-ROI
        "seg_multi_roi_enable",
        "seg_multi_roi_max_components",
        "seg_multi_roi_open_radius",
        # Merge detection
        "seg_enable_merged",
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
        "seg_crop_normalize",
        "seg_crop_norm3d",
        "seg_crop_invert",
        "seg_crop_sharpen_radius",
        "seg_crop_smooth_radius",
        "seg_crop_tile_norm_blocksize",
        # Merged output saves
        "seg_save_merged_analysis",
        "seg_save_merged_crops",
        # Use cropped input
        "seg_use_cropped",
        # I/O and performance
        "seg_use_gpu",
        "seg_gpu_device",
        "seg_gpu_devices",
        "seg_gpu_slots_per_device",
        "seg_gpu_auto_tune",
        "seg_use_bfloat16",
        "seg_use_tensorrt",
        "seg_tensorrt_exact",
        "seg_tile_grid",
        "seg_tile_grid_halo",
        "seg_generate_performance_report",
        "seg_use_gpu_filtering",
        "seg_verbose_logging",
        "seg_save_preprocess_crops",
        "seg_save_preprocess_seg_crops",
        "seg_output_folder",
        # Models
        "cellpose_variant",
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
        "seg_stitch_noise_floor_scale",
        "seg_stitch_noise_floor_min",
        "seg_stitch_smooth_radius",
        "seg_stitch_sharpen_radius",
        "seg_stitch_minmax_auto",
        "seg_stitch_minmax_min",
        "seg_stitch_minmax_max",
        "seg_stitch_tile_norm_blocksize",
        "seg_stitch_tile_norm_smooth3d",
        # Legacy 3D flow params
        "seg_flow_percentile_low",
        "seg_flow_percentile_high",
        "seg_flow_norm3d",
        "seg_flow_invert",
        "seg_flow_stretch_method",
        "seg_flow_enable_percentile_stretch",
        "seg_flow_noise_floor_enable",
        "seg_flow_noise_floor_scale",
        "seg_flow_noise_floor_min",
        "seg_flow_smooth_radius",
        "seg_flow_sharpen_radius",
        "seg_flow_minmax_auto",
        "seg_flow_minmax_min",
        "seg_flow_minmax_max",
        "seg_flow_tile_norm_blocksize",
        "seg_flow_tile_norm_smooth3d",
        # Cell preprocessing (widget session keys equal the param names)
        "seg_cell_stitch_noise_floor_scale",
        "seg_cell_stitch_noise_floor_min",
        "seg_cell_stitch_smooth_radius",
        "seg_cell_stitch_sharpen_radius",
        "seg_cell_stitch_minmax_auto",
        "seg_cell_stitch_minmax_min",
        "seg_cell_stitch_minmax_max",
        "seg_cell_stitch_tile_norm_blocksize",
        "seg_cell_stitch_tile_norm_smooth3d",
        "seg_cell_flow_noise_floor_scale",
        "seg_cell_flow_noise_floor_min",
        "seg_cell_flow_smooth_radius",
        "seg_cell_flow_sharpen_radius",
        "seg_cell_flow_minmax_auto",
        "seg_cell_flow_minmax_min",
        "seg_cell_flow_minmax_max",
        "seg_cell_flow_tile_norm_blocksize",
        "seg_cell_flow_tile_norm_smooth3d",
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
        "debug_mode_preproc",
        # Crop settings
        "crop_enabled",
        "crop_use_label_free",
        "crop_save_outputs",
        "crop_percentage",
        "crop_xy_only",
        "crop_remove_zero_padding",
        "crop_use_specific_timepoint",
        "crop_timepoint",
        "crop_roi_channel",
        "crop_use_gpu",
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
        "zatt_debris_mask",
        "zatt_debris_area_max_um2",
        "zatt_debris_bright_k",
        "zatt_debris_clamp_fit_end",
        "zatt_save_plots",
        "zatt_save_fits",
        "zatt_skip_if_exists",
        "zatt_regenerate_plots_only",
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
        "zatt_stream_write",
        # LLS / fit-window controls
        "zatt_time_fit_auto",
        "zatt_nuclei_zrange_auto",
        "zatt_nuclei_hi_frac",
        "zatt_nuclei_z_lo",
        "zatt_nuclei_z_hi",
        "dataset_modality",
        "zatt_lattice_n_t_bins",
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
        "cp3_python",
        "cp3_env_name",
        "cp3_env_type",
        "cp3_env_path",
        # Denoise performance / dispatch
        "denoise_compression",
        "denoise_save_queue_depth",
        "denoise_max_inflight",
        "denoise_force_device_sharding",
        "denoise_cudnn_benchmark",
        "denoise_use_bfloat16",
        "denoise_compile_model",
        "denoise_use_tensorrt",
        "denoise_gpu_tiler",
        "denoise_trt_cache_dir",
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
        # Label-free prediction
        "label_free_enabled",
        "label_free_backend",
        "lf_model_variant",
        "lf_model_variant_path",
        "lf_model_voxel_z_um",
        "lf_temporal_context",
        # Label-free performance tuning
        "lf_roi_size",
        "lf_sw_batch_size",
        "lf_overlap",
        # Label-free rescaling
        "lf_rescale_mode",
        "lf_ch0_out_min",
        "lf_ch0_out_max",
        "lf_ch1_out_min",
        "lf_ch1_out_max",
    ]
    values = _collect_from_session(keys)

    # Resolve channel selection params from live checkbox widgets.
    # The session_state mirror "denoise_channels" can be stale if a full
    # widget resync ran on this rerun.  The actual checkboxes (keyed as
    # "{prefix}_ch_{proj_hash}_{i}") are the source of truth.
    values = _resolve_channel_checkboxes(values, "denoise_channels", "denoise")
    values = _resolve_channel_checkboxes(values, "blackref_channels", "blackref")
    values = _resolve_channel_checkboxes(values, "zatt_channels", "zatt")

    return values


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
        "track_mask_channel_index",
        "track_mitosis_detection",
        "track_gap_closing",
        "track_max_gap",
        "track_gap_frames",
        "track_anisotropy",
        # Cost weights (IoU-overlap cost model)
        "track_size_weight",
        "track_motion_weight",
        # Advanced settings
        "track_global_window",
        "track_max_jump_factor",
        "track_max_z_step",
        "track_dist_weight_in_cost",
        "track_min_overlap_fraction",
        "track_split_on_outlier_step",
        "track_outlier_k_sigma",
        # Division
        "track_allow_division",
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
        "track_output_format",
        "track_skip_existing",
        "track_fragment_correction",
        "track_fragment_max_frames",
        "track_fragment_max_um3",
        "track_fragment_union_max_um3",
        "track_debug",
        # Phenotype splitting (canonical registry keys consumed by the orchestrator)
        "phenotype_split_predictions",
        "phenotype_split_transitions",
        "phenotype_split_confidence",
    ]
    values = _collect_from_session(keys)
    _resolve_phenotype_split(values)
    return values


# Transition preset labels (track.py phenotype-splitting tab) mapped to the
# "from:to,from:to" string format consumed by the orchestrator's
# _parse_transition_string / phenotype_split_transitions param.
_PHENOTYPE_SPLIT_PRESETS = {
    "Mitotic -> Interphase": "late_anaphase:interphase,telophase:interphase,cytokinesis:interphase,mitotic:interphase",
    "Error Detection": "metaphase:prophase,anaphase:metaphase,telophase:anaphase,interphase:telophase",
}


def _resolve_phenotype_split(values: dict[str, str]) -> dict[str, str]:
    """Map the UI ``pheno_split_*`` widgets onto canonical ``phenotype_split_*`` keys.

    The track page's phenotype-splitting tab uses widget keys prefixed
    ``pheno_split_`` (a transition *preset* selectbox plus custom from/to
    multiselects and a confidence slider), but the orchestrator consumes the
    registry keys ``phenotype_split_transitions`` / ``phenotype_split_confidence``
    (``bfs2/tracking/orchestrator.py``).  Derive the canonical values so the
    in-pipeline phenotype split is reachable headless.
    """
    confidence = _session_value("pheno_split_confidence")
    if confidence is not None:
        values["phenotype_split_confidence"] = _serialize_session_value(confidence)

    preset = _session_value("pheno_split_preset")
    if preset in _PHENOTYPE_SPLIT_PRESETS:
        values["phenotype_split_transitions"] = _PHENOTYPE_SPLIT_PRESETS[preset]
    elif preset == "Custom":
        from_labels = _session_value("pheno_split_from_labels") or []
        to_labels = _session_value("pheno_split_to_labels") or []
        pairs = [f"{f}:{t}" for f in from_labels for t in to_labels if f != t]
        if pairs:
            values["phenotype_split_transitions"] = ",".join(pairs)

    return values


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
        "feat_channels",
        "feat_all_timepoints",
        "feat_start_tp",
        "feat_end_tp",
        "feat_tp_step",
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
        "cp_enable_coloc_overlap",
        # CellProfiler parameters
        "cp_texture_scales",
        "cp_texture_gray_levels",
        "cp_granularity_subsample",
        "cp_granularity_element_size",
        "cp_granularity_spectrum_length",
        "cp_zernike_degree",
        "cp_zernike_3d_mode",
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
        # Output settings
        "feat_output_add_timestamp",
        "feat_compartment_encoding",
        "feature_output_format",
        "feat_split_tp",
        "feat_split_scene",
        "feat_include_meta",
        "feat_physical_units",
        # Embeddings
        "emb_enabled",
        "emb_model_dir",
        "emb_models",
        "emb_level",
        "emb_batch_size",
        "emb_crop_size",
        "emb_channel_order",
        # Performance
        "feature_use_gpu",
        "feat_gpu_device",
        "feat_gpu_auto_tune",
        "feat_gpu_batch",
        "feat_clear_cache",
        "feat_io_workers",
        "feat_compute_workers",
        "feat_prefetch",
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
        "bf_channel_index",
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


def collect_load_data_widgets() -> dict[str, str]:
    """Collect all load-data widget values from session_state.

    Returns:
        Dictionary of load-data parameter names to string values.
    """
    keys = [
        # IO/General
        "raw",
        "input_mode",
        "project_root",
        "file_list_csv",
        "tp_range",
        "br_path",
        # Channel indices
        "nuclei_channel_index",
        "nuclei_channel_index_secondary",
        "cyto_channel_index",
        "bf_channel_index",
        "channel_count",
        # TIFF scene/filename parsing (set via Apply)
        "tiff_scene_layout",
        "tiff_filename_regex",
        # Channel names
        "ch0_name",
        "ch1_name",
        "ch2_name",
        "ch3_name",
        "channels_to_process",
        # Label-free channel indices
        "lf_nuclei_channel_index",
        "lf_cell_channel_index",
        # Voxel/metadata
        "voxel_xy_um",
        "voxel_z_um",
        "anisotropy_ratio",
        # Crop settings
        "crop_enabled",
        "crop_use_label_free",
        "crop_percentage",
        "crop_xy_only",
        "crop_use_gpu",
        "crop_min_component_pct",
        "crop_remove_zero_padding",
        "crop_apply_br",
        "crop_use_specific_timepoint",
        "crop_timepoint",
        "crop_roi_channel",
        "crop_z_detect_channels",
        "crop_threshold_mode",
        "crop_threshold_percentile",
        "crop_threshold_manual",
        "crop_save_outputs",
        # Crop bounds (per-file, set by calculation)
        "crop_z_min",
        "crop_z_max",
        "crop_y_min",
        "crop_y_max",
        "crop_x_min",
        "crop_x_max",
        # Debug
        "debug_mode",
    ]
    values = _collect_from_session(keys)

    if widgets_are_offscreen():
        # Every alias below belongs to the Load Data page. Running preprocessing
        # from the Pipeline page renders none of them, so they are stale
        # snapshots and the canonical values collected above (from the saved
        # params) are the ones the user last chose.
        return values

    # Crop widgets use alias keys that differ from the canonical param names.
    # In CSV input mode, the csv_* prefixed keys are the rendered widgets and
    # should override canonical values.  In Single Path mode, the canonical
    # keys are the rendered widgets — csv_* keys are stale snapshots from
    # sync_widget_state_from_params and must NOT override them.
    _is_csv_mode = st.session_state.get("params", {}).get("input_mode") == "CSV File of Paths"

    if _is_csv_mode:
        if "csv_crop_roi_channel_sel" in st.session_state:
            values["crop_roi_channel"] = _serialize_session_value(st.session_state["csv_crop_roi_channel_sel"])
        elif "crop_roi_channel" in st.session_state:
            values["crop_roi_channel"] = _serialize_session_value(st.session_state["crop_roi_channel"])
    elif "crop_roi_channel" in st.session_state:
        values["crop_roi_channel"] = _serialize_session_value(st.session_state["crop_roi_channel"])

    if _is_csv_mode:
        if "csv_crop_z_channels" in st.session_state:
            values["crop_z_detect_channels"] = _serialize_session_value(st.session_state["csv_crop_z_channels"])
        elif "crop_z_channels" in st.session_state:
            values["crop_z_detect_channels"] = _serialize_session_value(st.session_state["crop_z_channels"])
        elif "crop_z_detect_channels" in st.session_state:
            values["crop_z_detect_channels"] = _serialize_session_value(st.session_state["crop_z_detect_channels"])
    else:
        if "crop_z_channels" in st.session_state:
            values["crop_z_detect_channels"] = _serialize_session_value(st.session_state["crop_z_channels"])
        elif "crop_z_detect_channels" in st.session_state:
            values["crop_z_detect_channels"] = _serialize_session_value(st.session_state["crop_z_detect_channels"])

    if _is_csv_mode and "csv_crop_min_component_pct" in st.session_state:
        values["crop_min_component_pct"] = _serialize_session_value(st.session_state["csv_crop_min_component_pct"])
    if _is_csv_mode and "load_data_csv_crop_min_component_pct_slider" in st.session_state:
        values["crop_min_component_pct"] = _serialize_session_value(
            st.session_state["load_data_csv_crop_min_component_pct_slider"]
        )
    if "load_data_crop_min_component_pct_slider" in st.session_state:
        values["crop_min_component_pct"] = _serialize_session_value(
            st.session_state["load_data_crop_min_component_pct_slider"]
        )

    if _is_csv_mode:
        if "csv_crop_pct" in st.session_state:
            values["crop_percentage"] = _serialize_session_value(st.session_state["csv_crop_pct"])
        if "csv_crop_xy_only_cb" in st.session_state:
            values["crop_xy_only"] = _serialize_session_value(st.session_state["csv_crop_xy_only_cb"])
        if "csv_crop_use_gpu_cb" in st.session_state:
            values["crop_use_gpu"] = _serialize_session_value(st.session_state["csv_crop_use_gpu_cb"])
        if "csv_crop_remove_zero_padding_cb" in st.session_state:
            values["crop_remove_zero_padding"] = _serialize_session_value(
                st.session_state["csv_crop_remove_zero_padding_cb"]
            )
        if "csv_crop_apply_br_cb" in st.session_state:
            values["crop_apply_br"] = _serialize_session_value(st.session_state["csv_crop_apply_br_cb"])
        if "csv_crop_enabled_cb" in st.session_state:
            values["crop_enabled"] = _serialize_session_value(st.session_state["csv_crop_enabled_cb"])
        if "csv_crop_use_specific_tp_cb" in st.session_state:
            values["crop_use_specific_timepoint"] = _serialize_session_value(
                st.session_state["csv_crop_use_specific_tp_cb"]
            )
        if "csv_crop_tp" in st.session_state:
            values["crop_timepoint"] = _serialize_session_value(int(st.session_state["csv_crop_tp"]) - 1)

    return values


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
        "post_gpu_batch_size",
        "post_zarr_format",
        "post_output_dir_name",
        # OME-Zarr conversion (advanced chunking / compression / sharding)
        "post_chunk_mode",
        "post_full_xy_chunk",
        "post_full_z_chunk",
        "post_compression_backend",
        "post_nvcomp_devices",
        "post_prefetch_readers",
        "post_pyramid_enabled",
        "post_pyramid_levels",
        "post_sharding_enabled",
        "post_shard_z_blocks",
        # Network copy
        "post_network_base",
        "post_copy_workers",
        "post_overwrite",
        # Manifest generation
        "post_manifest_output",
        "post_manifest_format",
        "post_manifest_name",
        "post_manifest_grouping",
        # Manifest artifact inclusion toggles
        "post_include_feature_artifacts",
        "post_include_tracking_artifacts",
        "post_include_classification_artifacts",
        "post_include_performance_report_artifacts",
        "post_include_config_artifacts",
        # Folder selection filters
        "post_include_image_folders",
        "post_include_mask_folders",
        "post_include_image_zarrs",
        "post_include_mask_zarrs",
        # Explicit folder/channel/artifact selections
        "post_selected_tiff_targets",
        "post_selected_zarr_dirs",
        "post_selected_artifact_items",
        "post_selected_channel_indices",
        "post_layer_name_components",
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
        "cls_use_balanced_weights",
        "cls_min_samples_leaf",
        "cls_compare_leaf_sizes",
        "cls_feature_families",
        "cls_pool_project_roots",
        "cls_pool_search_dir",
        # Benchmark tab
        "cls_bench_feature_sets",
        "cls_bench_extra_tables",
        "cls_bench_gold_model",
        "cls_bench_model_type",
        "cls_bench_folds",
        "cls_bench_repeats",
        "cls_bench_seed",
        "cls_bench_merge_classes",
        "cls_bench_output_dir",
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
        "cls_ann_add_timestamp",
        "cls_ann_file_mode",
        "cls_ann_existing_file",
    ]
    return _collect_from_session(keys)


def collect_all_widgets() -> dict[str, str]:
    """Collect all widget values from all processing stages.

    Returns:
        Dictionary of all parameter names to string values.
    """
    all_widgets = {}
    all_widgets.update(collect_io_widgets())
    all_widgets.update(collect_load_data_widgets())
    all_widgets.update(collect_preprocess_widgets())
    all_widgets.update(collect_segment_widgets())
    all_widgets.update(collect_track_widgets())
    all_widgets.update(collect_features_widgets())
    all_widgets.update(collect_postprocessing_widgets())
    all_widgets.update(collect_classification_widgets())
    return all_widgets
