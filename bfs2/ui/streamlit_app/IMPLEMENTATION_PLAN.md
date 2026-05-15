# BFS2 UI Bug Fix Implementation Plan

## Summary of Issues

1. **Settings don't auto-populate from processing_parameters.csv** - UI uses hardcoded defaults instead of CSV values
2. **Incorrect defaults** - denoise_enabled=True (should be False), denoise_eval_mode=slice (should be 3d)
3. **Unwanted UI element** - "or enter CSV path" in load_data.py not in legacy
4. **Missing UI elements** - Many parameters in CSV have no corresponding GUI controls

## Phase 1: Fix Parameter Loading System

### 1.1 Update params.py DEFAULT_PARAMS
- Set `denoise_enabled` to `False`
- Add `denoise_eval_mode` with default `3d`
- Align all defaults with processing_parameters.csv values

### 1.2 Fix Parameter Loading Flow
Current issue: UI reads from session state which uses DEFAULT_PARAMS as fallback
Fix: Ensure CSV is loaded FIRST before any defaults are applied

In `init_params()`:
```python
def init_params() -> dict[str, str]:
    """Initialize parameters from CSV or defaults."""
    csv_path = get_params_csv_path()
    if csv_path.exists():
        # CSV exists - load it directly
        params = load_params_csv(csv_path)
    else:
        # No CSV - create with defaults
        params = ensure_default_params(csv_path)
    st.session_state["params"] = params
    st.session_state["params_csv_path"] = csv_path
    return params
```

## Phase 2: Remove Unwanted UI Elements

### 2.1 load_data.py - Remove "or enter CSV path"
- Remove lines 832-848 (csv_path text_input and load button)
- This was not in legacy version

## Phase 3: Add Missing UI Elements

### 3.1 preprocessing.py - Missing Parameters

**Black Reference (9 missing):**
- blackref_auto_detect (checkbox)
- blackref_nd2_pattern (text input)
- blackref_manual_ch0/ch1/ch2 (text inputs)
- blackref_glob (text input)
- blackref_workers (number input)
- blackref_bigtiff (checkbox)
- blackref_compression (selectbox: zlib|lzw|none)
- blackref_compresslevel (slider 1-9)

**Z-Attenuation (12 missing):**
- zatt_channels (text input)
- zatt_apply_gain (checkbox)
- zatt_z_fit_auto (selectbox)
- zatt_z_boost_min_auto (selectbox)
- zatt_time_edge_trim (number input)
- zatt_time_auto_exp_margin (slider)
- zatt_boost_only_z (checkbox)
- zatt_boost_only_t (checkbox)
- zatt_target_percentile (slider)
- zatt_z_chunk (number input)
- zatt_prepass_fast (checkbox)
- zatt_xy_stride (number input)
- zatt_save_z_fits (checkbox)

**Denoise (10 missing):**
- denoise_input_source (selectbox)
- denoise_norm (selectbox)
- denoise_p_low (number input)
- denoise_p_high (number input)
- denoise_black_offset (number input)
- const_raw_max (number input)
- const_p99 (number input)
- const_out_min (number input)
- const_out_max (number input)
- cp3_python (text input)
- cp3_env_name (text input)

**Raw/Skip (2 missing):**
- raw_workers (number input)
- raw_skip_if_exists (checkbox)

### 3.2 segment.py - Missing Parameters

**Input/Channel (10 missing):**
- seg_input_source (selectbox)
- seg_multichannel_input (checkbox)
- seg_input_channel_handling (selectbox)
- seg_input_channel_axis (number input)
- seg_input_channel_index (number input)
- seg_composite_channel_axis (number input)
- seg_roi_source (selectbox)
- seg_roi_source_channel_index (number input)
- seg_cyto_channel_index (number input)
- seg_nuclei_channel_index (number input)

**Cellpose (2 missing):**
- seg_flow3d_smooth (slider)
- seg_filter_cyto_by_nuclei (checkbox)

**ROI Detection (15 missing):**
- seg_gpu_roi (checkbox)
- seg_enable_merged (checkbox)
- seg_roi_timeout (number input)
- seg_roi_min_size (number input)
- seg_roi_threshold_method (selectbox)
- seg_roi_percentile_value (slider)
- seg_roi_skip_first (checkbox)
- seg_roi_top_z_include_margin (number input)
- seg_save_roi_visualization (checkbox)
- seg_save_roi_binary_mask (checkbox)
- seg_roi_viz_every_n (number input)
- seg_skip_roi_if_slow (checkbox)
- seg_multi_roi_enable (checkbox)
- seg_multi_roi_max_components (number input)
- seg_multi_roi_min_gap_vox (number input)
- seg_multi_roi_open_radius (number input)
- seg_roi_temporal_smoothing (checkbox)
- seg_roi_smoothing_window (number input)

**2D Stitch Preprocessing (13 missing):**
- seg_stitch_stretch_method (selectbox)
- seg_stitch_enable_percentile_stretch (checkbox)
- seg_stitch_percentile_low (slider)
- seg_stitch_percentile_high (slider)
- seg_stitch_noise_floor_enable (checkbox)
- seg_stitch_noise_floor_scale (slider)
- seg_stitch_noise_floor_min (number input)
- seg_stitch_minmax_auto (checkbox)
- seg_stitch_minmax_min (number input)
- seg_stitch_minmax_max (number input)
- seg_stitch_norm3d (checkbox)
- seg_stitch_invert (checkbox)
- seg_stitch_smooth_radius (number input)
- seg_stitch_sharpen_radius (number input)
- seg_stitch_tile_norm_blocksize (number input)
- seg_stitch_tile_norm_smooth3d (number input)

**3D Flow Preprocessing (13 missing):**
- Same as stitch but with seg_flow_* prefix

**Merged Detection (11 missing):**
- seg_merged_volume_threshold (slider)
- seg_merged_z_peak_threshold (number input)
- seg_merged_score_threshold (slider)
- seg_merged_smoothing_sigma (slider)
- seg_merged_peak_height_ratio (slider)
- seg_merged_peak_prominence_ratio (slider)
- seg_merged_peak_distance (number input)
- seg_merged_padding (text input)
- seg_merged_min_overlap_ratio (slider)
- seg_save_merged_analysis (checkbox)
- seg_save_merged_crops (checkbox)
- seg_reseg_batch_size (number input)

**Crop Preprocessing (9 missing):**
- seg_enable_crop_preprocessing (checkbox)
- seg_crop_normalize (checkbox)
- seg_crop_norm3d (checkbox)
- seg_crop_invert (checkbox)
- seg_crop_percentile_low (slider)
- seg_crop_percentile_high (slider)
- seg_crop_sharpen_radius (number input)
- seg_crop_smooth_radius (number input)
- seg_crop_tile_norm_blocksize (number input)
- seg_crop_tile_norm_smooth3d (number input)

**Output/Debug (8 missing):**
- seg_resize_method (selectbox)
- seg_save_individual_slices (checkbox)
- seg_save_3d_masks (checkbox)
- seg_write_async (checkbox)
- seg_io_max_workers (number input)
- seg_verbose_logging (checkbox)
- seg_debug_mode (checkbox)
- seg_save_preprocess_crops (checkbox)
- seg_save_preprocess_seg_crops (checkbox)

### 3.3 features.py - Missing Parameters

**Input/Output (9 missing):**
- feat_mask_pattern (text input)
- feat_t_start (number input)
- feat_t_stop (text input - "auto" or number)
- feat_input_source (selectbox)
- feat_compartments (multiselect)
- feat_mask_pattern_nuclei (text input)
- feat_mask_pattern_nuclei_seg (text input)
- feat_mask_pattern_cyto (text input)
- feat_mask_pattern_cyto_seg (text input)
- feat_out_csv_name (text input)

**Performance (6 missing):**
- feat_workers (number input)
- feat_gpu_slots (number input)
- feat_prefetch (number input)
- feat_channels_threads (number input)
- feat_gpu_mode (selectbox)
- feat_require_gpu (checkbox)
- feat_norm (selectbox)

**CellProfiler Measurements (14 missing):**
- cp_enable_intensity (checkbox)
- cp_enable_sizeshape (checkbox)
- cp_enable_texture (checkbox)
- cp_enable_granularity (checkbox)
- cp_enable_radial_distribution (checkbox)
- cp_enable_radial_zernikes (checkbox)
- cp_enable_zernike (checkbox)
- cp_enable_ferret (checkbox)
- cp_enable_pearson (checkbox)
- cp_enable_manders (checkbox)
- cp_enable_costes (checkbox)
- cp_enable_rwc (checkbox)
- cp_enable_overlap (checkbox)
- cp_enable_neighbors (checkbox)
- cp_use_gpu (checkbox)

### 3.4 track.py - Missing Parameters

**Method/Core (6 missing):**
- track_method (selectbox: overlap|hungarian|hybrid)
- track_max_tracking_distance (number input)
- track_gap_closing (checkbox)
- track_max_gap (number input)
- track_min_overlap_fraction (slider)
- track_dist_weight_in_cost (slider)

**Output (4 missing):**
- track_save_visualization (checkbox)
- track_save_data (checkbox)
- track_save_csv (checkbox)
- track_max_workers (number input)

**Solver (4 missing):**
- track_solver_time_limit (slider)
- track_global_window (number input)
- track_max_jump_factor (slider)
- track_max_z_step (number input or None)

**Debug (4 missing):**
- track_verbose_logging (checkbox)
- track_debug_mode (checkbox)
- track_async_io (checkbox)
- track_io_workers (number input)

**Outlier/Split (2 missing):**
- track_split_on_outlier_step (checkbox)
- track_outlier_k_sigma (slider)

**Post-Filter (8 missing):**
- track_post_filter (checkbox)
- track_post_filter_batch_size (number input)
- track_post_filter_min_track_len (number input)
- track_post_filter_early_tp (number input)
- track_post_filter_max_dpf (slider)
- track_post_filter_max_total (slider)
- track_post_filter_max_area_cv (slider)
- track_post_filter_max_disp_cv (slider)

**Cytoplasm (2 missing):**
- track_relabel_cyto (checkbox)
- track_nuc_cell_enforcement (selectbox)

### 3.5 pipeline.py - Missing Parameters

- pipeline_postprocess_convert (checkbox)
- pipeline_postprocess_network_copy (checkbox)
- pipeline_postprocess_manifest (checkbox)
- pipeline_run_visualize (checkbox)

## Implementation Order

1. **Phase 1.1** - Fix params.py defaults (denoise_enabled=False, denoise_eval_mode=3d)
2. **Phase 1.2** - Fix parameter loading to prioritize CSV over defaults
3. **Phase 2.1** - Remove "or enter CSV path" from load_data.py
4. **Phase 3** - Add missing UI elements to each page:
   - preprocessing.py (~33 parameters)
   - segment.py (~80 parameters)
   - features.py (~29 parameters)
   - track.py (~30 parameters)
   - pipeline.py (4 parameters)

## Estimated Changes

- params.py: ~50 lines modified
- load_data.py: ~20 lines removed
- preprocessing.py: ~300 lines added
- segment.py: ~600 lines added
- features.py: ~200 lines added
- track.py: ~250 lines added
- pipeline.py: ~30 lines added

Total: ~1400+ lines of changes
