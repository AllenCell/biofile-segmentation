# BFS2 Parameter Guide

Every parameter that controls the BFS2 pipeline is defined in
[`bfs2/config/_default_params.py`](https://github.com/AllenCell/biofile-segmentation/blob/main/bfs2/config/_default_params.py)
as the `DEFAULT_PARAMS` list. That module is the canonical schema — it is what
`bfs2/config/params_io.py` reads to seed new project CSVs and to fill in
missing rows on existing CSVs. The `processing_parameters.csv` shipped in the
repo is a sample / working copy, not the schema.

This page is **auto-generated** from `DEFAULT_PARAMS`. If a parameter you care
about isn't here, it isn't in the pipeline yet.

- **Format**: `Parameter, Value, Stage, Description` (per `PARAMS_COLUMNS`)
- **Source of truth**: edit `bfs2/config/_default_params.py`, then regenerate
  via `python scripts/gen_param_docs.py`
- **Drift protection**: the pre-commit hook runs `--check` and blocks edits to
  the defaults that haven't been re-rendered into this page

Parameters are grouped by pipeline stage in the tables below.

<!-- BEGIN GENERATED PARAMS -->

_Total parameters: **579** — io: 19, preprocessing: 72, denoise: 30, segment: 173, track: 54, features: 67, analytics: 3, visualization: 50, classification: 20, debug: 3, general: 1, load_data: 23, metadata: 4, pipeline: 11, plugins: 1, postprocess: 47, state: 1_

## I/O & Input Selection

_19 parameter(s) in stage `io`._

| Parameter | Default | Description |
|---|---|---|
| `raw` | `_(empty)_` | Path to raw image file or directory |
| `input_mode` | `Single Path` | Input mode: Single Path or CSV File of Paths |
| `project_root` | `_(empty)_` | Root folder for outputs |
| `scene` | `_(empty)_` | Scene selection (name, index, range, or 'all') |
| `tp_range` | `_(empty)_` | Timepoint range (e.g., '1-10' or '5') |
| `nuclei_channel_index` | `_(empty)_` | Nuclei channel index (set in Load Data) |
| `nuclei_channel_index_secondary` | `-1` | Second nuclei channel index for dual H2B experiments (-1 = disabled) |
| `cyto_channel_index` | `_(empty)_` | Cytoplasm channel index (set in Load Data) |
| `bf_channel_index` | `_(empty)_` | Brightfield channel index for label-free prediction (set in Load Data) |
| `channel_count` | `0` | Number of channels in raw data |
| `br_path` | `_(empty)_` | Path to black reference file |
| `file_list_csv` | `_(empty)_` | Path to file list CSV for multi-file mode |
| `ch0_name` | `_(empty)_` | Channel 0 name |
| `ch1_name` | `_(empty)_` | Channel 1 name |
| `ch2_name` | `_(empty)_` | Channel 2 name |
| `ch3_name` | `_(empty)_` | Channel 3 name |
| `channels_to_process` | `all` | Channels to process (comma-separated or 'all') |
| `tiff_scene_layout` | `auto` | TIFF-folder scene layout: auto, single_scene, flat_multi_scene, subdir_per_scene |
| `tiff_filename_regex` | `_(empty)_` | Custom regex for TIFF filename parsing (empty = use named_groups_STC preset) |

## Preprocessing

_72 parameter(s) in stage `preprocessing`._

| Parameter | Default | Description |
|---|---|---|
| `nuclei_merge_enabled` | `False` | Merge two nuclei channels into a synthetic channel after preprocessing |
| `nuclei_merge_method` | `sum` | Method to merge nuclei channels: sum \| max \| mean |
| `debug_mode_preproc` | `False` | Enable debug mode for preprocessing |
| `blackref_enabled` | `False` | Enable black reference correction |
| `blackref_mode` | `offset` | Mode: offset or image |
| `blackref_channels` | `all` | Channels to correct (comma-separated or 'all') |
| `blackref_pixel_offset` | `100` | Fixed pixel offset value |
| `blackref_auto_detect` | `True` | Auto-detect BR files |
| `blackref_nd2_pattern` | `*_BR*` | BR file glob pattern |
| `blackref_save_projections` | `True` | Save median-projected BR images |
| `blackref_skip_if_exists` | `True` | Skip if output exists |
| `zatt_enabled` | `False` | Enable z-attenuation correction |
| `zatt_use_gpu` | `True` | Use GPU acceleration |
| `zatt_z_model` | `exp` | Z model: exp, ma, none |
| `zatt_z_fit_auto` | `max_hi` | Z fit detection: none, max_hi, max_stat |
| `zatt_time_model` | `auto` | Time model: auto, exp, ma, none |
| `zatt_time_window` | `7` | Moving average window |
| `zatt_max_gain` | `10.0` | Maximum allowed gain factor |
| `zatt_boost_only` | `True` | Only boost (never attenuate) |
| `zatt_save_plots` | `True` | Save diagnostic plots |
| `zatt_save_fits` | `True` | Save fit data |
| `zatt_skip_if_exists` | `True` | Skip if output exists |
| `zatt_regenerate_plots_only` | `False` | Only regenerate diagnostic plots without reprocessing |
| `zatt_channels` | `all` | Channels to correct (comma-separated or 'all') |
| `zatt_apply_gain` | `True` | Apply gain correction |
| `zatt_z_boost_min_auto` | `fit_start` | Z boost min detection: none, max_hi, max_stat, fit_start |
| `zatt_time_edge_trim` | `3` | Trim edge timepoints |
| `zatt_time_auto_exp_margin` | `0.98` | Auto-exposure margin (0.98 = exp must be 2% better) |
| `zatt_boost_only_z` | `True` | Boost only Z (not time) |
| `zatt_boost_only_t` | `True` | Boost only time (not Z) |
| `zatt_target_percentile` | `60.0` | Target percentile for normalization |
| `zatt_z_chunk` | `32` | Z chunking for processing |
| `zatt_prepass_fast` | `True` | Fast prepass mode |
| `zatt_xy_stride` | `16` | XY stride for sampling |
| `zatt_save_z_fits` | `True` | Save Z fit data separately |
| `zatt_nz_samples` | `5` | Number of Z samples for prepass |
| `zatt_full_xy_stride` | `2` | XY stride for full pass stats |
| `zatt_z_apply_chunk` | `16` | Z chunk size for apply step |
| `zatt_safety_headroom` | `0.98` | Anti-clip safety headroom |
| `zatt_snr_lo_q` | `16.0` | SNR low quantile |
| `zatt_snr_hi_q` | `84.0` | SNR high quantile |
| `zatt_stream_write` | `True` | Stream write output |
| `zatt_read_memmap` | `True` | Use memory mapping for reads |
| `zatt_tiff_compress` | `True` | Compress output TIFFs |
| `label_free_enabled` | `False` | Enable label-free prediction from brightfield |
| `label_free_backend` | `pytorch` | Label-free inference backend (pytorch or tensorrt) |
| `label_free_model_dir` | `models/labelfree` | Directory containing label-free model subdirectories |
| `lf_roi_size` | `_(empty)_` | Label-free inference patch size (e.g., 32,256,256). Empty = use model config default. |
| `lf_sw_batch_size` | `4` | Sliding window batch size for label-free inference (higher = faster TRT, more VRAM) |
| `lf_overlap` | `0.25` | Sliding window overlap ratio (0.0-0.5, higher = better stitching, slower) |
| `lf_model_variant` | `_(empty)_` | Label-free model variant name (e.g., Nikon_40x_WI_case0) |
| `lf_model_variant_path` | `_(empty)_` | Full resolved path to label-free model variant directory (for provenance) |
| `lf_nuclei_ckpt_path` | `_(empty)_` | Full path to nuclei label-free model checkpoint (for provenance) |
| `lf_cell_ckpt_path` | `_(empty)_` | Full path to cell label-free model checkpoint (for provenance) |
| `lf_nuclei_channel_index` | `_(empty)_` | Virtual channel index for label-free nuclei (auto-set) |
| `lf_cell_channel_index` | `_(empty)_` | Virtual channel index for label-free cell (auto-set) |
| `lf_rescale_mode` | `dynamic` | Label-free rescaling method: dynamic (percentile) or constant (user-set thresholds) |
| `lf_ch0_out_min` | `0.0` | Label-free nuclei (ch0) output float min threshold |
| `lf_ch0_out_max` | `1.0` | Label-free nuclei (ch0) output float max threshold |
| `lf_ch1_out_min` | `0.0` | Label-free cell (ch1) output float min threshold |
| `lf_ch1_out_max` | `1.0` | Label-free cell (ch1) output float max threshold |
| `save_raw` | `False` | Save raw TIFFs |
| `raw_skip_if_exists` | `True` | Skip raw extraction if exists |
| `io_workers` | `4` | I/O workers for downloads/file operations (optimal: 4 for ND2) |
| `cpu_workers` | `8` | CPU workers for black ref/z-attenuation |
| `gpu_workers` | `2` | GPU workers for denoising |
| `gpu_device` | `0` | Primary GPU device ID |
| `gpu_devices` | `0` | GPU device IDs (comma-separated) |
| `gpu_slots_per_device` | `1` | Max concurrent GPU tasks per device |
| `gpu_auto_tune` | `True` | Auto-tune GPU slots per device |
| `parallel_scenes` | `4` | Scenes to process in parallel per stage (higher = more memory) |
| `intensity_sample_count` | `5` | Timepoints to sample for intensity analysis |

## Denoising (Cellpose 3)

_30 parameter(s) in stage `denoise`._

| Parameter | Default | Description |
|---|---|---|
| `denoise_enabled` | `False` | Run CP3 denoising |
| `denoise_model` | `denoise_cyto3` | Denoise model name |
| `denoise_method` | `dynamic` | Rescaling method: dynamic or constant |
| `denoise_eval_mode` | `3d` | Evaluation mode: slice or 3d |
| `denoise_norm` | `percentile` | Normalization: none, minmax, percentile |
| `denoise_p_low` | `1.0` | Lower percentile |
| `denoise_p_high` | `99.0` | Upper percentile |
| `denoise_channels` | `0` | Channels to denoise |
| `denoise_skip_if_exists` | `True` | Skip if output exists |
| `denoise_use_gpu` | `True` | Use GPU for denoising |
| `denoise_input_source` | `raw` | Input source: raw, blackref_corrected, zatt_corrected, custom |
| `denoise_input_path` | `_(empty)_` | Custom input path (used when input_source=custom) |
| `denoise_black_offset` | `0` | Black offset value |
| `denoise_save_raw` | `False` | Save raw alongside denoised |
| `cp3_python` | `_(empty)_` | Cellpose 3 Python executable path (takes priority) |
| `cp3_env_name` | `bfs2-cp3` | Environment name for CP3 |
| `cp3_env_type` | `venv` | Environment type: conda, uv, or venv |
| `cp3_env_path` | `_(empty)_` | Path to venv/uv environment (if not using conda) |
| `const_ch0_raw_max` | `2000` | Ch0 input raw max for [0,1] scaling |
| `const_ch0_out_min` | `0.0` | Ch0 float threshold: values below become 0 |
| `const_ch0_out_max` | `1.0` | Ch0 float threshold: maps to 65535 |
| `const_ch1_raw_max` | `2000` | Ch1 input raw max for [0,1] scaling |
| `const_ch1_out_min` | `0.0` | Ch1 float threshold: values below become 0 |
| `const_ch1_out_max` | `1.0` | Ch1 float threshold: maps to 65535 |
| `const_ch2_raw_max` | `2000` | Ch2 input raw max for [0,1] scaling |
| `const_ch2_out_min` | `0.0` | Ch2 float threshold: values below become 0 |
| `const_ch2_out_max` | `1.0` | Ch2 float threshold: maps to 65535 |
| `const_ch3_raw_max` | `2000` | Ch3 input raw max for [0,1] scaling |
| `const_ch3_out_min` | `0.0` | Ch3 float threshold: values below become 0 |
| `const_ch3_out_max` | `1.0` | Ch3 float threshold: maps to 65535 |

## Segmentation (Cellpose 4)

_173 parameter(s) in stage `segment`._

| Parameter | Default | Description |
|---|---|---|
| `seg_nuclei_input_source` | `Raw Denoised` | Input source for nuclei segmentation (denoised for fluorescent) |
| `seg_cell_input_source` | `Fixed Offset Corrected` | Input source for cell segmentation (non-denoised for brightfield) |
| `seg_structure_enable` | `False` | Enable structure segmentation (Nellie) |
| `seg_structure_input_source` | `Raw (no preprocessing)` | Input source for structure segmentation |
| `seg_structure_channel_index` | `0` | Channel index for structure segmentation input |
| `seg_nellie_label_level` | `organelle` | Nellie label level: organelle, branch |
| `seg_nellie_device` | `auto` | Nellie execution backend: auto, cpu, gpu |
| `seg_nellie_low_memory` | `False` | Use Nellie low-memory execution paths |
| `seg_nellie_max_chunk_voxels` | `1000000` | Maximum voxels per Nellie low-memory chunk |
| `seg_nellie_filter_remove_edges` | `False` | Aggressively zero edge responses in Nellie filter |
| `seg_nellie_filter_min_radius_um` | `0.25` | Minimum Frangi structure radius in micrometers |
| `seg_nellie_filter_max_radius_um` | `1.0` | Maximum Frangi structure radius in micrometers |
| `seg_nellie_filter_alpha_sq` | `0.5` | Nellie Frangi alpha_sq parameter |
| `seg_nellie_filter_beta_sq` | `0.5` | Nellie Frangi beta_sq parameter |
| `seg_nellie_filter_frob_thresh` | `_(empty)_` | Optional fixed Nellie Frangi Frobenius threshold |
| `seg_nellie_filter_frob_thresh_division` | `2.0` | Division factor for Nellie auto Frobenius threshold |
| `seg_nellie_filter_max_threshold_samples` | `1000000` | Maximum samples for Nellie filter threshold estimation |
| `seg_nellie_label_threshold` | `_(empty)_` | Optional fixed threshold for Nellie labelling |
| `seg_nellie_label_otsu_thresh_intensity` | `False` | Use Otsu intensity thresholding in Nellie labelling |
| `seg_nellie_label_chunk_z` | `_(empty)_` | Optional Z chunk size for Nellie labelling |
| `seg_nellie_label_flush_interval` | `1` | How often Nellie flushes label memmaps to disk |
| `seg_nellie_label_min_radius_um` | `0.25` | Minimum object radius kept after Nellie labelling |
| `seg_nellie_label_threshold_sampling_pixels` | `1000000` | Maximum sampled pixels for Nellie label threshold estimation |
| `seg_nellie_label_histogram_nbins` | `256` | Histogram bins for Nellie label threshold estimation |
| `seg_nellie_network_min_radius_um` | `0.20` | Minimum radius for Nellie network analysis |
| `seg_nellie_network_max_radius_um` | `1.0` | Maximum radius for Nellie network analysis |
| `seg_run_nuclei` | `True` | Run nuclei segmentation |
| `seg_run_cyto` | `False` | Run cell segmentation |
| `seg_lf_nuclei` | `False` | Segment label-free nuclei channel |
| `seg_lf_cell` | `False` | Segment label-free cell channel |
| `seg_downsample` | `2` | Downsample factor |
| `seg_batch_size` | `32` | Batch size for inference |
| `seg_batch_workers` | `1` | Parallel workers for batch processing |
| `seg_roi_enable` | `True` | Enable ROI detection |
| `seg_use_gpu` | `True` | Use GPU for Cellpose segmentation |
| `seg_gpu_device` | `auto` | Primary GPU device ID |
| `seg_gpu_devices` | `auto` | GPU device IDs (comma-separated, or 'auto' for all) |
| `seg_gpu_slots_per_device` | `1` | Max concurrent segmentation tasks per GPU |
| `seg_gpu_auto_tune` | `True` | Auto-tune segmentation GPU slots |
| `seg_use_tensorrt` | `False` | Use TensorRT optimization for faster Cellpose inference |
| `seg_compile_model` | `False` | Use torch.compile with max-autotune (ignored if TRT enabled) |
| `seg_use_bfloat16` | `False` | Use bfloat16 precision for TRT engine (vs fp16) |
| `seg_generate_performance_report` | `False` | Generate performance report CSV after segmentation |
| `seg_obj_filtering` | `False` | Enable object filtering |
| `seg_min_z_slices` | `4` | Minimum Z slices per object |
| `seg_min_object_volume` | `5000` | Minimum object volume |
| `seg_relabel_mode` | `cell_by_nuclei` | Mask relabeling: cell_by_nuclei, nuclei_by_cell, none |
| `seg_boundary_mode` | `none` | Nuclei boundary handling: shave, reassign, none |
| `seg_keep_unmatched` | `False` | Keep cells without nuclei overlap (assign new IDs) |
| `seg_ensure_sequential` | `True` | Relabel masks to sequential IDs for CellProfiler |
| `seg_filter_cyto_by_nuclei` | `False` | Filter cell masks by nuclei overlap |
| `seg_anisotropy_override` | `false` | Override auto-calculated anisotropy ratio |
| `seg_anisotropy_override_value` | `1.0` | Explicit anisotropy ratio value when override enabled |
| `seg_model_nuc` | `_(empty)_` | Cellpose nuclei model: absolute path to a custom weights file, a built-in name (cpsam, cpsam_v2, cpdino, cpdino-vitb), or empty for the built-in 'cpsam' default |
| `seg_nuclei_method` | `2d_stitched` | Nuclei segmentation method: 2d_stitched, 3d_flows |
| `seg_nuclei_flow_threshold` | `0.4` | Nuclei flow threshold |
| `seg_nuclei_cellprob_threshold` | `0.0` | Nuclei cell probability threshold |
| `seg_nuclei_flow3d_smooth_z` | `3.0` | Nuclei 3D flow smoothing Z-axis |
| `seg_nuclei_flow3d_smooth_xy` | `0.0` | Nuclei 3D flow smoothing XY-axis |
| `seg_nuclei_min_size` | `1000` | Nuclei minimum size (voxels) |
| `seg_nuclei_stitch_threshold` | `0.5` | Nuclei stitch threshold for 2D stitching |
| `seg_model_cyto` | `_(empty)_` | Cellpose cell model: absolute path to a custom weights file, a built-in name (cpsam, cpsam_v2, cpdino, cpdino-vitb), or empty for the built-in 'cpsam' default |
| `seg_cell_method` | `2d_stitched` | Cell segmentation method: 2d_stitched, 3d_flows |
| `seg_cell_flow_threshold` | `0.4` | Cell flow threshold |
| `seg_cell_cellprob_threshold` | `0.0` | Cell probability threshold |
| `seg_cell_flow3d_smooth_z` | `3.0` | Cell 3D flow smoothing Z-axis |
| `seg_cell_flow3d_smooth_xy` | `0.0` | Cell 3D flow smoothing XY-axis |
| `seg_cell_min_size` | `2000` | Cell minimum size (voxels) |
| `seg_cell_stitch_threshold` | `0.5` | Cell stitch threshold for 2D stitching |
| `seg_nuclei_2d_stretch_method` | `Percentile Stretch` | Nuclei 2D contrast stretch method |
| `seg_nuclei_2d_enable_percentile_stretch` | `True` | Nuclei 2D enable percentile stretch |
| `seg_nuclei_2d_percentile_low` | `1.0` | Nuclei 2D percentile low |
| `seg_nuclei_2d_percentile_high` | `90.0` | Nuclei 2D percentile high |
| `seg_nuclei_2d_norm3d` | `True` | Nuclei 2D normalize across 3D volume |
| `seg_nuclei_2d_invert` | `False` | Nuclei 2D invert intensity |
| `seg_nuclei_3d_stretch_method` | `Percentile Stretch` | Nuclei 3D contrast stretch method |
| `seg_nuclei_3d_enable_percentile_stretch` | `True` | Nuclei 3D enable percentile stretch |
| `seg_nuclei_3d_percentile_low` | `1.0` | Nuclei 3D percentile low |
| `seg_nuclei_3d_percentile_high` | `90.0` | Nuclei 3D percentile high |
| `seg_nuclei_3d_norm3d` | `True` | Nuclei 3D normalize across volume |
| `seg_nuclei_3d_invert` | `False` | Nuclei 3D invert intensity |
| `seg_cell_2d_stretch_method` | `Percentile Stretch` | Cell 2D contrast stretch method |
| `seg_cell_2d_enable_percentile_stretch` | `True` | Cell 2D enable percentile stretch |
| `seg_cell_2d_percentile_low` | `1.0` | Cell 2D percentile low |
| `seg_cell_2d_percentile_high` | `90.0` | Cell 2D percentile high |
| `seg_cell_2d_norm3d` | `True` | Cell 2D normalize across 3D volume |
| `seg_cell_2d_invert` | `False` | Cell 2D invert intensity |
| `seg_cell_3d_stretch_method` | `Percentile Stretch` | Cell 3D contrast stretch method |
| `seg_cell_3d_enable_percentile_stretch` | `True` | Cell 3D enable percentile stretch |
| `seg_cell_3d_percentile_low` | `1.0` | Cell 3D percentile low |
| `seg_cell_3d_percentile_high` | `90.0` | Cell 3D percentile high |
| `seg_cell_3d_norm3d` | `True` | Cell 3D normalize across volume |
| `seg_cell_3d_invert` | `False` | Cell 3D invert intensity |
| `seg_roi_source` | `auto` | ROI source: auto, nuclei, cyto, channel |
| `seg_roi_source_channel_index` | `0` | Channel index for ROI detection |
| `seg_roi_threshold_method` | `robust` | ROI threshold method: robust, otsu, percentile, manual |
| `seg_roi_percentile_value` | `85.0` | ROI percentile threshold value |
| `seg_roi_padding` | `5,8,8` | ROI padding (z,y,x pixels) |
| `seg_roi_min_size` | `1000` | Minimum ROI size (voxels) |
| `seg_roi_timeout` | `300` | ROI detection timeout (seconds) |
| `seg_roi_top_z_include_margin` | `5` | Include margin at top Z |
| `seg_skip_roi_if_slow` | `True` | Skip ROI if too slow |
| `seg_gpu_roi` | `True` | Use GPU for ROI detection |
| `seg_save_roi_visualization` | `False` | Save ROI visualization images |
| `seg_save_roi_binary_mask` | `False` | Save ROI binary masks |
| `seg_roi_viz_every_n` | `10` | ROI viz frequency (every N slices) |
| `seg_multi_roi_enable` | `False` | Enable multi-ROI (multiple disconnected regions) |
| `seg_multi_roi_max_components` | `5` | Maximum ROI components |
| `seg_multi_roi_min_gap_vox` | `50` | Minimum gap between ROIs (voxels) |
| `seg_multi_roi_open_radius` | `3` | Morphological opening radius |
| `seg_roi_temporal_smoothing` | `False` | Smooth ROI across time |
| `seg_roi_smoothing_window` | `3` | Temporal smoothing window size |
| `seg_stitch_percentile_low` | `1.0` | Stitched method percentile low |
| `seg_stitch_percentile_high` | `90.0` | Stitched method percentile high |
| `seg_stitch_norm3d` | `True` | Stitched method normalize 3D |
| `seg_stitch_invert` | `False` | Stitched method invert intensity |
| `seg_stitch_stretch_method` | `Percentile Stretch` | Stitched method stretch type |
| `seg_stitch_enable_percentile_stretch` | `True` | Stitched method enable stretch |
| `seg_stitch_noise_floor_enable` | `False` | Stitched method noise floor |
| `seg_stitch_noise_floor_value` | `0.0` | Stitched method noise floor value |
| `seg_flow_percentile_low` | `1.0` | 3D flows percentile low |
| `seg_flow_percentile_high` | `90.0` | 3D flows percentile high |
| `seg_flow_norm3d` | `True` | 3D flows normalize 3D |
| `seg_flow_invert` | `False` | 3D flows invert intensity |
| `seg_flow_stretch_method` | `Percentile Stretch` | 3D flows stretch type |
| `seg_flow_enable_percentile_stretch` | `True` | 3D flows enable stretch |
| `seg_flow_noise_floor_enable` | `False` | 3D flows noise floor |
| `seg_flow_noise_floor_value` | `0.0` | 3D flows noise floor value |
| `seg_flow3d_smooth` | `2.0` | 3D flow smoothing factor |
| `seg_enable_merged` | `False` | Enable merged cell detection |
| `seg_merged_threshold` | `2.0` | Merged detection volume threshold |
| `seg_merged_min_volume` | `5000` | Minimum volume for merge check |
| `seg_merged_max_volume` | `100000` | Maximum volume for merge check |
| `seg_merged_reseg_method` | `watershed` | Re-segmentation method: watershed, cellpose |
| `seg_merged_volume_threshold` | `2.0` | Volume threshold ratio for merge detection |
| `seg_merged_z_peak_threshold` | `2` | Z-axis peak threshold for merge detection |
| `seg_merged_score_threshold` | `0.4` | Detection score threshold |
| `seg_merged_smoothing_sigma` | `1.0` | Smoothing sigma for intensity profile |
| `seg_merged_peak_height_ratio` | `0.15` | Minimum peak height ratio |
| `seg_merged_peak_prominence_ratio` | `0.1` | Minimum peak prominence ratio |
| `seg_merged_peak_distance` | `4` | Minimum peak distance in Z |
| `seg_merged_padding` | `1,1,1` | ROI padding for re-segmentation (z,y,x) |
| `seg_merged_min_overlap_ratio` | `0.5` | Minimum overlap ratio for merge assignment |
| `seg_reseg_batch_size` | `16` | Batch size for re-segmentation |
| `seg_nuclei_normalize` | `True` | Normalize 3D volume for nuclei |
| `seg_nuclei_niter` | `0` | Cellpose iterations for nuclei (0=auto) |
| `seg_cell_normalize` | `True` | Normalize 3D volume for cells |
| `seg_cell_niter` | `0` | Cellpose iterations for cells (0=auto) |
| `seg_enable_crop_preprocessing` | `True` | Enable crop preprocessing for re-segmentation |
| `seg_crop_percentile_low` | `1.0` | Crop percentile low for contrast stretch |
| `seg_crop_percentile_high` | `90.0` | Crop percentile high for contrast stretch |
| `seg_crop_normalize` | `True` | Normalize crop for re-segmentation |
| `seg_crop_norm3d` | `True` | Normalize crop across 3D volume |
| `seg_crop_invert` | `False` | Invert crop intensity for re-segmentation |
| `seg_crop_sharpen_radius` | `0` | Sharpen radius for crop preprocessing |
| `seg_crop_smooth_radius` | `0` | Smooth radius for crop preprocessing |
| `seg_crop_tile_norm_blocksize` | `0` | Tile normalization block size for crop preprocessing |
| `seg_save_merged_analysis` | `True` | Save merged cell analysis data |
| `seg_save_merged_crops` | `True` | Save merged cell crop images |
| `seg_use_cropped` | `False` | Use cropped data for segmentation |
| `seg_workers` | `4` | Parallel workers for segmentation |
| `seg_io_max_workers` | `4` | I/O worker threads |
| `seg_write_async` | `True` | Async mask writing |
| `seg_save_individual_slices` | `False` | Save individual 2D slices |
| `seg_save_3d_masks` | `True` | Save 3D mask volumes |
| `seg_use_gpu_filtering` | `True` | Use GPU for mask filtering |
| `seg_resize_method` | `nearest` | Mask resize method: nearest, linear |
| `seg_skip_if_exists` | `False` | Skip if output exists |
| `seg_verbose_logging` | `False` | Verbose logging |
| `seg_debug_mode` | `False` | Debug mode |
| `seg_save_preprocess_crops` | `False` | Save preprocessed crops |
| `seg_save_preprocess_seg_crops` | `False` | Save segmentation masks at preprocessed crop resolution |
| `seg_output_folder` | `_(empty)_` | Custom output folder |

## Tracking

_54 parameter(s) in stage `track`._

| Parameter | Default | Description |
|---|---|---|
| `track_method` | `hybrid` | Method: overlap, hungarian, hybrid |
| `track_search_radius` | `auto` | Search radius (auto or pixels) |
| `track_search_radius_um` | `25.0` | Search radius in micrometers (physical units) |
| `track_max_gap_dist` | `100.0` | Max gap closing distance (pixels) |
| `track_max_gap_dist_um` | `50.0` | Max gap closing distance in micrometers (physical units) |
| `track_physical_units` | `False` | Use physical units (µm) instead of pixels |
| `track_masks_folder` | `_(empty)_` | Input mask folder for tracking |
| `track_mask_channel_index` | `_(empty)_` | Channel index filter for selected tracking mask source |
| `track_max_tracking_distance` | `50.0` | Max tracking distance |
| `track_mitosis_detection` | `True` | Enable mitosis detection |
| `track_gap_closing` | `True` | Enable gap closing |
| `track_max_gap` | `3` | Maximum gap length |
| `track_gap_frames` | `2` | Max frames to skip when linking |
| `track_anisotropy` | `True` | Enable anisotropy correction |
| `track_size_weight` | `0.0` | Weight for size similarity in cost function |
| `track_motion_weight` | `0.0` | Weight for motion prediction in cost function |
| `track_global_window` | `5` | Global tracking window size |
| `track_max_jump_factor` | `1.8` | Max jump multiplier for search radius |
| `track_max_z_step` | `10` | Max Z movement per frame (µm). Converted to voxels using voxel_z_um. |
| `track_dist_weight_in_cost` | `0.03` | Distance weight in cost function |
| `track_min_overlap_fraction` | `0.05` | Minimum overlap fraction for linking |
| `track_split_on_outlier_step` | `True` | Split tracks on outlier steps |
| `track_outlier_k_sigma` | `3.0` | Outlier detection threshold (sigma) |
| `phenotype_split` | `False` | Enable phenotype-based track splitting using classifier predictions |
| `phenotype_split_predictions` | `_(empty)_` | Path to predictions CSV (auto-detected from classify stage if empty) |
| `phenotype_split_transitions` | `_(empty)_` | Phenotype transitions that trigger splits (e.g. mitotic:interphase) |
| `phenotype_split_confidence` | `0.5` | Minimum prediction confidence for phenotype splitting |
| `track_allow_division` | `True` | Enable tracking of dividing cells |
| `track_min_length` | `3` | Minimum track length (frames) |
| `track_max_length` | `0` | Maximum track length (0=unlimited) |
| `track_min_displacement` | `0.0` | Minimum total displacement (pixels) |
| `track_max_displacement` | `0.0` | Maximum total displacement (0=unlimited) |
| `track_start_before` | `0` | Must start before this frame (0=disabled) |
| `track_end_after` | `0` | Must end after this frame (0=disabled) |
| `track_max_gap_frac` | `0.2` | Max fraction of track that can be gaps |
| `track_remove_edge` | `True` | Remove tracks touching image edges |
| `track_remove_incomplete` | `False` | Remove tracks not spanning full series |
| `track_remove_div_artifacts` | `True` | Remove short daughter tracks |
| `track_use_gpu` | `True` | GPU acceleration for tracking |
| `track_gpu_device` | `auto` | GPU device ID |
| `track_gpu_devices` | `auto` | GPU device IDs (comma-separated, or 'auto' for all) |
| `track_gpu_slots_per_device` | `1` | Max concurrent tracking tasks per GPU |
| `track_gpu_auto_tune` | `True` | Auto-tune tracking GPU slots |
| `track_workers` | `8` | Worker threads for tracking |
| `track_output_format` | `csv` | Output format: parquet, csv, hdf5 |
| `track_skip_existing` | `False` | Skip if tracking output exists |
| `track_debug` | `False` | Debug mode for tracking |
| `track_save_visualization` | `True` | Save tracking visualizations |
| `track_save_data` | `True` | Save tracking data files |
| `track_save_csv` | `True` | Save tracking CSV output |
| `track_verbose_logging` | `False` | Verbose logging |
| `track_debug_mode` | `False` | Debug mode |
| `track_async_io` | `True` | Async I/O operations |
| `track_io_workers` | `4` | I/O worker threads |

## Feature Extraction

_67 parameter(s) in stage `features`._

| Parameter | Default | Description |
|---|---|---|
| `feat_gpu_basic_enabled` | `True` | Enable GPU basic measurements (fast intensity stats) |
| `feat_basic_metrics` | `voxels,int_mean,int_std` | GPU intensity statistics to compute |
| `feat_position_metrics` | `centroid,bbox` | Position metrics: centroid, bbox |
| `feat_gpu_metrics` | `gpu_volume,int_mean` | GPU metrics to compute (legacy) |
| `feat_channels` | `0` | Channels to measure |
| `feat_all_timepoints` | `true` | Process all timepoints |
| `feat_start_tp` | `0` | Start timepoint |
| `feat_end_tp` | `-1` | End timepoint (-1=all) |
| `feat_tp_step` | `1` | Timepoint step interval |
| `feat_workers` | `2` | CPU worker processes |
| `feat_gpu_slots` | `2` | Concurrent GPU slots |
| `feat_gpu_auto_tune` | `True` | Auto-tune feature GPU slot count |
| `feat_input_source` | `_(empty)_` | Input source directory for feature extraction |
| `feat_masks_selected` | `_(empty)_` | Selected mask directories (comma-separated) |
| `feat_all_channels` | `true` | Extract features from all channels |
| `feat_selected_channels` | `_(empty)_` | Selected channel names (comma-separated) |
| `feat_selected_channel_indices` | `_(empty)_` | Selected channel indices (comma-separated) |
| `feat_normalize_channel` | `True` | Normalize intensity values per channel |
| `feat_channel_prefix` | `True` | Prefix feature names with channel name |
| `feat_cp_enabled` | `False` | Enable CellProfiler measurements |
| `cp_use_gpu` | `True` | Use GPU for CellProfiler measurements |
| `cp_enable_intensity` | `True` | CP: Intensity statistics (mean, std, quartiles) |
| `cp_enable_sizeshape` | `True` | CP: Size and shape morphology |
| `cp_enable_texture` | `False` | CP: Haralick texture (GLCM) - slow |
| `cp_enable_granularity` | `False` | CP: Granularity spectrum |
| `cp_enable_radial_distribution` | `False` | CP: Radial intensity distribution |
| `cp_enable_radial_zernikes` | `False` | CP: Radial Zernike descriptors |
| `cp_enable_zernike` | `False` | CP: Zernike shape moments |
| `cp_enable_ferret` | `False` | CP: Feret diameter (caliper) |
| `cp_enable_neighbors` | `False` | CP: Neighbor relationships (touching) |
| `cp_enable_overlap` | `False` | CP: Object overlap metrics |
| `cp_enable_pearson` | `False` | CP: Pearson correlation (colocalization) |
| `cp_enable_manders` | `False` | CP: Manders coefficients (colocalization) |
| `cp_enable_costes` | `False` | CP: Costes correlation (colocalization) |
| `cp_enable_rwc` | `False` | CP: Rank-weighted colocalization |
| `cp_texture_scales` | `3` | CP: Texture distance scales |
| `cp_texture_gray_levels` | `256` | CP: Texture gray level quantization |
| `cp_granularity_subsample` | `0.25` | CP: Granularity subsampling factor |
| `cp_granularity_element_size` | `10` | CP: Granularity structuring element size |
| `cp_granularity_spectrum_length` | `16` | CP: Granularity spectrum bins |
| `cp_zernike_degree` | `9` | CP: Maximum Zernike polynomial degree |
| `cp_zernike_3d_mode` | `projections` | CP: 3D Zernike mode (projections or full3d) |
| `cp_radial_bin_count` | `4` | CP: Number of radial bins |
| `cp_radial_scaled` | `True` | CP: Scale radial bins to object size |
| `cp_sizeshape_advanced` | `True` | CP: Calculate advanced moments (Hu) |
| `cp_sizeshape_new_features` | `True` | CP: Include features not in CellProfiler 4 |
| `cp_coloc_threshold` | `15` | CP: Colocalization threshold percentile |
| `cp_neighbor_mask` | `Same as primary` | Mask for neighbor detection |
| `cp_neighbor_distance_method` | `Adjacent (touching)` | Neighbor detection method |
| `cp_neighbor_expand_distance` | `5` | Neighbor expansion distance (pixels) |
| `cp_neighbor_mask_path` | `_(empty)_` | Relative path to neighbor detection mask directory |
| `cp_neighbor_mask_pattern` | `_(empty)_` | Glob pattern for neighbor mask files |
| `feat_mask_type` | `nuclei` | Mask compartment type: nuclei, cytoplasm, cell |
| `feat_compartment_encoding` | `Column prefix (nuclei_Area, cyto_Area)` | Multi-compartment column encoding |
| `feature_output_format` | `parquet` | Output format: parquet, csv, hdf5 |
| `feat_output_add_timestamp` | `False` | Add timestamp to output filename |
| `feat_split_tp` | `False` | Split output by timepoint |
| `feat_split_scene` | `False` | Split output by scene |
| `feat_include_meta` | `True` | Include metadata columns |
| `feat_physical_units` | `True` | Convert to physical units (um) |
| `feature_use_gpu` | `True` | Use GPU acceleration |
| `feat_gpu_device` | `auto` | GPU device IDs (comma-separated, or 'auto' for all) |
| `feat_gpu_batch` | `10000` | Objects per GPU batch |
| `feat_clear_cache` | `True` | Clear GPU cache per timepoint |
| `feat_io_workers` | `4` | I/O workers |
| `feat_compute_workers` | `8` | Compute workers |
| `feat_prefetch` | `16` | Prefetch queue size |

## Analytics

_3 parameter(s) in stage `analytics`._

| Parameter | Default | Description |
|---|---|---|
| `analytics_catalog_dir` | `_(empty)_` | Override location for the global feature catalog (default: ~/.bfs2/catalog) |
| `analytics_auto_register` | `True` | Auto-register feature runs to the catalog after run_features() completes |
| `analytics_default_union_mode` | `by_name` | DuckDB union mode for cross-run aggregation: all \| by_name \| intersect |

## Visualization

_50 parameter(s) in stage `visualization`._

| Parameter | Default | Description |
|---|---|---|
| `viz_colormap` | `gray` | Image colormap |
| `viz_auto_contrast` | `True` | Auto contrast adjustment |
| `viz_3d` | `False` | Enable 3D rendering mode |
| `viz_label_colormap` | `default` | Labels colormap |
| `viz_tracks_display` | `both` | Track display mode |
| `viz_outlines` | `False` | Show label outlines only |
| `preview_source` | `_(empty)_` | Preview data source |
| `preview_z` | `50` | Preview Z slice |
| `preview_channel` | `0` | Preview channel |
| `preview_timepoint` | `0` | Preview timepoint |
| `preview_colorbar` | `True` | Show colorbar |
| `preview_log` | `False` | Log scale display |
| `export_type` | `Max Projection` | Export type |
| `export_format` | `PNG` | Export format |
| `export_scale` | `1x` | Export scale factor |
| `export_scalebar` | `True` | Add scale bar |
| `export_timestamp` | `False` | Add timestamp |
| `export_path` | `_(empty)_` | Export directory |
| `export_name` | `_(empty)_` | Export file name |
| `figure_type` | `Cell Count Over Time` | Figure type |
| `fig_width` | `8.0` | Figure width (inches) |
| `fig_height` | `6.0` | Figure height (inches) |
| `fig_dpi` | `300` | Figure DPI |
| `fig_style` | `default` | Figure style |
| `fig_fontsize` | `12` | Figure font size |
| `proj_type` | `max` | Projection type |
| `proj_z_range` | `_(empty)_` | Z range for projection |
| `proj_overlay_masks` | `False` | Overlay masks |
| `proj_opacity` | `0.3` | Overlay opacity |
| `zstack_fps` | `10` | Z-stack movie FPS |
| `zstack_bounce` | `False` | Z-stack bounce |
| `zstack_loops` | `0` | Z-stack loops |
| `track_fps` | `10` | Track video FPS |
| `track_tail` | `10` | Track tail length |
| `track_color_by` | `track_id` | Track coloring |
| `track_show_ids` | `False` | Show track IDs |
| `heatmap_feature` | `int_mean` | Heatmap feature |
| `heatmap_cmap` | `viridis` | Heatmap colormap |
| `heatmap_normalize` | `True` | Normalize heatmap |
| `montage_cols` | `4` | Montage columns |
| `montage_spacing` | `5` | Montage spacing |
| `montage_type` | `timepoints` | Montage type |
| `series_step` | `1` | Series step |
| `series_num` | `0` | Number of frames |
| `count_group` | `none` | Cell count grouping |
| `count_error` | `True` | Show error bars |
| `dist_plot_type` | `histogram` | Distribution plot type |
| `class_plot_type` | `pie` | Classification plot type |
| `spatial_projection` | `xy` | Spatial projection |
| `spatial_color` | `density` | Spatial color by |

## Classification

_20 parameter(s) in stage `classification`._

| Parameter | Default | Description |
|---|---|---|
| `classify_type` | `random_forest` | Classifier type |
| `classify_n_estimators` | `100` | Number of estimators |
| `cls_model_type` | `random_forest` | Classifier model type |
| `cls_cv_folds` | `5` | Cross-validation folds |
| `cls_normalize` | `standard` | Feature normalization: standard, minmax, none |
| `cls_template_type` | `default` | Classification template type |
| `cls_custom_classes` | `_(empty)_` | Custom class labels (comma-separated) |
| `cls_use_top_features` | `False` | Use top features only |
| `cls_n_top_features` | `50` | Number of top features to use |
| `cls_min_confidence` | `0.5` | Minimum classification confidence |
| `cls_template_source` | `Mitotic Stages (Default)` | Annotation template source |
| `cls_annotation_image_source` | `_(empty)_` | Annotation image source |
| `cls_annotation_mask_source` | `_(empty)_` | Annotation mask source |
| `cls_annotation_save_name` | `annotations` | Annotation file name |
| `cls_ann_add_timestamp` | `True` | Add timestamp to annotation file |
| `cls_model_file` | `_(empty)_` | Path to trained model file |
| `cls_features_file` | `_(empty)_` | Path to features file for classification |
| `cls_annotations_file` | `_(empty)_` | Path to annotations file for training |
| `cls_annotation_image_sources` | `_(empty)_` | Image sources for annotation (comma-separated) |
| `cls_annotation_mask_sources` | `_(empty)_` | Mask sources for annotation (comma-separated) |

## Debug

_3 parameter(s) in stage `debug`._

| Parameter | Default | Description |
|---|---|---|
| `debug_auto_reload` | `False` | Auto-reload previous settings on startup |
| `debug_params_csv_path` | `_(empty)_` | Path to processing_parameters.csv to auto-load |
| `debug_filelist_csv_path` | `_(empty)_` | Path to filelist CSV to auto-load |

## General

_1 parameter(s) in stage `general`._

| Parameter | Default | Description |
|---|---|---|
| `debug_mode` | `False` | Enable verbose debug logging |

## Load_Data

_23 parameter(s) in stage `load_data`._

| Parameter | Default | Description |
|---|---|---|
| `crop_enabled` | `False` | Enable 3D bounding box cropping |
| `crop_use_label_free` | `False` | Use label-free prediction for crop ROI detection |
| `crop_save_outputs` | `False` | Save ROI visualization and histogram stats to LoadData folder |
| `crop_percentage` | `20` | Crop percentage (10-50%) |
| `crop_xy_only` | `False` | Crop XY only |
| `crop_remove_zero_padding` | `False` | Remove zero-padded borders |
| `crop_use_specific_timepoint` | `False` | Use specific timepoint for crop |
| `crop_timepoint` | `0` | Timepoint for crop calculation |
| `crop_roi_channel` | `0` | Channel for ROI detection |
| `crop_z_detect_channels` | `_(empty)_` | Comma-separated channel indices for Z-extent detection |
| `crop_use_gpu` | `True` | Use GPU for crop calculation |
| `crop_mode` | `auto` | Crop mode: auto, manual, none |
| `crop_apply_br` | `True` | Apply BR subtraction before ROI detection |
| `crop_min_component_pct` | `30.0` | Minimum component percentage for crop ROI |
| `crop_threshold_mode` | `percentile` | Crop threshold mode: percentile, manual |
| `crop_threshold_percentile` | `95.0` | Percentile threshold for crop ROI detection |
| `crop_threshold_manual` | `100` | Manual threshold for crop ROI detection |
| `crop_z_min` | `_(empty)_` | Crop Z minimum |
| `crop_z_max` | `_(empty)_` | Crop Z maximum |
| `crop_y_min` | `_(empty)_` | Crop Y minimum |
| `crop_y_max` | `_(empty)_` | Crop Y maximum |
| `crop_x_min` | `_(empty)_` | Crop X minimum |
| `crop_x_max` | `_(empty)_` | Crop X maximum |

## Metadata

_4 parameter(s) in stage `metadata`._

| Parameter | Default | Description |
|---|---|---|
| `voxel_xy_um` | `_(empty)_` | XY pixel size in micrometers |
| `voxel_z_um` | `_(empty)_` | Z step size in micrometers |
| `pixel_size_xy` | `_(empty)_` | XY pixel size in micrometers (alias for voxel_xy_um) |
| `anisotropy_ratio` | `_(empty)_` | Z/XY anisotropy ratio |

## Pipeline

_11 parameter(s) in stage `pipeline`._

| Parameter | Default | Description |
|---|---|---|
| `pipeline_run_preprocess` | `True` | Run preprocessing |
| `pipeline_run_segment` | `True` | Run segmentation |
| `pipeline_run_features` | `True` | Run feature extraction |
| `pipeline_run_classify` | `False` | Run classification |
| `pipeline_run_track` | `True` | Run tracking |
| `pipeline_run_plugins` | `False` | Run selected plugins (custom analyses) |
| `pipeline_run_postprocess` | `False` | Run postprocessing |
| `pipeline_dry_run` | `False` | Validate configuration without running |
| `pipeline_force_rerun` | `False` | Force rerun ignoring existing outputs |
| `pipeline_continue_from` | `beginning` | Resume from stage: beginning, last_completed, or stage name |
| `pipeline_checkpoints` | `True` | Save state after each stage |

## Plugins

_1 parameter(s) in stage `plugins`._

| Parameter | Default | Description |
|---|---|---|
| `plugin_selected` | `_(empty)_` | Comma-separated plugin names to run in the plugins stage |

## Postprocess

_47 parameter(s) in stage `postprocess`._

| Parameter | Default | Description |
|---|---|---|
| `post_manifest` | `True` | Generate manifest file |
| `post_manifest_params` | `True` | Include processing parameters in manifest |
| `post_manifest_metadata` | `True` | Include file metadata in manifest |
| `post_manifest_provenance` | `True` | Include provenance info in manifest |
| `post_manifest_checksums` | `False` | Calculate file checksums (MD5) |
| `post_manifest_format` | `yaml` | Manifest format: json, yaml, csv |
| `post_zarr_export` | `True` | Enable OME-Zarr export |
| `post_zarr_chunk` | `auto` | Zarr chunk size: auto, 64, 128, 256, 512 |
| `post_zarr_compression` | `blosc` | Zarr compression: blosc, zlib, none |
| `post_export_raw` | `True` | Export raw images to Zarr |
| `post_export_preprocessed` | `True` | Export preprocessed images to Zarr |
| `post_export_masks` | `True` | Export segmentation masks to Zarr |
| `post_chunk_mode` | `auto` | Chunking mode: auto, fixed, or nvme |
| `post_xy_chunk` | `1024` | XY chunk size for zarr |
| `post_z_chunk` | `64` | Z chunk size for zarr |
| `post_full_xy_chunk` | `False` | Use full XY extent as chunk size |
| `post_full_z_chunk` | `False` | Use full Z extent as chunk size |
| `post_clevel` | `1` | Compression level (0-5) |
| `post_compression_backend` | `blosc` | Compression backend |
| `post_threads` | `8` | Threads per worker |
| `post_workers` | `4` | Parallel workers |
| `post_gpu_batch_size` | `8` | Volumes per GPU batch encode (nvCOMP). Higher=faster but more VRAM. 4=safe, 8=balanced, 12=aggressive. |
| `post_prefetch_readers` | `2` | Prefetch reader count |
| `post_zarr_format` | `2` | Zarr format version (2 or 3) |
| `post_output_dir_name` | `ZarrOut` | Output subdirectory for zarr files |
| `post_nvcomp_devices` | `_(empty)_` | GPU devices for nvCOMP compression |
| `post_selected_tiff_targets` | `_(empty)_` | Pipe-delimited selected folder targets for conversion |
| `post_selected_channel_indices` | `_(empty)_` | Comma-delimited selected channel indices |
| `post_layer_name_components` | `Subfolder\|Position` | Pipe-delimited layer name components: Folder\|Subfolder\|Position |
| `post_network_base` | `_(empty)_` | Network base path for copy |
| `post_copy_workers` | `8` | Threads for network copy |
| `post_overwrite` | `False` | Overwrite existing files |
| `post_manifest_output` | `_(empty)_` | Manifest output directory |
| `post_manifest_name` | `_(empty)_` | Short manifest name |
| `post_include_image_folders` | `True` | Include image folders in conversion |
| `post_include_mask_folders` | `True` | Include mask folders in conversion |
| `post_include_image_zarrs` | `True` | Include image zarrs for copy/manifest |
| `post_include_mask_zarrs` | `True` | Include mask zarrs for copy/manifest |
| `post_pyramid_enabled` | `False` | Generate multi-resolution pyramid levels |
| `post_pyramid_levels` | `0` | Number of pyramid levels (0 = auto) |
| `post_sharding_enabled` | `False` | Enable chunk sharding (requires Zarr v3) |
| `post_shard_z_blocks` | `0` | Z-chunk blocks per shard (0 = full Z stack) |
| `post_selected_zarr_dirs` | `_(empty)_` | Pipe-delimited selected zarr dirs for copy |
| `post_selected_artifact_items` | `_(empty)_` | Pipe-delimited selected artifact items for packaging |
| `post_include_feature_artifacts` | `True` | Include feature artifacts |
| `post_include_classification_artifacts` | `True` | Include classification artifacts |
| `post_include_tracking_artifacts` | `True` | Include tracking artifacts |

## State

_1 parameter(s) in stage `state`._

| Parameter | Default | Description |
|---|---|---|
| `stages_completed` | `_(empty)_` | Comma-separated list of completed pipeline stages |

<!-- END GENERATED PARAMS -->
