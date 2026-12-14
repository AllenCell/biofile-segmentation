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

## Tracking profiles and fiducial beads

The tracking defaults in the tables below are the configuration the Cell Tracking Challenge
benchmark runs on. Lattice light-sheet data gets a different, measured configuration
automatically: the **`lattice` profile** in `bfs2/tracking/auto_tuner.py` (`TRACKING_PROFILES`).
It holds the complete Figure 5 lattice tracking settings, so registry + profile + the dataset's
own rows rebuild that run's request exactly.

| Parameter | Default | Lattice profile |
|---|---|---|
| `track_physical_units` / `track_search_radius_um` | `False` / `25.0` | `True` / `9.5` |
| `track_max_jump_factor` | `1.5` | `1.8` |
| `track_max_z_step` | `5.0` | `10.0` |
| `track_min_overlap_fraction` | `0.03` | `0.05` |
| `track_dist_weight_in_cost` | `0.10` | `0.03` |
| `track_size_weight` | `0.3` | `0.5` |
| `track_min_length` | `1` | `3` |
| `track_max_gap` | `3` | `6` |
| `track_max_gap_frac` | `1.0` | `0.2` |
| `track_fragment_rejoin` / `track_merge_split` | `false` / `false` | `True` / `True` |
| `track_merge_continuations` / `track_division_recovery` | `False` / `False` | `True` / `True` |
| `track_output_format` | `csv` | `parquet` |

**When it applies.** `track_profile` is `auto` in a new project. When tracking is set up for a
run (the Track page, a run started from the Pipeline page, or `bfs batch`), BFS reads the raw
input's header: a CZI whose `Instrument/Microscopes/Microscope@Name` is `Lattice Lightsheet` or
whose channels' `AcquisitionMode` is `LatticeLightsheet`, or a stitched OME-TIFF carrying the same
fields (`Microscope@Model`, `ChannelN.ZenAcquisitionMode`, written by
`scripts/embed_czi_metadata_in_tiffs.py`), selects the profile. `dataset_modality =
lattice_lightsheet` selects it too (`epifluorescence` there only picks the z-attenuation
correction and does not rule the profile out). Isotropic voxels alone do not select it: any
deskewed or resampled volume is isotropic. The profile is
written only into settings still at their defaults (a value you changed is kept and reported),
and `track_profile` then records `lattice`, after which the CSV is used as written.

**Turning it off.** Untick **Use the lattice tracking profile** in the Dataset section of the
Track page: the settings still at the profile's values return to the defaults and
`track_profile` becomes `none`. Set `track_profile = none` in a CSV to stop `bfs batch` from
applying it.

**Fiducial beads.** `track_bead_filter` means "this dataset contains fiducial beads" (the Dataset
section's checkbox). It is a property of the sample and has nothing to do with `bead_path`, the
bead stack used for channel alignment on Load Data, which tracking never reads. The filter reads
the intensity volumes the masks were segmented from: `track_bead_image_folder` when set, else
`track_intensity_image_folder`, else the project's `preprocessed/<P>` folder for
`segmented/<P>_<method>` masks. `track_bead_min_intensity` must be set for the dataset (48000 on
the AICS61 lattice denoised volumes): it is an absolute p99 in the units of the preprocessed
volumes, set by the camera, dye and denoise rescale, and the only data-derived form tried (a
ratio to the frame median) missed 17% of the beads. When the threshold or the volumes are
missing, the run logs what is missing and tracks without the filter (no second pass). The lattice
profile does not turn the bead filter on; the AICS61 recipe does, because that sample has beads.

<!-- BEGIN GENERATED PARAMS -->

_Total parameters: **900** — io: 22, preprocessing: 96, denoise: 71, segment: 236, track: 114, features: 102, analytics: 3, visualization: 69, classification: 34, debug: 3, general: 1, load_data: 36, metadata: 7, pipeline: 15, plugins: 1, postprocess: 50, profiling: 18, qc: 21, state: 1_

## I/O & Input Selection

_22 parameter(s) in stage `io`._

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
| `bead_path` | `_(empty)_` | Path to bead calibration stack for the channel-alignment affine (blank = no alignment) |
| `channel_name_map` | `_(empty)_` | JSON blob mapping channel index -> name (used for BR channel matching) |
| `file_list_csv` | `_(empty)_` | Path to file list CSV for multi-file mode |
| `csv_filepath` | `_(empty)_` | Path to the input CSV-of-paths selected on the Pipeline tab (mirrors file_list_csv) |
| `ch0_name` | `_(empty)_` | Channel 0 name |
| `ch1_name` | `_(empty)_` | Channel 1 name |
| `ch2_name` | `_(empty)_` | Channel 2 name |
| `ch3_name` | `_(empty)_` | Channel 3 name |
| `channels_to_process` | `all` | Channels to process (comma-separated or 'all') |
| `tiff_scene_layout` | `auto` | TIFF-folder scene layout: auto, single_scene, flat_multi_scene, subdir_per_scene |
| `tiff_filename_regex` | `_(empty)_` | Custom regex for TIFF filename parsing (empty = use named_groups_STC preset) |

## Preprocessing

_96 parameter(s) in stage `preprocessing`._

| Parameter | Default | Description |
|---|---|---|
| `nuclei_merge_enabled` | `False` | Merge two nuclei channels into a synthetic channel after preprocessing |
| `nuclei_merge_method` | `sum` | Method to merge nuclei channels: sum \| max \| mean |
| `merged_nuclei_channel_index` | `_(empty)_` | Synthetic merged nuclei channel index written by preprocessing (dual nuclei mode) |
| `debug_mode_preproc` | `False` | Enable debug mode for preprocessing |
| `blackref_enabled` | `False` | Enable black reference correction |
| `blackref_mode` | `offset` | Mode: offset or image |
| `blackref_channels` | `all` | Channels to correct (comma-separated or 'all') |
| `blackref_pixel_offset` | `100` | Fixed pixel offset value |
| `blackref_nd2_pattern` | `*_BR*` | BR file glob pattern |
| `blackref_qc_per_position` | `False` | BR QC scope: False = one set per BR file (default), True = one set per position (shows each position's own crop / fixed-pattern noise). Only applies when blackref_save_projections is on. |
| `blackref_save_projections` | `False` | Save BR QC outputs (median projection, column-profile TIFF/MP4, sensor metrics). Written once per BR file, not per image. |
| `blackref_skip_if_exists` | `True` | Skip if output exists |
| `blackref_glob` | `*.tif*` | Black reference: filename glob for input frames |
| `blackref_compression` | `zlib` | Black reference: TIFF compression codec |
| `blackref_compresslevel` | `6` | Black reference: TIFF compression level |
| `zatt_enabled` | `False` | Enable z-attenuation correction |
| `zatt_use_gpu` | `True` | Use GPU acceleration |
| `zatt_z_model` | `exp` | Z model: exp, ma, none |
| `zatt_z_fit_auto` | `max_hi` | Z fit detection: none, max_hi, max_stat |
| `zatt_time_model` | `auto` | Time model: auto, exp, ma, none |
| `zatt_time_window` | `7` | Moving average window |
| `zatt_max_gain` | `10.0` | Maximum allowed gain factor |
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
| `zatt_boost_only_t` | `auto` | Boost only along time: True \| False \| auto (auto -> True for falling stats, False for rising) |
| `zatt_target_percentile` | `99.0` | Target percentile for normalization |
| `zatt_z_fit_end_auto` | `occupancy` | How to find z_fit_end, the object z-extent above which the exp fit stops and the gain is pinned to 1 (so the out-of-focus slices above the objects are not boosted, which amplifies the noise floor). 'occupancy' (recommended) = deepest slice with enough above-noise pixels; 'snr' = SNR floor; 'frac' = fraction-of-peak signal; 'none' = disable. |
| `zatt_trust_crop_extent` | `True` | When the input's Z was object-count 3D-bbox cropped (crop_enabled=True, not crop_xy_only, crop_z_obj_count=True), the cropped Z already IS the object extent (the crop trims to the last slice with a compact object + crop_z_obj_pad). Trust it: fit and boost the z-gain across the FULL cropped stack instead of re-detecting z_fit_end via occupancy, unless zatt_debris_clamp_fit_end (on by default) cuts that extent where the debris-masked signal falls below zatt_debris_clamp_frac of its peak, which on a strongly attenuated stack can also trim the dimmest deep nuclei; set zatt_debris_clamp_fit_end=False to keep the full trusted extent. The two detectors disagree — a few dim nuclei near the top cover <1% of the frame area, so occupancy (an areal fraction) truncates z_fit_end early even though the crop's compact-object count kept those slices — which left the dim top uncorrected and inflated the target over the truncated bright band (~1.5x over-boost of the lower band). Only affects object-count Z-cropped, non-LLS inputs without a manual z_fit_end/nuclei-range override; set False to always re-detect z_fit_end. |
| `zatt_occ_k` | `4.0` | Occupancy object threshold = global_bg + zatt_occ_k * global_noise. Pixels above this count as object. Lower to include dimmer objects (deeper z_fit_end), raise to require brighter objects. |
| `zatt_occ_floor` | `0.01` | Minimum above-noise pixel fraction (1% = fraction of a slice above the object-noise threshold) for a slice to still count as containing objects. z_fit_end is the deepest slice above this floor; higher cuts z_fit_end lower (at the object thin-out), lower runs z_fit_end to the top of the stack and boosts empty/dim top slices. Robust to a single small/dim nucleus (which barely moves a percentile), so full gain is kept through dim object slices and only the truly empty top is cut. |
| `zatt_gain_taper` | `True` | Positional boundary taper: ease the z-gain to 1 over the last zatt_gain_taper_width slices below z_fit_end so there is no hard seam. Unlike a signal-level taper it never reduces gain inside the object range — dim object slices keep full normalization. |
| `zatt_gain_taper_width` | `4` | Number of z-slices below z_fit_end over which the gain is eased to 1 (0 = hard cut at the boundary). Keep small so full gain is preserved through the object range. |
| `zatt_debris_mask` | `True` | Mask compact bright apoptotic/mitotic objects from the per-slice signal used for the z-attenuation exp fit. Apoptotic bodies / mitotic figures are small, very-bright condensed blobs that inflate a slice's p99.5 signal where they sit, tilting the gain fit (deep slices, where interphase signal is dim, are hit hardest -> the fit tail flattens -> deep gain drops -> the top of the stack is under-boosted/too dim). They overlap bright interphase nuclei in intensity but are morphologically compact. When True, per slice: threshold bright pixels at bg + zatt_debris_bright_k*(p90-bg), label connected components, drop those with area <= zatt_debris_area_max (compact), and compute the signal on the rest. Nuclei-specific (membrane channels have no such outliers). |
| `zatt_debris_bright_k` | `2.0` | Only used when zatt_debris_mask=True: bright-pixel threshold for apoptotic/mitotic detection = bg + zatt_debris_bright_k * (p90 - bg), where p90 is the interphase-robust bright-nucleus anchor (the sparse apoptotic fraction can't move it). Lower to catch dimmer outliers (risks interphase); raise to only catch the brightest. |
| `zatt_debris_area_max` | `60` | Only used when zatt_debris_mask=True: maximum connected-component area (pixels, at processing resolution) for a bright object to be treated as apoptotic/mitotic and masked. Compact blobs (<= this) are apoptotic bodies / mitotic figures; larger bright components are interphase nuclei and are kept. Raise if apoptotic objects are larger at your resolution; lower to be more conservative. |
| `zatt_debris_area_max_um2` | `20.0` | Debris-mask max object area in um^2 (magnification-adaptive; converted to pixels via voxel_xy_um). Bright compact objects at or below this area are treated as debris - apoptotic bodies, mitotic figures, calibration beads - and excluded from the per-slice signal the z-attenuation exp fit is built on; larger bright components are interphase nuclei and are kept. Matches the denoise self-calibration knob (selfcal_area_max_um2). Supersedes the pixel-valued zatt_debris_area_max, which is only used when voxel_xy_um is unknown: 60 px is 1.26 um^2 at 0.145 um voxels, far too small to catch beads. |
| `zatt_gpu_slots` | `auto` | Concurrent volumes per GPU for the z-attenuation APPLY step. 'auto' sizes it from free VRAM, which is conservative and commonly lands on 1 slot/device (2 concurrent files on a 2-GPU box) regardless of cpu_workers - cpu_workers governs the CPU prepass, not this. Set an integer to force more concurrency when VRAM allows; too high will OOM the apply step. |
| `zatt_time_hi_pct` | `75.0` | Signal percentile used for the TIME (photobleaching) curve only; the z-axis fit keeps zatt q_hi (99.5). A proliferating culture puts its cell-cycle variation at the TOP of the intensity distribution - H2B roughly doubles from G1 to G2 as DNA replicates, and condensed mitotic chromatin is 2-4x an interphase nucleus - so p99.5 tracks cycle phase as much as bleaching. A lower quantile follows the G1/interphase population and leaves a cleaner decay for the fit. Raise toward 99.5 to recover the old behaviour. |
| `zatt_lattice_sheet_angle_deg` | `30.0` | Lattice light-sheet angle measured from the COVERSLIP PLANE, in degrees (typical LLS: 30-32.45). Only used when dataset_modality resolves to lattice_lightsheet. This is the optical geometry and it is what decides the oblique beam axis: dx/dz = 1/tan(angle), scaled by voxel_z/voxel_xy for index space, so 30 deg on isotropic voxels gives \|m\|=1.73 (60 deg from the z axis). The bright-voxel-centroid tilt estimator tracks the SPECIMEN rather than the beam, so it is used only to pick the direction and is rescaled to this magnitude - with a warning - when the two disagree by more than 15 deg. |
| `zatt_debris_clamp_fit_end` | `True` | Clamp z_fit_end to the deepest slice that still carries non-debris signal. A manual/LLS nuclei range and zatt_trust_crop_extent both bypass the object-extent detector; when the crop's own object counter counted debris (beads pass its area window), the trusted extent runs past the last nucleus and the exp fit extrapolates a large gain onto bead-and-noise planes. Applies only to those authoritative extents (nuclei range, manual or trusted-crop z_fit_end), never to the auto-detected one. It cuts only where the debris-masked signal falls below zatt_debris_clamp_frac of its peak, so on a >10x-attenuated stack it can also trim the dimmest deep nuclei; set False to keep the full trusted extent. |
| `zatt_debris_clamp_frac` | `0.1` | Only used when zatt_debris_clamp_fit_end=True: the debris-masked signal must stay above this fraction of its peak for a slice to count as containing objects. Raise to cut the fit back further, lower to keep more dim slices. |
| `zatt_snr_end` | `0.30` | Only used when zatt_z_fit_end_auto='snr': z_fit_end SNR floor. Fraction of per-volume peak SNR when zatt_snr_relative=True (default), else absolute. |
| `zatt_snr_relative` | `True` | Only used when zatt_z_fit_end_auto='snr': interpret zatt_snr_end as a fraction of per-volume peak SNR (real data never reaches SNR~0 at the out-of-focus top, so an absolute floor never fires). Set False for an absolute SNR. |
| `zatt_time_fit_auto` | `max` | Time exp fit window: max -> fit on decay tail from smoothed peak; none -> full series |
| `zatt_nuclei_zrange_auto` | `True` | Lattice-lightsheet only: auto-detect bright-nuclei z range to restrict the z exp fit (keeps the dim background slabs outside the wedge from flattening the fit). Ignored for epifluorescence, which fits/applies the exp across the full stack so the gain stays a continuous monotonic inverse of the depth decay. |
| `zatt_nuclei_hi_frac` | `0.5` | Threshold fraction of max per-z hi for auto nuclei range detection |
| `zatt_nuclei_z_lo` | `_(empty)_` | Manual lower z bound for nuclei range (blank = auto) |
| `zatt_nuclei_z_hi` | `_(empty)_` | Manual upper z bound for nuclei range (blank = auto) |
| `dataset_modality` | `auto` | Dataset modality: auto \| epifluorescence \| lattice_lightsheet. 'auto' detects lattice lightsheet from voxel isotropy (a deskewed LLS volume is near-isotropic, voxel_z/voxel_xy <= 1.5; a confocal/epi stack is ~3x anisotropic). LLS enables the oblique beam-axis attenuation correction and its XZ/YZ MIP QC page. Auto-detection warns rather than falling back silently when the voxel sizes are unset. |
| `zatt_lattice_n_t_bins` | `64` | Number of bins along the oblique beam axis for LLS attenuation profile |
| `zatt_z_chunk` | `32` | Z chunking for processing |
| `zatt_prepass_fast` | `True` | Fast prepass mode |
| `zatt_xy_stride` | `16` | XY stride for sampling |
| `zatt_save_z_fits` | `True` | Save Z fit data separately |
| `zatt_stream_write` | `True` | Stream write output |
| `zatt_input_source` | `auto` | Z-attenuation input source override: auto, raw, blackref_corrected, denoised, custom |
| `label_free_enabled` | `False` | Enable label-free prediction from brightfield |
| `label_free_backend` | `tensorrt` | Label-free inference backend (pytorch or tensorrt). tensorrt uses an engine only after it matches PyTorch in a post-build check, and runs on PyTorch when TensorRT, CUDA or a verified engine is unavailable |
| `label_free_model_dir` | `models/labelfree` | Directory containing label-free model subdirectories |
| `lf_model_voxel_z_um` | `_(empty)_` | Z spacing (um) the label-free model was trained at (e.g. 0.5). When it differs from voxel_z_um, the brightfield stack is resampled along z (linear) to this spacing before prediction and the prediction is resampled back to the stack's planes. Empty = predict at the stack's own z spacing |
| `lf_temporal_context` | `0` | Brightfield frames the label-free model takes on each side of a timepoint (k): the model sees t-k..t+k of the same scene as input channels, the edge frame repeated at the first and last timepoint. Must equal the checkpoint's (bfs train_labelfree --temporal-context); a mismatch is refused. 0 = the frame alone |
| `lf_tta` | `none` | Label-free test-time augmentation: none, or d4_xy = predict under the 8 in-plane dihedral transforms (rot90 x flip in Y/X, no z flip), map each prediction back and average them (8x the prediction time; needs a patch that is square in Y and X). As with every label-free setting, a prediction that already exists is reused: remove it to predict again after changing the mode |
| `lf_roi_size` | `_(empty)_` | Label-free inference patch size (e.g., 32,256,256). Empty = use model config default. |
| `lf_sw_batch_size` | `4` | Sliding window batch size for label-free inference (higher = faster TRT, more VRAM) |
| `lf_overlap` | `0.25` | Sliding window overlap ratio (0.0-0.5, higher = better stitching, slower) |
| `lf_model_variant` | `_(empty)_` | Label-free model variant name (e.g., Nikon_40x_WI_case0) |
| `lf_model_variant_path` | `_(empty)_` | Full resolved path to label-free model variant directory (for provenance) |
| `lf_nuclei_ckpt_path` | `_(empty)_` | Full path to nuclei label-free model checkpoint (for provenance) |
| `lf_cell_ckpt_path` | `_(empty)_` | Full path to cell label-free model checkpoint (for provenance) |
| `lf_nuclei_channel_index` | `_(empty)_` | Virtual channel index for label-free nuclei (auto-set) |
| `lf_cell_channel_index` | `_(empty)_` | Virtual channel index for label-free cell (auto-set) |
| `lf_models_to_run` | `both` | Which label-free compartments to run: both, nuclei, or cell |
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
| `gpu_devices` | `auto` | GPU device IDs (comma-separated, or 'auto' for all) |
| `gpu_slots_per_device` | `1` | Max concurrent GPU tasks per device |
| `gpu_auto_tune` | `True` | Auto-tune GPU slots per device |
| `parallel_scenes` | `4` | Scenes to process in parallel per stage (higher = more memory) |
| `intensity_sample_count` | `5` | Timepoints to sample for intensity analysis |

## Denoising (Cellpose 3)

_71 parameter(s) in stage `denoise`._

| Parameter | Default | Description |
|---|---|---|
| `denoise_enabled` | `False` | Run CP3 denoising |
| `denoise_model` | `denoise_cyto3` | Cellpose 3 restoration model: `denoise_`, `deblur_` or `oneclick_` (trained on every degradation: noise, blur and downsampling) followed by `cyto3`, `cyto2` or `nuclei`, and for cyto2/nuclei the `per_`/`seg_`/`rec_` loss variants (e.g. `deblur_nuclei`, `denoise_per_nuclei`); also `upsample_cyto3` and `upsample_nuclei` |
| `denoise_method` | `selfcal` | Rescaling method: selfcal, dynamic, constant (selfcal: per-position recast computed in one pass and held across timepoints) |
| `denoise_eval_mode` | `3d` | Evaluation mode: slice or 3d |
| `denoise_norm` | `percentile` | Normalization: none, minmax, percentile |
| `denoise_p_low` | `1.0` | Lower percentile |
| `denoise_p_high` | `99.0` | Upper percentile |
| `denoise_channels` | `0` | Channels to denoise |
| `denoise_skip_if_exists` | `True` | Skip if output exists |
| `denoise_use_gpu` | `True` | Use GPU for denoising |
| `align_enabled` | `False` | Apply bead channel alignment (moving FL -> reference/brightfield) after denoise |
| `align_transform_path` | `configs/channel_alignment.json` | Per-barcode channel-alignment transforms JSON (relative to project root) |
| `align_transform_kind` | `affine` | Transform model fit from the bead stack: affine (default; full 3D, also corrects rotation/scale/shear) or translation (rigid only). Affine on per-scene cropped stacks is rebased by each scene's crop origin. |
| `align_ref_camera_channels` | `_(empty)_` | Channel names (comma-separated, as they appear in the image metadata) sharing the reference camera. These are never warped — they are co-registered by construction. Blank = auto-derive from the channel-role table (brightfield + nuclei). |
| `align_ref_channel` | `_(empty)_` | Which reference-camera channel is the fixed volume every moving channel is registered against. Must be a fluorescence channel (beads are bright point sources there; in brightfield they are rings the fit would chase). Blank = auto-derive (nuclei, else brightfield). |
| `align_interp_order` | `1` | Interpolation order for the channel-alignment warp (1 = linear) |
| `align_edge_crop` | `True` | Crop all channels to their common valid FOV after warping (no zero rim) |
| `align_crop_siblings` | `True` | Propagate the bead-aligned edge-crop to the other preprocessing outputs (Raw, BROffsetCorrected, AttenuationCorrected, LabelFree, ... with whatever crop suffix is in use) so every preprocessing output shares the same Z/XY dims. Crop-only (intermediates are not re-warped). |
| `denoise_input_source` | `raw` | Input source: raw, blackref_corrected, zatt_corrected, custom |
| `denoise_input_path` | `_(empty)_` | Custom input path (used when input_source=custom) |
| `denoise_compression` | `zstd` | TIFF compression codec for denoised output: zstd, zlib, none |
| `denoise_save_queue_depth` | `0` | Save queue depth (0 = auto: file_workers * 2) |
| `denoise_max_inflight` | `0` | Max in-flight GPU tasks (0 = auto: gpu_slots + 2) |
| `denoise_force_device_sharding` | `true` | Use single subprocess with fair slot queue across GPUs |
| `denoise_cudnn_benchmark` | `true` | Enable cuDNN benchmark autotune (one-time cost, faster subsequent inference) |
| `denoise_use_bfloat16` | `False` | Use bfloat16 precision for denoise inference |
| `denoise_compile_model` | `False` | Use torch.compile for the denoise net |
| `denoise_use_tensorrt` | `True` | Use ONNX->TensorRT engine for denoise net (cached .plan) |
| `denoise_gpu_tiler` | `False` | Run Cellpose tiling/averaging on the GPU instead of per-plane in NumPy (same output; lifts the GIL ceiling on gpu_slots scaling) |
| `denoise_trt_batch_size` | `36` | Tiles per forward pass for the GPU tiler; also the TensorRT engine's max batch |
| `denoise_trt_cache_dir` | `_(empty)_` | Override TensorRT .plan cache location (default: $BFS2_TRT_CACHE_DIR/denoise when set, as in the Docker image, else the Cellpose model dir, <cellpose_models>/<model>_trt; honors CELLPOSE_LOCAL_MODELS_PATH) |
| `denoise_max_runtime_s` | `0` | Denoise watchdog: kill a shard after this many seconds (0 = no limit) |
| `denoise_stall_timeout_s` | `1800` | Denoise watchdog: kill a shard after this many seconds without output |
| `denoise_vram_per_slot_gb` | `8.0` | Denoise sharding: VRAM budget per GPU slot in GB |
| `denoise_cuda_visible_devices` | `_(empty)_` | Denoise subprocess CUDA_VISIBLE_DEVICES override (empty = derive from gpu_device) |
| `selfcal_black_k` | `3.0` | Self-calibrated black point: out_min = modal background + k x background-noise sigma (higher clips more dim background) |
| `selfcal_headroom` | `0.2` | Self-calibrated out_max headroom: out_max = masked P99.99 x (1 + headroom) (higher keeps bright mitotic nuclei below saturation) |
| `selfcal_bright_k` | `3.0` | Self-calibrated debris mask brightness: mask = mode + k x (p90 - mode); masked objects do not set out_max |
| `selfcal_area_max_um2` | `20.0` | Self-calibrated debris mask: largest compact bright object (um^2) excluded from out_max |
| `selfcal_black_point_frac` | `0.1` | Self-calibrated black point cap as a fraction of out_max |
| `selfcal_black_k_sweep` | `_(empty)_` | Comma-separated black point k values: writes one extra uint16 stack per k for inspection |
| `selfcal_reference_tp` | `_(empty)_` | Self-calibrated recast reference timepoint (the T number in the file names): each position's recast is measured on it and held for every other timepoint. Blank = each position's first timepoint in the run. A run that leaves this timepoint out needs the recast recorded in selfcal_recast.json, or it fails |
| `denoise_profile_scope` | `filelist` | Cross-project denoise profile scope: filelist (every scene row of this project), scenes (denoise_profile_scenes of this project) or projects (every project in denoise_profile_project_roots) |
| `denoise_profile_scenes` | `_(empty)_` | Cross-project denoise profile: scene indices for scope=scenes, e.g. 0-11 or 0,3,5 |
| `denoise_profile_project_roots` | `_(empty)_` | Cross-project denoise profile: project roots for scope=projects, separated by ';' (plates from different scopes or days that feed one classifier) |
| `denoise_profile_reference` | `_(empty)_` | Cross-project denoise profile reference: a project root (designated reference plate), 'median' (median of plates), or empty for this project |
| `denoise_profile_anchor` | `percentile` | Cross-project denoise profile signal anchor: percentile (high percentile of foreground) or control (the same percentile over denoise_profile_control_scenes only) |
| `denoise_profile_anchor_pct` | `99.0` | Cross-project denoise profile: percentile of the debris-masked foreground used as the signal anchor |
| `denoise_profile_control_scenes` | `_(empty)_` | Cross-project denoise profile: this project's control scene indices (control wells) for anchor=control |
| `denoise_profile_timepoints` | `first` | Cross-project denoise profile sample: first (first timepoint of each scene) or N (N timepoints spread across each time-lapse) |
| `denoise_profile_json` | `_(empty)_` | Cross-project denoise profile: the shared JSON the last profile wrote (every plate's statistics, the reference, sampled scenes/timepoints, code version) |
| `denoise_dynamic_baseline` | `none` | Dynamic denoise recast baseline: none (per-stack dynamic recast), selfcal (scene selfcal recast) or constant (the const_ch recast, e.g. from the cross-project profile); drift from the scene's first timepoint is bounded and smoothed |
| `denoise_dynamic_max_adjust` | `0.1` | Dynamic baseline: largest per-timepoint drift correction, as a fraction of the baseline recast (scale and black point) |
| `denoise_dynamic_smoothing` | `0.3` | Dynamic baseline: EMA weight of each new timepoint's drift (1 = no smoothing) |
| `denoise_recast_use_tile_levels` | `False` | Optimize-contrast recast from sidecar tile-norm levels (floor/ceiling) instead of mode/P99.99 |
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

_236 parameter(s) in stage `segment`._

| Parameter | Default | Description |
|---|---|---|
| `seg_nuclei_input_source` | `auto` | Input source for nuclei segmentation. auto: the folder the enabled preprocessing writes (black reference, attenuation correction, denoising), so 'Raw (no preprocessing)' when none is enabled. Or name one, e.g. 'Raw Denoised' |
| `seg_cell_input_source` | `auto` | Input source for cell segmentation. auto: the folder the enabled preprocessing writes, without denoising (brightfield is segmented un-denoised). Or name one, e.g. 'Fixed Offset Corrected' |
| `seg_structure_enable` | `False` | Enable structure segmentation (Nellie) |
| `seg_structure_input_source` | `Raw (no preprocessing)` | Input source for structure segmentation |
| `seg_structure_channel_index` | `0` | Channel index for structure segmentation input (legacy single-channel) |
| `seg_structure_channels` | `_(empty)_` | Selected FL channels for structure segmentation (comma list, one mask per channel) |
| `seg_structure_debris_filter` | `cell` | Drop structure objects (MegaSeg and Nellie) that touch no object of this compartment's Cellpose masks before the masks are saved: none, nuclei (for nuclei-only datasets) or cell. Objects partly inside are kept. Needs exactly one segmentation folder holding that compartment's masks for the scene, and is skipped with a warning otherwise. On Tom20, cell drops ~8% of Nellie organelles, 3.5% of the volume. |
| `seg_structure_model` | `nellie` | Structure segmentation engine: nellie (Frangi organelles/branches), megaseg (CytoDL semantic mask) or subcellseg (SubCellSeg semantic mask, one model for 13 tagged structures) |
| `megaseg_model_path` | `models/megaseg` | Path to MegaSeg CytoDL checkpoint dir (or .ckpt file) |
| `megaseg_threshold` | `0.5` | MegaSeg sigmoid probability threshold for the binary structure mask |
| `megaseg_min_volume_um3` | `0.1` | Drop MegaSeg objects (3-D connected components) smaller than this volume in um3 before the mask is saved; 0 keeps every speck. Needs voxel_xy_um / voxel_z_um. On Tom20, 0.1 removes 23-54% of objects and <0.25% of the volume (docs/nellie_structure_tuning.md). |
| `megaseg_overlap` | `0.25` | MegaSeg sliding-window overlap ratio (0.0-0.5) |
| `megaseg_sw_batch_size` | `1` | MegaSeg sliding-window batch size (tiles per forward pass) |
| `megaseg_roi_size` | `_(empty)_` | Optional MegaSeg patch size override 'Z,Y,X' (blank uses checkpoint value) |
| `subcellseg_model_path` | `models/subcellseg` | SubCellSeg weights file (.pt, or a subcellseg finetune .ckpt) or a folder holding one: subcellseg_v1.pt, then best.ckpt/last.ckpt (also under checkpoints/), then a single weights file under any name. A folder with several other weights files is an error; one without weights receives the released subcellseg_v1.pt (~65 MB, SHA-256 checked) on first use. |
| `subcellseg_threshold` | `0.5` | SubCellSeg probability at or above which a voxel is structure (0.5 = the paper's masks) |
| `subcellseg_min_volume_um3` | `0` | Drop SubCellSeg objects (3-D connected components) smaller than this volume in um3 before the mask is saved; 0 keeps everything, as subcellseg predict does. Needs voxel_xy_um / voxel_z_um. |
| `subcellseg_overlap` | `0.3` | SubCellSeg sliding-window overlap ratio (0.3 = the paper's setting; patches are 32x128x128 with uniform blending) |
| `subcellseg_sw_batch_size` | `4` | SubCellSeg sliding-window batch size (patches per forward pass; lower it if the GPU runs out of memory) |
| `seg_nellie_track` | `False` | Track Nellie organelles and branches over time (BFS2 overlap tracker on the per-timepoint masks; writes `tracked/<masks>_tracked/<scene>_C<ch>/` like nuclei tracking: `*_tracked.tif`, `object_id_to_track_id.csv`, `track_events.csv` with motility in um/min) |
| `seg_nellie_track_min_volume_um3` | `0.1` | Nellie tracking: objects smaller than this (um3) are not tracked (per-frame segmentation flickers at that size, and each speck would start a track) |
| `seg_nellie_track_max_speed_um_min` | `15.0` | Nellie tracking: max speed (um/min) for linking an object that overlaps nothing; times frame_interval_min gives the allowed distance per frame (x frames skipped for a gap) |
| `seg_nellie_track_max_gap` | `1` | Nellie tracking: frames an object may vanish for and still keep its track (0 = no gap closing) |
| `seg_nellie_track_min_overlap_frac` | `0.0` | Nellie tracking: an overlap links two objects only if it covers at least this fraction of the smaller one (0-1; 0 = any contact) |
| `seg_nellie_features` | `False` | Export Nellie's own organelle/branch/image features per timepoint (~9 s per timepoint); collected into features_nellie_<level>.csv |
| `seg_nellie_device` | `auto` | Nellie execution backend: auto, cpu, gpu |
| `seg_nellie_workers` | `1` | Timepoints Nellie segments at once, each in its own process: a number, or auto (by CPU cores and ~8 GB of RAM per worker). 1 by default: on a GPU the remaining Nellie steps queue on the device, and 8 workers ran no faster than 1 on Tom20. Worth raising for seg_nellie_device=cpu. |
| `seg_nellie_low_memory` | `False` | Use Nellie low-memory execution paths |
| `seg_nellie_max_chunk_voxels` | `1000000` | Maximum voxels per Nellie low-memory chunk |
| `seg_nellie_filter_remove_edges` | `False` | Aggressively zero edge responses in Nellie filter |
| `seg_nellie_filter_min_radius_um` | `0.25` | Minimum Frangi structure radius in micrometers |
| `seg_nellie_filter_max_radius_um` | `1.75` | Maximum Frangi structure radius in micrometers (1.75 tuned on Tom20 mitochondria; the Nellie plugin default 1.0 splits dim mitochondria, see docs/nellie_structure_tuning.md) |
| `seg_nellie_filter_alpha_sq` | `0.5` | Nellie Frangi alpha_sq parameter |
| `seg_nellie_filter_beta_sq` | `0.5` | Nellie Frangi beta_sq parameter |
| `seg_nellie_filter_frob_thresh` | `_(empty)_` | Optional fixed Nellie Frangi Frobenius threshold |
| `seg_nellie_filter_frob_thresh_division` | `4.0` | Division factor for Nellie's auto Frobenius threshold: higher keeps dimmer structure, 0 turns the threshold off (4 tuned on Tom20; the Nellie plugin default is 2) |
| `seg_nellie_filter_max_threshold_samples` | `1000000` | Maximum samples for Nellie filter threshold estimation |
| `seg_nellie_label_threshold` | `_(empty)_` | Optional fixed threshold for Nellie labelling |
| `seg_nellie_label_otsu_thresh_intensity` | `False` | Use Otsu intensity thresholding in Nellie labelling |
| `seg_nellie_label_chunk_z` | `_(empty)_` | Optional Z chunk size for Nellie labelling |
| `seg_nellie_label_flush_interval` | `1` | How often Nellie flushes label memmaps to disk |
| `seg_nellie_min_volume_um3` | `0.1` | Drop Nellie organelle and branch objects smaller than this volume in um3 before the masks are saved (3-D images only; a 2-D image has no volume to filter); 0 keeps every speck. seg_nellie_label_min_radius_um does not do this: it runs before Nellie's final smoothing, which shrinks objects. On Tom20, 0.1 removes 10-13% of organelles and ~0.1% of the volume. Nellie's own feature tables (seg_nellie_features) drop the same objects. |
| `seg_nellie_label_min_radius_um` | `0.25` | Minimum object radius kept after Nellie labelling |
| `seg_nellie_label_threshold_sampling_pixels` | `1000000` | Maximum sampled pixels for Nellie label threshold estimation |
| `seg_nellie_label_histogram_nbins` | `256` | Histogram bins for Nellie label threshold estimation |
| `seg_nellie_network_min_radius_um` | `0.20` | Minimum radius for Nellie network analysis |
| `seg_nellie_network_max_radius_um` | `1.0` | Maximum radius for Nellie network analysis |
| `seg_run_nuclei` | `True` | Run nuclei segmentation |
| `seg_run_cyto` | `False` | Run cell segmentation |
| `seg_downsample` | `2` | Downsample factor |
| `seg_batch_size` | `32` | Cellpose network batch (tiles per forward), the segmentation GPU memory dial. A GPU that cannot hold it runs the largest power of two that fits instead, with a warning; the batch changes the network's rounding slightly, so set one that fits every machine for identical masks |
| `seg_batch_workers` | `1` | Parallel workers for batch processing |
| `seg_roi_enable` | `True` | Enable ROI detection |
| `seg_use_gpu` | `True` | Use GPU for Cellpose segmentation |
| `seg_gpu_device` | `auto` | Primary GPU device ID |
| `seg_gpu_devices` | `auto` | GPU device IDs (comma-separated, or 'auto' for all) |
| `seg_gpu_slots_per_device` | `1` | Max concurrent segmentation tasks per GPU |
| `seg_gpu_auto_tune` | `True` | Auto-tune segmentation GPU slots |
| `seg_use_tensorrt` | `True` | Use TensorRT optimization for faster Cellpose inference |
| `seg_tensorrt_exact` | `False` | TensorRT exact mode for the dino models: build an fp32 engine with fp16 attention whose object counts match PyTorch fp32 on dim raw stacks (about +69% segmentation time for cpdino, +23% for cpdino-vitb). Off: the fast fp16 engine, which can shift 1-2 borderline nuclei per raw stack; denoised stacks match either way |
| `seg_memfix` | `_(empty)_` | Opt-in bounded-memory segmentation, comma-separated (empty = off; masks are identical): pct, lean, input, read, alloc, upsample, band, block, block_cuda, ooc (see bfs2/segmentation/memfix.py). The BFS_SEG_MEMFIX environment variable overrides it |
| `seg_band_ram_gb` | `_(empty)_` | seg_memfix band: host RAM budget in GiB for one block of the band-streamed Cellpose run_3D (empty = a quarter of the available RAM) |
| `seg_band_dir` | `_(empty)_` | seg_memfix band: directory for the disk-backed network output, or 'ram' (empty = automatic: a local disk with room, else RAM) |
| `seg_ooc_ram_gb` | `_(empty)_` | seg_memfix ooc: host RAM budget in GiB for the out-of-core segmentation's chunks and slabs (empty = a quarter of the available RAM, at least 16); a smaller budget changes only buffer sizes, never the masks |
| `seg_ooc_dir` | `_(empty)_` | seg_memfix ooc: scratch directory for the out-of-core segmentation (~21 bytes per downsampled voxel; empty = automatic: a local disk with room) |
| `seg_tile_grid` | `anchored` | Cellpose segmentation frame: anchored (default: tiles on a fixed lattice at absolute coordinates over the ROI crop, absolute z resampling, full batches, pixel-unit flow following, statistics of the whole volume: content that moves with its crop gets the same masks, at about cellpose's cost; seg_tile_grid_halo also makes them independent of where the crop is cut; refuses the ROI-relative noise floor) or cellpose (Cellpose's own tiles spread over the ROI crop, statistics of the crop, flow following in normalised coordinates: the masks of BFS releases before anchored became the default) |
| `seg_tile_grid_halo` | `False` | seg_tile_grid=anchored only: segment the ROI grown by a 64-voxel halo, every lattice tile over it reading real image context from the whole volume, so the masks inside the ROI do not depend on where the ROI is cut (exact for flow paths within the halo). Costs about 3x the network time |
| `seg_use_bfloat16` | `False` | Run the PyTorch Cellpose network in bfloat16 instead of fp32 when TensorRT is not used (about 2x faster and half the weight VRAM). Off so a PyTorch run gives the same masks as a TensorRT run: bf16 segmented 100 nuclei where fp32 and TensorRT find 113 on a raw low-irradiance stack. TensorRT engines always build from the fp32 checkpoint |
| `seg_generate_performance_report` | `False` | Generate performance report CSV after segmentation |
| `seg_obj_filtering` | `False` | Enable object filtering |
| `seg_min_z_slices` | `4` | Minimum Z slices per object |
| `seg_min_object_volume` | `5000` | Minimum object volume |
| `seg_relabel_mode` | `cell_by_nuclei` | Mask relabeling: cell_by_nuclei, nuclei_by_cell, none |
| `seg_boundary_mode` | `none` | Boundary handling: shave nuclei, reassign nuclei, expand_cells to contain matched nuclei, none |
| `seg_keep_unmatched` | `False` | Keep cells without nuclei overlap (assign new IDs) |
| `seg_ensure_sequential` | `True` | Relabel masks to sequential IDs for CellProfiler |
| `seg_filter_cyto_by_nuclei` | `False` | Filter cell masks by nuclei overlap |
| `seg_anisotropy_override` | `false` | Override auto-calculated anisotropy ratio |
| `seg_anisotropy_override_value` | `1.0` | Explicit anisotropy ratio value when override enabled |
| `cellpose_model_dir` | `models/segmentation_models` | Root folder for bundled Cellpose models (relative to repo root) |
| `cellpose_variant` | `_(empty)_` | Selected Cellpose model variant folder under cellpose_model_dir (empty = flat layout) |
| `seg_model_nuc` | `_(empty)_` | Cellpose nuclei model: absolute path to a custom weights file, a built-in name (cpsam, cpsam_v2, cpdino, cpdino-vitb), an https:// or s3:// URL of a weights file (downloaded once into the Cellpose model cache; append #sha256=<hex> to pin it), or empty for the built-in 'cpsam' default |
| `seg_nuclei_method` | `3d_flows` | Nuclei segmentation method: 2d_stitched, 3d_flows |
| `seg_nuclei_flow_threshold` | `0.0` | Nuclei flow threshold |
| `seg_nuclei_cellprob_threshold` | `0.0` | Nuclei cell probability threshold |
| `seg_nuclei_flow3d_smooth_z` | `0.0` | Nuclei 3D flow smoothing Z-axis |
| `seg_nuclei_flow3d_smooth_xy` | `0.0` | Nuclei 3D flow smoothing XY-axis |
| `seg_nuclei_min_size` | `100` | Nuclei minimum size (voxels) |
| `seg_nuclei_stitch_threshold` | `0.5` | Nuclei stitch threshold for 2D stitching |
| `seg_model_cyto` | `_(empty)_` | Cellpose cell model: absolute path to a custom weights file, a built-in name (cpsam, cpsam_v2, cpdino, cpdino-vitb), an https:// or s3:// URL of a weights file (downloaded once into the Cellpose model cache; append #sha256=<hex> to pin it), or empty for the built-in 'cpsam' default |
| `seg_cell_method` | `3d_flows` | Cell segmentation method: 2d_stitched, 3d_flows |
| `seg_cell_flow_threshold` | `0.0` | Cell flow threshold |
| `seg_cell_cellprob_threshold` | `0.0` | Cell probability threshold |
| `seg_cell_flow3d_smooth_z` | `0.0` | Cell 3D flow smoothing Z-axis |
| `seg_cell_flow3d_smooth_xy` | `0.0` | Cell 3D flow smoothing XY-axis |
| `seg_cell_min_size` | `200` | Cell minimum size (voxels) |
| `seg_cell_stitch_threshold` | `0.5` | Cell stitch threshold for 2D stitching |
| `seg_roi_source` | `auto` | ROI source: auto, nuclei, cyto, channel |
| `seg_roi_source_channel_index` | `0` | Channel index for ROI detection |
| `seg_roi_threshold_method` | `robust` | ROI threshold method: robust, otsu, percentile, manual |
| `seg_roi_percentile_value` | `85.0` | ROI percentile threshold value |
| `seg_roi_manual_threshold` | `_(empty)_` | ROI intensity threshold for seg_roi_threshold_method=manual, in the segmentation input's units (required by manual; ignored otherwise) |
| `seg_roi_padding` | `5,8,8` | ROI padding (z,y,x pixels) |
| `seg_roi_min_size` | `1000` | Minimum ROI size (voxels) |
| `seg_roi_top_z_include_margin` | `5` | Include margin at top Z |
| `seg_roi_extend_dim_edges` | `True` | Grow the detected ROI through dim but real tissue at the specimen's edges (added in #825). False gives the box ROI detection gave before #825, which reproduces runs made before it (the BFS paper's Figures 2-4). |
| `seg_gpu_roi` | `True` | Use GPU for ROI detection |
| `seg_roi_timeout` | `0` | ROI detection time budget in seconds, checked before each expensive stage (0 = no limit) |
| `seg_skip_roi_if_slow` | `True` | Past seg_roi_timeout, skip the rest of ROI detection and segment the whole volume (else only warn) |
| `seg_save_roi_visualization` | `False` | Save ROI visualization images |
| `seg_save_roi_binary_mask` | `False` | Save ROI binary masks |
| `seg_roi_viz_every_n` | `10` | ROI viz frequency (every N slices) |
| `seg_multi_roi_enable` | `False` | Enable multi-ROI (multiple disconnected regions) |
| `seg_multi_roi_max_components` | `5` | Maximum ROI components |
| `seg_multi_roi_open_radius` | `3` | Morphological opening radius |
| `seg_stitch_percentile_low` | `1.0` | Stitched method percentile low |
| `seg_stitch_percentile_high` | `99.0` | Stitched method percentile high |
| `seg_stitch_norm3d` | `True` | Stitched method normalize 3D |
| `seg_stitch_invert` | `False` | Stitched method invert intensity |
| `seg_stitch_stretch_method` | `Percentile Stretch` | Stitched method stretch type |
| `seg_stitch_enable_percentile_stretch` | `True` | Stitched method enable stretch |
| `seg_stitch_noise_floor_enable` | `False` | Stitched method noise floor |
| `seg_stitch_noise_floor_scale` | `2.0` | Noise floor scale factor (2D-stitched preprocessing) |
| `seg_stitch_noise_floor_min` | `0` | Noise floor minimum value (2D-stitched preprocessing) |
| `seg_stitch_smooth_radius` | `0` | Smoothing radius (2D-stitched preprocessing) |
| `seg_stitch_sharpen_radius` | `0` | Sharpening radius (2D-stitched preprocessing) |
| `seg_stitch_minmax_auto` | `True` | Min/Max stretch: auto per-timepoint tile-norm bounds (robust floor/ceiling, not literal min/max) (2D-stitched); False = fixed bounds held constant across the timelapse |
| `seg_stitch_minmax_min` | `0` | Min/Max stretch: fixed minimum (2D-stitched, used when auto is False) |
| `seg_stitch_minmax_max` | `65535` | Min/Max stretch: fixed maximum (2D-stitched, used when auto is False) |
| `seg_stitch_tile_norm_blocksize` | `0` | Tile normalization blocksize (2D-stitched; 0 = disabled) |
| `seg_stitch_tile_norm_smooth3d` | `0` | Tile normalization 3D smoothing (2D-stitched) |
| `seg_flow_percentile_low` | `1.0` | 3D flows percentile low |
| `seg_flow_percentile_high` | `99.0` | 3D flows percentile high |
| `seg_flow_norm3d` | `True` | 3D flows normalize 3D |
| `seg_flow_invert` | `False` | 3D flows invert intensity |
| `seg_flow_stretch_method` | `Percentile Stretch` | 3D flows stretch type |
| `seg_flow_enable_percentile_stretch` | `True` | 3D flows enable stretch |
| `seg_flow_noise_floor_enable` | `False` | 3D flows noise floor |
| `seg_flow_noise_floor_scale` | `2.0` | Noise floor scale factor (3D-flows preprocessing) |
| `seg_flow_noise_floor_min` | `0` | Noise floor minimum value (3D-flows preprocessing) |
| `seg_flow_smooth_radius` | `0` | Smoothing radius (3D-flows preprocessing) |
| `seg_flow_sharpen_radius` | `0` | Sharpening radius (3D-flows preprocessing) |
| `seg_flow_minmax_auto` | `True` | Min/Max stretch: auto per-timepoint tile-norm bounds (robust floor/ceiling, not literal min/max) (3D-flows); False = fixed bounds held constant across the timelapse |
| `seg_flow_minmax_min` | `0` | Min/Max stretch: fixed minimum (3D-flows, used when auto is False) |
| `seg_flow_minmax_max` | `65535` | Min/Max stretch: fixed maximum (3D-flows, used when auto is False) |
| `seg_flow_tile_norm_blocksize` | `0` | Tile normalization blocksize (3D-flows; 0 = disabled) |
| `seg_flow_tile_norm_smooth3d` | `0` | Tile normalization 3D smoothing (3D-flows) |
| `seg_cell_stitch_percentile_low` | `1.0` | Cell stitched method percentile low |
| `seg_cell_stitch_percentile_high` | `99.0` | Cell stitched method percentile high |
| `seg_cell_stitch_norm3d` | `True` | Cell stitched method normalize 3D |
| `seg_cell_stitch_invert` | `False` | Cell stitched method invert intensity |
| `seg_cell_stitch_stretch_method` | `Percentile Stretch` | Cell stitched method stretch type |
| `seg_cell_stitch_enable_percentile_stretch` | `True` | Cell stitched method enable stretch |
| `seg_cell_stitch_noise_floor_enable` | `False` | Cell stitched method noise floor |
| `seg_cell_stitch_noise_floor_scale` | `2.0` | Noise floor scale factor (cell 2D-stitched preprocessing) |
| `seg_cell_stitch_noise_floor_min` | `0` | Noise floor minimum value (cell 2D-stitched preprocessing) |
| `seg_cell_stitch_smooth_radius` | `0` | Smoothing radius (cell 2D-stitched preprocessing) |
| `seg_cell_stitch_sharpen_radius` | `0` | Sharpening radius (cell 2D-stitched preprocessing) |
| `seg_cell_stitch_minmax_auto` | `True` | Min/Max stretch: auto per-timepoint tile-norm bounds (robust floor/ceiling, not literal min/max) (cell 2D-stitched); False = fixed bounds held constant across the timelapse |
| `seg_cell_stitch_minmax_min` | `0` | Min/Max stretch: fixed minimum (cell 2D-stitched, used when auto is False) |
| `seg_cell_stitch_minmax_max` | `65535` | Min/Max stretch: fixed maximum (cell 2D-stitched, used when auto is False) |
| `seg_cell_stitch_tile_norm_blocksize` | `0` | Tile normalization blocksize (cell 2D-stitched; 0 = disabled) |
| `seg_cell_stitch_tile_norm_smooth3d` | `0` | Tile normalization 3D smoothing (cell 2D-stitched) |
| `seg_cell_flow_percentile_low` | `1.0` | Cell 3D flows percentile low |
| `seg_cell_flow_percentile_high` | `99.0` | Cell 3D flows percentile high |
| `seg_cell_flow_norm3d` | `True` | Cell 3D flows normalize 3D |
| `seg_cell_flow_invert` | `False` | Cell 3D flows invert intensity |
| `seg_cell_flow_stretch_method` | `Percentile Stretch` | Cell 3D flows stretch type |
| `seg_cell_flow_enable_percentile_stretch` | `True` | Cell 3D flows enable stretch |
| `seg_cell_flow_noise_floor_enable` | `False` | Cell 3D flows noise floor |
| `seg_cell_flow_noise_floor_scale` | `2.0` | Noise floor scale factor (cell 3D-flows preprocessing) |
| `seg_cell_flow_noise_floor_min` | `0` | Noise floor minimum value (cell 3D-flows preprocessing) |
| `seg_cell_flow_smooth_radius` | `0` | Smoothing radius (cell 3D-flows preprocessing) |
| `seg_cell_flow_sharpen_radius` | `0` | Sharpening radius (cell 3D-flows preprocessing) |
| `seg_cell_flow_minmax_auto` | `True` | Min/Max stretch: auto per-timepoint tile-norm bounds (robust floor/ceiling, not literal min/max) (cell 3D-flows); False = fixed bounds held constant across the timelapse |
| `seg_cell_flow_minmax_min` | `0` | Min/Max stretch: fixed minimum (cell 3D-flows, used when auto is False) |
| `seg_cell_flow_minmax_max` | `65535` | Min/Max stretch: fixed maximum (cell 3D-flows, used when auto is False) |
| `seg_cell_flow_tile_norm_blocksize` | `0` | Tile normalization blocksize (cell 3D-flows; 0 = disabled) |
| `seg_cell_flow_tile_norm_smooth3d` | `0` | Tile normalization 3D smoothing (cell 3D-flows) |
| `seg_flow3d_smooth` | `2.0` | 3D flow smoothing factor |
| `seg_enable_merged` | `False` | Enable merged cell detection |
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
| `seg_reseg_flow_threshold` | `0.0` | Flow error threshold for merged-nucleus re-segmentation (0 = accept all flows) |
| `seg_reseg_cellprob_threshold` | `0.0` | Cell probability threshold for re-segmentation; lower splits more readily |
| `seg_reseg_min_size` | `1000` | Minimum voxel count for a re-segmented fragment to be kept |
| `seg_reseg_flow3d_smooth` | `1.5` | 3D flow smoothing sigma for re-segmentation (lower preserves finer separations) |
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
| `seg_use_gpu_filtering` | `True` | Use GPU for mask filtering |
| `seg_skip_if_exists` | `False` | Skip if output exists |
| `seg_verbose_logging` | `False` | Verbose logging |
| `seg_brightfield_channel` | `0` | Brightfield channel index for structure segmentation |
| `seg_use_denoised` | `True` | Segment from denoised outputs when available |
| `seg_use_raw` | `False` | Segment from raw extraction outputs instead of preprocessed |
| `seg_model_type` | `cpsam` | Cellpose model type for the direct CLI segmentation request |
| `seg_debug_mode` | `False` | Debug mode |
| `seg_save_preprocess_crops` | `False` | Save preprocessed crops |
| `seg_save_preprocess_seg_crops` | `False` | Save segmentation masks at preprocessed crop resolution |
| `seg_load_from_seg_crops` | `false` | Load segmentation input from previously saved preprocessed crops |
| `seg_fix_fragments_before` | `false` | Fix fragmented masks before merge detection |
| `seg_fix_fragments_after` | `false` | Fix fragmented masks after merge detection |
| `seg_fragment_max_pct` | `10` | Maximum fragment size (percent of parent) to merge |
| `seg_fix_plane_bleed` | `false` | Give voxels Cellpose's 3-D flows carried into a neighbouring nucleus back to it, one z-plane at a time (segmentation/plane_bleed.fix_plane_bleed). A plane piece goes to the nucleus it mostly touches when it is small for its own label or a concave crescent pressed into a convex neighbour. Runs on nuclei before fragment merge and harmonization, with or without cells; refused by the out-of-core path. |
| `seg_mitotic_correction` | `false` | Repair the nuclei masks of strongly anisotropic data (e.g. 2 um planes at 0.26 um pixels) before tracking (segmentation/mitotic_correction.py): join a mitotic figure's pieces, give flow-bleed plane pieces back (includes seg_fix_plane_bleed), join a nucleus cut into pieces, split two nuclei stacked in z, and re-cut boundaries along the nucleus's own curve. With seg_mitotic_correction_membrane_dir it also moves seams onto the membrane and splits labels holding two cells. Fitted on a mouse organoid; leave off for data that segments cleanly. CPU; needs the nuclei intensity volume; refused by the out-of-core path. |
| `seg_mitotic_correction_membrane_dir` | `_(empty)_` | Folder of membrane-channel volumes (e.g. denoised CAAX) for seg_mitotic_correction, one per timepoint, named like the nuclei input with _C<nuclei_channel_index>_ replaced by _C<cyto_channel_index>_. A relative folder is read from the nuclei input's own folder, so '.' is this run's own denoised membrane channel (denoise both channels). Blank = run only the steps that need no membrane. |
| `seg_merge_fragments` | `false` | Merge over-segmented nucleus fragments back into their parent label before the mask is written, via segmentation/fragment_merge.merge_oversegmented_nuclei. Distinct from seg_fix_fragments_before/after, which repair plane-DISCONNECTED voxels inside one label: this joins SEPARATE labels that are pieces of one nucleus. Rule A catches a sliver beside a large parent, Rule B a mitotic ~50/50 split (sphericity-gated), Rule C a crosswise-sliced elongated mitotic figure (cross-contact, shape-agnostic -- the rule that fires on anaphase and telophase chromatin, where merging two halves of a dumbbell LOWERS sphericity and so Rule B cannot help). |
| `seg_reject_hot_specks` | `_(empty)_` | Erase fiducial beads before the merge rules run. A phagocytosed bead segments as a small near-point-source object far brighter than any nucleus (measured: p99 53899 against a population median of 9645, at 218 um^3 against 839); left in it becomes a track and can be absorbed INTO a real nucleus's mask. Blank or false = off. |
| `seg_hot_speck_brightness_factor` | `3.0` | How many times the frame's MEDIAN per-object p99 intensity an object must reach to count as a bead. Relative, not an absolute count, so gain/exposure changes cannot silently switch the test off. 0 disables it. |
| `seg_hot_speck_max_um3` | `600` | A bead must ALSO be smaller than this. Brightness alone would reject a genuinely bright mitotic nucleus, so both conditions are required. |
| `seg_merge_union_max_um3` | `_(empty)_` | Rule D ceiling in um^3 (blank or 0 = rule off). Two TOUCHING labels are merged when their COMBINED volume stays below this and their contact fraction clears the rule's threshold. This is stoichiometry, not geometry: set it below twice the smallest real interphase nucleus and two pieces summing under it cannot BE two nuclei whatever shape they make. It catches the anaphase/telophase halves that Rule B rejects, because merging two lobes of a dumbbell LOWERS sphericity. For H2B (interphase 600-1400 um^3) a 1000 um^3 ceiling was measured to separate cleanly: pairs under it had contact fraction 0.11-0.19 against 0.03-0.04 for the 3000 pairs above it. Contact fraction alone does NOT separate them (real neighbours reach 0.14-0.16), so the ceiling is what makes the rule safe. |
| `seg_merge_rounds` | `1` | How many times to re-run the merge rules on their own output, stopping early when a round changes nothing. MEASURED AS A NO-OP on a lattice H2B series: rounds=1 and rounds=3 gave identical output (1884 objects over 10 frames, 27 Rule D merges), because the union-find already chains merges transitively within a single pass. Default 1; raising it costs a full extra pass per round for no measured gain. Kept because a dataset whose median nucleus volume shifts sharply after merging (Rule A's threshold is a fraction of that median) could behave differently -- measure before raising it. |
| `seg_merge_min_volume_um3` | `_(empty)_` | Objects below this volume are dropped after merging (blank or 0 = keep everything). Applies only when seg_merge_fragments is on. Expressed in um^3 and converted to voxels from the resolved voxel sampling, so the same value carries across datasets with different sampling. Set it to the smallest real nucleus for the biology: for H2B the smallest mitotic nuclei are ~150-200 um^3, so 150 removes apoptotic debris and beads without touching a real nucleus. Leaving it blank keeps sub-nuclear debris, which becomes short spurious tracks downstream. |
| `seg_output_folder` | `_(empty)_` | Custom output folder |

## Tracking

_114 parameter(s) in stage `track`._

| Parameter | Default | Description |
|---|---|---|
| `track_fragment_correction` | `false` | After tracking, merge over-segmented pieces back into their parent and TRACK AGAIN. Uses the one signal a per-frame merger cannot have: how long the object survived. Volume alone cannot separate a piece from a real mitotic nucleus (both are 150-600 um^3), but duration can -- at a ~5 min cadence a real mitotic figure lasts ~9-12 frames. Costs a second tracking pass. |
| `track_fragment_rejoin` | `false` | After tracking, rejoin the pieces a prophase nucleus was segmented into, then TRACK AGAIN. A nucleus that loses a real share of its volume in one frame, while a small piece sits inside the footprint it occupied last frame and touches it more than anything else, gets that piece back. Refuses a real division, whose two daughters conserve the parent's volume. Costs a second tracking pass. |
| `track_appearance_weight` | `0.03` | Weight of the intensity appearance term: the change in a nucleus's mean and std intensity between frames, in units of the frame's spread of those values across nuclei, capped at 1. Breaks near-ties the masks cannot (at 0.03 it can only change a link whose geometric cost margin is under 0.03); larger weights broke more links than they fixed on the CTC training data. Acts only when intensity images are found; 0 disables it. |
| `track_link_model` | `default` | Learned scorer that may veto a division the tracking gates admitted: a small gradient-boosted tree model over the candidate's geometry, sizes, signal, border contact, track history, appearance, link costs and local density, trained on the Cell Tracking Challenge ground truth (scripts/train_tracking_scorer.py). It only refuses candidates the gates already admit, so it never creates a division. 'default' uses the model shipped with BFS2, a path uses that model JSON, 'none' switches it off. |
| `track_intensity_image_folder` | `_(empty)_` | Folder of the intensity volumes the masks were segmented from, matched to the masks by name (<stem>_cp_masks.tif <- <stem>.tif), for the appearance term. Empty uses the project's preprocessed folder for these masks (segmented/<P>_<method> -> preprocessed/<P>). |
| `track_bead_filter` | `false` | This dataset contains fiducial beads: filter them out of tracking. A property of the SAMPLE, unrelated to the Load Data bead_path (the bead stack for channel alignment), which tracking never reads. After tracking, beads are removed -- keeping the best track_bead_keep_fiducials as stage-drift references -- and the masks are TRACKED AGAIN. A detection is removed only when its whole TRACK is bright and small: at least track_bead_min_run consecutive frames above track_bead_min_intensity and under track_bead_max_um3, and at least 80% of that track's own detections bead-like. One frame cannot separate a bead from an anaphase daughter -- both measure p99 48-55k at 326-548 um3 -- and neither can the run length alone; the track must also live track_bead_min_track_frames and move under track_bead_max_motion_um. Reads the intensity volumes the masks were segmented from (see track_bead_image_folder) and needs track_bead_min_intensity; when either is missing the run says so and tracks without it. |
| `track_bead_image_folder` | `_(empty)_` | Folder of intensity volumes for the bead filter, matching the masks by timepoint. Blank (the usual case): track_intensity_image_folder, else the project's preprocessed folder the masks were segmented from (segmented/<P>_<method> -> preprocessed/<P>). Not the Load Data bead_path: that is the channel-alignment bead stack, a separate acquisition. |
| `track_bead_min_intensity` | `0` | Absolute p99 intensity at or above which an object may be a bead, in the units of the preprocessed volumes (48000 on the AICS61 lattice denoised data: beads 51-56k, interphase nuclei below ~37k). Set per dataset, not derived: it depends on the camera, the dye and the denoise rescale, and the one data-derived form tried, a ratio to the frame median, missed 17% of bead detections because a frame crowded with mitotic chromatin lifts the median. 0 with track_bead_filter on: the run says the threshold is missing and tracks without the filter. |
| `track_bead_min_track_frames` | `10` | Frames a track must live before it can be called a bead. A bright+small RUN is NOT enough: on an annotated series, confirmed anaphase nuclei stayed bright and small for 6 frames, so a run rule alone deleted eight real nuclei, six of them mitotic. A fiducial bead is a fixed marker that persists. A second review (2026-09-25) confirmed beads of 25-28 frames that a 35-frame floor let through; nothing but those beads is removed at 10 on that series, and the anaphase tracks that looked bead-like lasted at most 8 frames. Tuned for precision: leaving a bead in costs one object, deleting a mitotic nucleus teaches the model to erase them. |
| `track_bead_max_motion_um` | `2.5` | Mean centroid step, in microns per frame, above which an object moves like a nucleus rather than a fixed fiducial marker. Applied together with track_bead_min_track_frames. This decides what IS a bead; track_bead_fiducial_max_drift_um decides which beads are kept. |
| `track_bead_keep_fiducials` | `5` | Beads KEPT as stage-drift references instead of erased. Deleting every bead destroys the fixed markers downstream drift correction depends on. The best few are retained: full length, least drift, furthest from any nucleus, nearest the coverslip (z minimum). 0 restores the old behaviour of erasing all of them. Retained fiducials are excluded from tracking_statistics.csv, which reports nuclei only. |
| `track_bead_fiducial_max_drift_um` | `3.0` | Upper limit on a fiducial's PEAK per-frame displacement, in microns. NOT 'never moves': the stage itself drifts and that drift is the signal being measured. On the AICS61 lattice series the fiducials peak at 2.51-2.77 um per frame (17-19 voxels) while averaging only 0.46-0.50, so a limit applied to the mean would delete every marker on a drifting stage. |
| `track_bead_fiducial_min_nucleus_dist_um` | `10.0` | How far a fiducial must stay from every nucleus, in microns. A phagocytosed bead travels with the cell and is useless as a drift reference: on the AICS61 series the three beads that were taken up came within 7.8-8.6 um of a nucleus, while every usable fiducial stayed at least 14.9 um away. |
| `track_bead_max_um3` | `600` | Objects at or above this volume are nuclei whatever their intensity. |
| `track_bead_min_run` | `3` | Consecutive frames a track must stay bright AND small before its detections are dropped. This alone does not separate beads from anaphase daughters: annotated daughters stayed bright and small for up to 6 frames. track_bead_min_track_frames and track_bead_max_motion_um are what protect them. |
| `track_merge_split` | `false` | After tracking, split objects the tracks reveal as two nuclei fused, then TRACK AGAIN. A merged object jumps to >=1.6x its own recent volume while covering two nuclei that each have their own history in the previous frame; those two seed a watershed inside it. Refuses a mitotic nucleus flickering between whole and pieces, and any seed covering less than 30% of its own volume. Costs a second tracking pass. |
| `track_merge_split_min_history` | `5` | Frames a candidate's track must LIVE in total for it to seed a split -- not frames it had already run when the merge happened. Those differ: a nucleus entering the field and merging on its second frame has 1 frame of history and 100 frames of life, and judging it on the former threw away real splits. A transient over-segmentation still fails, because a 1-2 frame blip has a short track either way. Lower it and mitotic figures get cut in half. |
| `track_merge_split_min_own_median` | `1.4` | A merged object is split only when its volume reaches this multiple of the merged track's OWN median volume over its whole life. A chronically large nucleus that dips for one frame clears the 1.6x-baseline test the moment it returns to its usual size, because the baseline measured the dip. On the AICS61 series that shape was every reviewer-confirmed false split (0.87-1.24x their own median, against 1.57-2.68x for every confirmed split). Lower it and those return; raise it past about 1.5 and real fusions start being refused. 0 disables the guard. |
| `track_merge_split_next_frame` | `false` | When the previous frame cannot divide a planned merge (its nuclei are already fused there, or were cut short by an earlier split), divide it with the NEXT frame's two nuclei instead -- only if the merged object holds at least 0.9x their usual volumes together (volume conservation) and neither is itself oversized in that frame. Needs track_merge_split. On a 600-frame mouse organoid series it split 14 of 88 merges the previous frame could not: 12 two-nucleus merges and 2 newborn sisters still fused at birth, and refused every single-nucleus case. |
| `track_merge_split_backward` | `false` | When a neighbour swells by a nucleus for up to 3 frames and then divides into its own size plus that nucleus, split the swollen frames backward from the frame it comes apart in, so a newborn daughter that fused into it keeps a mask of her own. Only when the swelling begins as a nucleus beside it divides. Needs track_merge_split. On the Liberali mouse organoid (v5 fine-tune + seg_mitotic_correction) it raised the gold divisions found T13-T272 from 20/26 with 8 false to 21/26 with 7 false, held out unchanged (14/15, 8 false). |
| `track_merge_split_clean_cut` | `false` | After a merge split, give the plane pieces its cut leaves on the wrong side back to the nucleus they touch (the plane-bleed rule of seg_fix_plane_bleed, applied to the new pieces only). Needs track_merge_split; dense frames only. |
| `track_write_corrected_masks` | `false` | Also write the segmentation masks AFTER the tracking corrections (bead removal, mitotic resplit, fragment merge and rejoin, merge splits), keeping segmentation label ids, to segmented/<segmentation folder>_corrected/<position>/<stem>_cp_masks.tif. The original Cellpose masks are never overwritten; point features or harmonization at the corrected folder to use them. Written only when a corrective pass runs. |
| `track_mitotic_resplit` | `false` | After tracking, give a mitotic nucleus back the chromatin the segmentation handed to a touching interphase neighbour, then TRACK AGAIN. The tracks show it: a bright track loses volume while a neighbour within 15 um swells by about as much, for the few frames of the mitosis. Their masks are re-divided on the image: the neighbour is seeded by its own footprint in the frame before, the chromatin outside it goes back to the mitotic nucleus, a second separate chromatin mass becomes a new object (a daughter) and dim haze is dropped. Built on a mouse intestinal organoid H2B light-sheet series (~10 min, 2 um z steps); on in the mouse_organoid profile only. Reads the image the masks were segmented from (see track_mitotic_resplit_image_folder). Costs a second tracking pass. |
| `track_lineage_override_csv` | `_(empty)_` | A curated object_id_to_track_id.csv (BFS's own format: scene_id, timepoint, object_id, track_id, parent_id). After tracking and the corrective passes, the tracker's assignment of detections to tracks and the track parents are replaced by it, and every output -- tracked masks, tracking_data.json, the LUT, the statistics, the GEFF -- is rebuilt from it. Every row must name a detection the run has, or the override is refused and the run's own tracking is kept; run detections it does not cover keep their run identity, renumbered above its largest track id. Blank = off. |
| `track_mitotic_resplit_image_folder` | `_(empty)_` | Folder of the intensity volumes the masks were segmented from, for the mitotic resplit, matched to the masks by name. Blank (the usual case): track_intensity_image_folder, else the project's preprocessed folder the masks were segmented from (segmented/<P>_<method> -> preprocessed/<P>). |
| `track_fragment_max_frames` | `5` | A sub-interphase track this short or shorter is treated as an over-segmented piece. Keep it well BELOW the number of frames a real mitotic figure spans at your cadence (~9-12 frames at 5 min), or real mitotic nuclei will be merged away. |
| `track_fragment_max_um3` | `600` | Only tracks whose median volume is below this are eligible. Set it to the bottom of the interphase range (H2B: 600 um^3) so a whole nucleus is never treated as a piece. |
| `track_fragment_union_max_um3` | `1600` | A piece is merged only when piece + parent stays below this, so a piece cannot be glued onto a nucleus that is already whole. Set just above the top of the interphase range. |
| `track_profile` | `auto` | Tracking profile for this dataset. auto: when tracking is set up for a run, detect it from the acquisition -- Zeiss Lattice Lightsheet data (CZI Microscope 'Lattice Lightsheet' / AcquisitionMode 'LatticeLightsheet', also carried into stitched OME-TIFFs) or dataset_modality=lattice_lightsheet gets the 'lattice' profile, the Figure 5 lattice settings, written into every tracking setting still at its default; a setting you changed is kept. Anything else is left on the defaults. Once applied this row holds the profile name and the CSV is used as written. none: never apply a profile automatically (turning the profile off on the Track page also restores the defaults it replaced). |
| `track_method` | `overlap` | Frame-linking method. overlap (Hungarian assignment on an overlap + distance cost) is the only one implemented; hungarian and hybrid are older names for it and run the same matcher |
| `track_search_radius` | `auto` | Search radius (auto or pixels) |
| `track_search_radius_um` | `25.0` | Search radius in micrometers (physical units) |
| `track_physical_units` | `False` | Use physical units (µm) instead of pixels |
| `track_masks_folder` | `_(empty)_` | Input mask folder for tracking |
| `track_mask_channel_index` | `_(empty)_` | Channel index filter for selected tracking mask source |
| `track_mitosis_detection` | `True` | Enable mitosis detection (read by the tune-tracking sweep harness) |
| `track_gap_closing` | `True` | Enable gap closing |
| `track_max_gap` | `3` | Maximum gap length |
| `track_gap_frames` | `2` | Max frames to skip when linking |
| `track_anisotropy` | `True` | Enable anisotropy correction |
| `track_size_weight` | `0.3` | Weight for size similarity in cost function |
| `track_motion_weight` | `0.0` | Weight for motion prediction in cost function |
| `track_global_window` | `6` | Global tracking window size |
| `track_max_jump_factor` | `1.5` | Max jump multiplier for search radius |
| `track_max_z_step` | `5.0` | Max Z movement per frame (µm). Converted to voxels using voxel_z_um; the gate adds one z-slice for centroid quantisation. |
| `track_dist_weight_in_cost` | `0.10` | Distance weight in cost function |
| `track_min_overlap_fraction` | `0.03` | Minimum overlap fraction for linking |
| `track_split_on_outlier_step` | `True` | Split tracks on outlier steps |
| `track_outlier_k_sigma` | `3.0` | Outlier detection threshold (sigma) |
| `phenotype_split` | `False` | Enable phenotype-based track splitting using classifier predictions |
| `phenotype_split_predictions` | `_(empty)_` | Path to predictions CSV (auto-detected from classify stage if empty) |
| `phenotype_split_transitions` | `_(empty)_` | Phenotype transitions that trigger splits (e.g. mitotic:interphase) |
| `phenotype_split_confidence` | `0.5` | Minimum prediction confidence for phenotype splitting |
| `track_allow_division` | `True` | Enable tracking of dividing cells |
| `track_mitosis_cost_threshold` | `0.7` | Mitosis: both parent→daughter link costs must be below this to call a division (lower = stricter) |
| `track_daughter_max_distance_factor` | `2.0` | Mitosis: max daughter-from-parent distance as a factor of the base link distance; used only with track_global_window 0 (the sliding-window tracker runs no volume mitosis detection) |
| `track_daughter_volume_ratio_max` | `3.0` | Mitosis: max allowed volume ratio between the two daughters; used only with track_global_window 0 (the sliding-window tracker runs no volume mitosis detection) |
| `track_mitosis_volume_percentile` | `25.0` | Mitosis: percentile of a track's volumes defining its normal pre-division volume; used only with track_global_window 0 (the sliding-window tracker runs no volume mitosis detection) |
| `track_min_track_length_for_mitosis` | `3` | Mitosis: a parent must persist at least this many frames before it may divide; used only with track_global_window 0 (the sliding-window tracker runs no volume mitosis detection) |
| `track_mitosis_phenotype_validation` | `False` | Mitosis: use the classifier phenotype (metaphase/anaphase) as an orthogonal check to recover under-segmented daughters / reject volume-only false divisions (reuses phenotype_split_predictions) |
| `track_min_length` | `1` | Minimum track length (frames); 1=disabled |
| `track_max_length` | `0` | Maximum track length (0=unlimited) |
| `track_min_displacement` | `0.0` | Minimum total displacement (pixels) |
| `track_max_displacement` | `0.0` | Maximum total displacement (0=unlimited) |
| `track_min_volume_um3` | `0.0` | Drop nuclei below this volume (µm³) at extraction; 0=no filter |
| `track_start_before` | `0` | Must start before this frame (0=disabled) |
| `track_end_after` | `0` | Must end after this frame (0=disabled) |
| `track_max_gap_frac` | `1.0` | Max fraction of track that can be gaps |
| `track_remove_edge` | `False` | Remove tracks touching image edges |
| `track_remove_incomplete` | `False` | Remove tracks not spanning full series |
| `track_remove_div_artifacts` | `False` | Remove short daughter tracks |
| `track_use_gpu` | `True` | GPU acceleration for tracking |
| `track_gpu_device` | `auto` | GPU device ID |
| `track_gpu_devices` | `auto` | GPU device IDs (comma-separated, or 'auto' for all) |
| `track_gpu_slots_per_device` | `1` | Max concurrent tracking tasks per GPU |
| `track_gpu_auto_tune` | `True` | Auto-tune tracking GPU slots |
| `track_workers` | `8` | Worker threads for tracking |
| `track_min_division_separation` | `5` | Minimum frames between successive divisions of one track |
| `track_output_folder` | `_(empty)_` | Explicit tracking output folder override (empty = auto) |
| `track_output_format` | `csv` | Output format: parquet, csv, hdf5 |
| `track_skip_existing` | `False` | Skip if tracking output exists |
| `track_debug` | `False` | Debug mode for tracking |
| `track_ooc` | `False` | Out-of-core tracking for frames too large for memory: each frame is read a z-slab at a time together with the frame before it, and the tracker keeps only per-object tables (sizes, centroids, overlaps between consecutive frames), so memory follows the number of objects rather than the number of voxels. Tracks, lineage and tracked masks are the same as without it. The corrective second passes (bead filter, fragment correction, rejoin, merge split) work on each object's bounding box, read from the file on demand. |
| `track_ooc_ram_gb` | `8.0` | Host memory (GB) for the z-slabs an out-of-core tracking pass holds at once (track_ooc). |
| `track_dump_diagnostics` | `False` | Write per-link track_link_diagnostics.parquet (cost matrix + chosen links) for the lineage-QC export; no effect on tracking results |
| `track_compact_ids` | `_(empty)_` | Renumber tracks to a contiguous 1..N after every deletion (mitosis rewiring, fragment correction, continuation merge, quality filters). Without it the tracked masks carry a sparse label space -- one real series produced 388 tracks numbered 1..565 with 177 holes. Off by default because it shifts the label space, which would invalidate annotations saved against an earlier run. |
| `track_merge_continuations` | `False` | Post-tracking cleanup: merge single-child continuation-relabel tracks (fragmentation) into one track. Only clean relabels merge; ratio~0.5 half-divisions are left alone |
| `track_continuation_max_gap` | `2` | Continuation merge: max frame gap between parent end and child start |
| `track_continuation_ratio_lo` | `0.7` | Continuation merge: min child/parent volume ratio to treat a single-child link as a relabel |
| `track_continuation_ratio_hi` | `1.4` | Continuation merge: max child/parent volume ratio to treat a single-child link as a relabel |
| `track_continuation_max_dist_um` | `15.0` | Continuation merge: max parent-child centroid distance (micrometers) to merge |
| `track_division_recovery` | `False` | Post-tracking division recovery: link a parent track that simply ENDS to the two brand-new unparented tracks that are its daughters. The per-frame detectors need the parent to survive the division, so this topology is invisible to them; 19 of 92 divisions were missed this way on a validated series. Writes lineage links only -- no track is created, deleted or renumbered |
| `track_division_recovery_max_dist_um` | `11.0` | Division recovery: max daughter-from-parent centroid distance (micrometers); measured range on confirmed divisions was 6.9-9.9 |
| `track_division_recovery_conservation_lo` | `0.6` | Division recovery: min combined daughter volume as a fraction of the parent; material does not vanish across one frame (measured 0.62-1.10) |
| `track_division_recovery_conservation_hi` | `1.25` | Division recovery: max combined daughter volume as a fraction of the parent |
| `track_division_recovery_ratio_max` | `1.5` | Division recovery: max volume ratio between the two daughters; sister nuclei are near-equal (measured 1.00-1.35) |
| `track_division_birth_order` | `False` | Mitosis cleanup: a mother left with more than two daughters first loses the ones born while she was still alive (she did not divide into them), instead of keeping the two longest, which can keep one daughter from each of two events and break the real division |
| `track_sister_refusion_max_frames` | `1` | Mitosis cleanup: a daughter of up to this many frames whose mask then fuses into its own sister was half of a mother cut in two by segmentation, so the division is removed. 1 tests one-frame daughters only; the Liberali mouse organoid's 8:1 sampling needs 10 |
| `track_reclaim_stolen_daughters` | `False` | Mitosis repair: when a neighbour that kept its own size took a dividing mother's second daughter, give the daughter back, so the mother divides and no daughter keeps her id |
| `track_reclaim_lag_frames` | `0` | Mitosis repair: frames the true mother's volume drop may sit off a stolen daughter's birth, with volumes read as 3-frame medians (a daughter fused into a neighbour for a frame). 0 tests the birth frame only; the Liberali mouse organoid needs 1 |
| `track_merge_hidden_max_frames` | `2` | Merge-hidden rejoin: a nucleus the segmentation fused into a neighbour for up to this many frames gets its own track back when it re-emerges. The Liberali mouse organoid needs 10 |
| `track_merge_hidden_newborn_daughters` | `False` | Merge-hidden rejoin: also give a newborn daughter that fused into a neighbour her own track back when the neighbour comes apart, so her mother's division is kept |
| `track_save_tracked_masks` | `True` | Write per-timepoint *_tracked.tif label masks (default True; set False for fast param-tuning when only the lineage/geff is needed) |
| `track_save_merged_masks` | `False` | Write a subfolder of TIFF masks containing only nuclei flagged as merged (for napari inspection) |
| `track_save_mitosis_masks` | `False` | Write a subfolder of TIFF masks containing mitotic parent/daughter nuclei (for napari inspection) |
| `track_export_geff` | `True` | Export the tracking lineage graph as a geff (Graph Exchange File Format) Zarr store (tracking_graph.geff) |
| `post_filter` | `False` | Enable trajectory post-filtering after tracking |
| `post_filter_batch_size` | `1000` | Post-filter: tracks per processing batch |
| `post_filter_min_track_len` | `10` | Post-filter: min length for tracks starting after the early-timepoint threshold |
| `post_filter_early_tp` | `10` | Post-filter: timepoint threshold separating early from late track starts |
| `post_filter_max_dpf` | `50.0` | Post-filter: max displacement per frame |
| `post_filter_max_total` | `300.0` | Post-filter: max total displacement |
| `post_filter_max_area_cv` | `0.5` | Post-filter: max area coefficient of variation |
| `post_filter_max_disp_cv` | `1.0` | Post-filter: max displacement coefficient of variation |

## Feature Extraction

_102 parameter(s) in stage `features`._

| Parameter | Default | Description |
|---|---|---|
| `feat_struct_volume` | `True` | Measure structure volume (voxels, um3, fraction) per compartment from *_megaseg/nellie_masks |
| `feat_struct_intensity` | `True` | Measure structure-channel intensity stats within structure-compartment overlap |
| `feat_struct_instances` | `True` | Per-structure-object tables (<features>_structure_<engine>_C<ch>.csv: shape, intensity, parent nucleus/cell ids) + per-compartment counts and aggregates |
| `feat_gpu_basic_enabled` | `True` | Enable GPU basic measurements (fast intensity stats) |
| `feat_basic_metrics` | `voxels,int_mean,int_std` | GPU intensity statistics to compute |
| `feat_position_metrics` | `centroid,bbox` | Position metrics: centroid, bbox |
| `feat_channels` | `0` | Channels to measure |
| `feat_all_timepoints` | `true` | Process all timepoints |
| `feat_start_tp` | `0` | Start timepoint |
| `feat_end_tp` | `-1` | End timepoint (-1=all) |
| `feat_tp_step` | `1` | Timepoint step interval |
| `feat_gpu_slots` | `2` | Concurrent GPU slots |
| `label_free_models` | `_(empty)_` | LF models that produced channels in this project (e.g. nuclei,cell; empty = none) |
| `feat_gpu_auto_tune` | `True` | Auto-tune feature GPU slot count |
| `feat_input_source` | `_(empty)_` | Input source directory for feature extraction |
| `track_input_source` | `_(empty)_` | Batch features: tracked-directory prefix to read ({name}_tracked; empty = auto) |
| `feat_plate_metadata_csv` | `_(empty)_` | Plate site table (plate_sites.csv or a filelist with Metadata_* columns); adds Metadata_Source/Batch/Plate/Well/Site to every object row (empty = off) |
| `feat_plate_annotations` | `_(empty)_` | Per-well perturbation table (CSV/Parquet keyed Metadata_Plate + Metadata_Well) joined onto the plate columns; needs feat_plate_metadata_csv (empty = off) |
| `feat_plate_annotation_columns` | `_(empty)_` | Comma-separated annotation columns to carry (empty = all non-key columns) |
| `feat_write_batch_metadata` | `False` | Write features/batch_metadata.csv (plate, well, instrument, date, black reference, channel settings per scene) after the features table; reads each source file's header |
| `emb_enabled` | `False` | Add self-supervised image embeddings (emb_<model>_<i> columns) to the feature table |
| `emb_model_dir` | `models/embeddings` | Embedding model folder holding <name>/config.yaml + weights (relative = under the working directory, the project or the install; `bfs models fetch-embedding <name>` fills it) |
| `emb_models` | `_(empty)_` | Comma-separated embedding models to run (empty = every model in emb_model_dir) |
| `emb_level` | `fov` | Embedding level: fov (one vector per field of view, replicated onto its objects, plus an embeddings/*_fov_embeddings.parquet sidecar) or object (one masked crop per object, 2-D) |
| `emb_batch_size` | `64` | Crops per embedding model forward pass |
| `emb_crop_size` | `0` | Object-level crop size in pixels (0 = the model's own crop size) |
| `emb_channel_order` | `_(empty)_` | Comma-separated channel indices fed to the model's input channels in order (empty = channels 0..n-1; DINOv2 JUMP expects DNA,ER,RNA,AGP,Mito) |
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
| `feat_shape_basic` | `_(empty)_` | Basic shape metrics to compute (empty = none; non-empty auto-enables CellProfiler sizeshape) |
| `feat_shape_advanced` | `_(empty)_` | Advanced shape metrics to compute |
| `feat_percentiles` | `_(empty)_` | Intensity percentiles to compute (empty = none; non-empty auto-enables CellProfiler intensity) |
| `feat_cp_areashape` | `_(empty)_` | CellProfiler AreaShape metrics to compute |
| `feat_cp_intensity` | `_(empty)_` | CellProfiler Intensity metrics to compute |
| `feat_cp_texture` | `_(empty)_` | CellProfiler Texture metrics to compute (empty = none) |
| `feat_cp_neighbors` | `_(empty)_` | CellProfiler Neighbors metrics to compute (empty = none) |
| `feat_neighbors` | `False` | Compute request-level neighbor metrics |
| `feat_n_neighbors` | `5` | Neighbor metrics: number of nearest neighbors |
| `feat_n_rings` | `5` | Radial metrics: number of concentric rings |
| `feat_radial` | `False` | Compute radial distribution metrics |
| `cp_granularity_image_sample` | `0.25` | CellProfiler granularity: image subsampling fraction |
| `cp_radial_max_radius` | `100` | CellProfiler radial metrics: max radius in pixels |
| `cp_timing_logs` | `True` | Log per-metric CellProfiler timing |
| `cp_enable_overlap` | `False` | CP: Object overlap metrics |
| `cp_enable_pearson` | `False` | CP: Pearson correlation (colocalization) |
| `cp_enable_manders` | `False` | CP: Manders coefficients (colocalization) |
| `cp_enable_costes` | `False` | CP: Costes correlation (colocalization) |
| `cp_enable_rwc` | `False` | CP: Rank-weighted colocalization |
| `cp_enable_coloc_overlap` | `False` | CP: Overlap coefficient and K1/K2 (colocalization) |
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
| `cp_enable_sizeshape_moments` | `False` | CP: Emit 3D moment/inertia features (matches CPU schema; ~3x sizeshape cost) |
| `cp_coloc_threshold` | `15` | CP: Colocalization threshold percentile |
| `cp_neighbor_mask` | `Same as primary` | Mask for neighbor detection |
| `cp_neighbor_distance_method` | `Adjacent (touching)` | Neighbor detection method |
| `cp_neighbor_expand_distance` | `5` | Neighbor expansion distance (pixels) |
| `cp_neighbor_mask_path` | `_(empty)_` | Relative path to neighbor detection mask directory |
| `cp_neighbor_mask_pattern` | `_(empty)_` | Glob pattern for neighbor mask files |
| `feat_compartment_encoding` | `Column prefix (nuclei_Area, cyto_Area)` | Multi-compartment column encoding |
| `feature_output_format` | `parquet` | Output format: parquet, csv, hdf5 |
| `feat_output_add_timestamp` | `False` | Add timestamp to output filename |
| `feat_csv_compression` | `none` | CSV output compression: none, gzip, bz2 |
| `feat_skip_if_exists` | `false` | Skip feature extraction if output already exists |
| `feat_masks_count` | `0` | Number of configured mask sets (see feat_mask_sets) |
| `feat_mask_sets` | `_(empty)_` | JSON blob of mask sets: [{"dir":..., "pattern":..., "label":...}, ...] |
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
| `feat_chunk_size` | `4` | Timepoints per feature-extraction chunk |
| `feat_memory_limit` | `32` | Feature-extraction memory budget in GB |

## Analytics

_3 parameter(s) in stage `analytics`._

| Parameter | Default | Description |
|---|---|---|
| `analytics_catalog_dir` | `_(empty)_` | Override location for the global feature catalog (default: ~/.bfs2/catalog) |
| `analytics_auto_register` | `True` | Auto-register feature runs to the catalog after run_features() completes |
| `analytics_default_union_mode` | `by_name` | DuckDB union mode for cross-run aggregation: all \| by_name \| intersect |

## Visualization

_69 parameter(s) in stage `visualization`._

| Parameter | Default | Description |
|---|---|---|
| `viz_colormap` | `gray` | Image colormap |
| `viz_selected_annotation_file` | `_(empty)_` | Annotation file selected in the data viewer (empty = latest) |
| `dist_features` | `_(empty)_` | Feature-distribution figure: features to plot (empty = auto) |
| `track_metrics` | `track_length,velocity` | Track-statistics figure: metrics to plot |
| `viz_auto_contrast` | `True` | Auto contrast adjustment |
| `viz_3d` | `False` | Enable 3D rendering mode |
| `viz_label_colormap` | `default` | Labels colormap |
| `viz_tracks_display` | `both` | Track display mode |
| `viz_outlines` | `False` | Show label outlines only |
| `viz_image_sources` | `_(empty)_` | Comma-separated napari image source picks |
| `viz_mask_sources` | `_(empty)_` | Comma-separated napari mask source picks |
| `viz_data_source` | `Local TIFs` | Napari data source: Local TIFs, OME-Zarr (Postprocessed), Network OME-Zarr Path |
| `viz_network_zarr_root` | `_(empty)_` | Network ZarrOut root path for Network OME-Zarr data source |
| `viz_network_image_sources` | `_(empty)_` | Comma-separated network napari image source picks |
| `viz_network_mask_sources` | `_(empty)_` | Comma-separated network napari mask source picks |
| `viz_enable_annotations` | `False` | Enable annotation mode in the napari launch |
| `viz_template_source` | `Mitotic Stages (Default)` | Annotation template source for napari |
| `viz_template_name` | `custom_annotation_template` | Custom annotation template name |
| `viz_template_format` | `JSON` | Annotation template save format: JSON, CSV |
| `viz_annotation_save_name` | `annotations` | Annotation output file name |
| `viz_ann_add_timestamp` | `True` | Add timestamp to annotation output file |
| `viz_custom_classes` | `_(empty)_` | Comma-separated custom annotation class labels |
| `viz_export_name` | `training_annotations` | Annotation training-export file name |
| `viz_export_format` | `CSV` | Annotation training-export format: CSV, JSON |
| `viz_export_add_timestamp` | `True` | Add timestamp to annotation training-export file |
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

_34 parameter(s) in stage `classification`._

| Parameter | Default | Description |
|---|---|---|
| `cls_model_type` | `random_forest` | Classifier model type |
| `classify_use_gpu` | `True` | Use GPU acceleration for classifier training and inference |
| `cls_cv_folds` | `5` | Cross-validation folds |
| `cls_normalize` | `standard` | Feature normalization: standard, minmax, none |
| `cls_custom_classes` | `_(empty)_` | Custom class labels (comma-separated) |
| `cls_use_top_features` | `False` | Use top features only |
| `cls_n_top_features` | `50` | Number of top features to use |
| `cls_pool_project_roots` | `_(empty)_` | Project roots pooled for multi-project classifier training (semicolon-separated) |
| `cls_pool_search_dir` | `_(empty)_` | Folder scanned for poolable BFS projects (defaults to the parent of the project root) |
| `cls_min_confidence` | `0.5` | Minimum classification confidence |
| `cls_feature_families` | `_(empty)_` | Feature families a classifier trains on, comma-separated union of gpu, cp, emb, emb:<model> (empty = every feature column) |
| `cls_bench_feature_sets` | `gpu+cp,gpu,cp` | Comma-separated feature sets to benchmark on identical scene-grouped folds: gpu, cp, emb, emb:<model>, gold, all, or a+b unions |
| `cls_bench_extra_tables` | `_(empty)_` | Comma- or semicolon-separated tables keyed (scene_id, timepoint, object_id) joined onto the feature table before benchmarking, e.g. embedding parquets |
| `cls_bench_gold_model` | `_(empty)_` | Classifier pickle supplying the 'gold' feature set and the primary model's hyperparameters (empty = none) |
| `cls_bench_model_type` | `random_forest` | Primary model scored for every feature set, next to the linear probe and kNN |
| `cls_bench_folds` | `5` | Benchmark folds |
| `cls_bench_repeats` | `5` | Benchmark repeats (folds are redrawn per repeat with seed + repeat) |
| `cls_bench_seed` | `0` | Benchmark seed |
| `cls_bench_merge_classes` | `_(empty)_` | Benchmark class merging: empty = none, 'default' = interphase/mitotic/apoptotic, or 'class=coarse,...' |
| `cls_bench_output_dir` | `reports/classifier_benchmark` | Benchmark output folder (relative = under the project root) |
| `cls_template_source` | `Mitotic Stages (Default)` | Annotation template source |
| `cls_annotation_save_name` | `annotations` | Annotation file name |
| `cls_ann_add_timestamp` | `True` | Add timestamp to annotation file |
| `cls_use_balanced_weights` | `False` | Use class-balanced sample weights during training |
| `cls_min_samples_leaf` | `1` | Random-forest minimum samples per leaf (1 = scikit-learn default). Larger values raise recall and false positives together |
| `cls_compare_leaf_sizes` | `False` | After training, score leaf sizes 1-20 on held-out scenes and save the comparison table |
| `cls_ann_file_mode` | `New annotation file` | Annotation file mode: New annotation file or Existing annotation file |
| `cls_ann_existing_file` | `_(empty)_` | Path to existing annotation file (used when cls_ann_file_mode selects existing) |
| `cls_model_file` | `_(empty)_` | Path to trained model file |
| `classification_model_dir` | `models/classification` | Directory of bundled classifiers resolved by name (project-local models take priority) |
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

_36 parameter(s) in stage `load_data`._

| Parameter | Default | Description |
|---|---|---|
| `crop_enabled` | `False` | Enable 3D bounding box cropping |
| `crop_use_label_free` | `False` | Use label-free prediction for crop ROI detection |
| `crop_save_outputs` | `False` | Save ROI visualization and histogram stats to LoadData folder |
| `crop_percentage` | `115` | Crop percentage (5-200%, >100% pads ROI) |
| `crop_xy_only` | `False` | Crop XY only |
| `crop_remove_zero_padding` | `False` | Remove zero-padded borders |
| `crop_use_specific_timepoint` | `False` | Use specific timepoint for crop |
| `crop_timepoint` | `0` | Timepoint for crop calculation |
| `crop_roi_channel` | `0` | Channel for ROI detection |
| `crop_min_roi_x` | `256` | 3D crop: minimum ROI width in X voxels |
| `crop_min_roi_y` | `256` | 3D crop: minimum ROI height in Y voxels |
| `crop_min_roi_z` | `10` | 3D crop: minimum ROI depth in Z voxels |
| `crop_z_detect_channels` | `_(empty)_` | Comma-separated channel indices for Z-extent detection |
| `crop_z_obj_count` | `True` | 3D-bbox Z-extent from a per-slice OBJECT count instead of a pixel fraction: count compact bright connected components per slice and set the Z end at the last slice with any. Robust to autofluorescence / out-of-focus scatter, which stays above the noise floor well past the objects (fooling a pixel-fraction) but forms no compact objects. Computed on the original volumes before the BR rescale. GPU-accelerated (batched in-slice connected components). |
| `crop_z_obj_min_area` | `30` | Only used when crop_z_obj_count=True: minimum connected-component area (px) to count as a nucleus/membrane object. Excludes single-pixel noise specks. Lower to keep dimmer/smaller boundary objects. |
| `crop_z_obj_max_area` | `4000` | Only used when crop_z_obj_count=True: maximum connected-component area (px) to count as an object. Excludes very large diffuse blobs. Raise if objects are larger at your resolution. |
| `crop_z_obj_min_count` | `1` | Only used when crop_z_obj_count=True: minimum number of compact objects a slice must have to be inside the Z-extent. 1 = most inclusive (stop at the last slice with any object). |
| `crop_z_obj_min_count_frac` | `0.10` | Only used when crop_z_obj_count=True: a slice must also reach this fraction of the PEAK per-slice object count to be inside the Z-extent. Scales the floor to how dense the sample is, so a stack whose empty planes still yield a stray object or two does not extend the Z range to the full stack. 0 disables (crop_z_obj_min_count alone). |
| `crop_z_obj_pad` | `4` | Only used when crop_z_obj_count=True: extend the object-count Z bounds by this many slices on each side (clamped to the stack). A small generous margin so dim boundary slices just past the last countable object are kept (bias toward more slices, never crop too early). |
| `crop_z_scatter_fallback` | `True` | Only used when crop_z_obj_count=True: when the object-count Z-extent covers the WHOLE stack (no boundary found), trim the stack ends where the object count still sees objects but no nucleus-scale band-pass blob (DoG, thresholded per slice against its own noise) persists across 3 slices inside the XY box. Granular-scatter plates (e.g. 3500008806) make the far side's out-of-focus glow break into thousands of compact noise objects on every slice, which the object count cannot tell from nuclei. Only a run of >= crop_z_scatter_min_trim such end slices is trimmed; extents that already end inside the stack, and XY-only crops, are never changed. |
| `crop_z_scatter_min_trim` | `10` | Only used by crop_z_scatter_fallback: the fewest contiguous end slices it may trim. A slice is trimmable only when the object count calls it occupied but it holds no band-pass blob persisting across 3 slices; a shorter run is left alone, so sparse real tissue at the stack ends is never shaved off. |
| `crop_xy_mip_stretch_pct` | `98.5` | XY-crop detection: high percentile for contrast-stretching the ROI-channel Z-MIP before a low Otsu threshold finds the tissue edge. A LOW value (98-99) blows out the brightest few % of pixels so the DIM membrane edge survives — missing dim edge signal (cropping into tissue) is worse than saturating hot pixels. Robust to granular out-of-focus scatter that makes a raw percentile/robust threshold blow the XY box up to the full frame. |
| `crop_xy_mip_close_iter` | `10` | XY-crop detection: binary_closing iterations to consolidate the fragmented membrane MIP mask into a solid tissue region before taking its largest-connected-component bbox. Larger = fills bigger gaps in the membrane network. |
| `crop_xy_mip_open_iter` | `3` | XY-crop detection: binary_opening iterations to drop isolated scatter specks from the membrane MIP mask before the largest-connected-component bbox. Larger = removes bigger specks (raise if peripheral scatter still inflates the XY box). |
| `crop_use_gpu` | `True` | Use GPU for crop calculation |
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

_7 parameter(s) in stage `metadata`._

| Parameter | Default | Description |
|---|---|---|
| `voxel_xy_um` | `_(empty)_` | XY pixel size in micrometers |
| `frame_interval_min` | `_(empty)_` | Minutes per frame (time axis for exports/metrics; blank = label frames by index) |
| `voxel_z_um` | `_(empty)_` | Z step size in micrometers |
| `pixel_size_xy` | `_(empty)_` | XY pixel size in micrometers (alias for voxel_xy_um) |
| `anisotropy_ratio` | `_(empty)_` | Z/XY anisotropy ratio |
| `voxel_xy_um_from_file` | `_(empty)_` | XY pixel size last copied from image metadata ('unknown' = the data reported none). Bookkeeping: voxel_xy_um differing from it is a user override that file metadata never replaces. Blank = not yet recorded. |
| `voxel_z_um_from_file` | `_(empty)_` | Z step last copied from image metadata ('unknown' = the data reported none). Bookkeeping: voxel_z_um differing from it is a user override that file metadata never replaces. Blank = not yet recorded. |

## Pipeline

_15 parameter(s) in stage `pipeline`._

| Parameter | Default | Description |
|---|---|---|
| `pipeline_run_preprocess` | `True` | Run preprocessing |
| `pipeline_run_segment` | `True` | Run segmentation |
| `pipeline_run_features` | `True` | Run feature extraction |
| `pipeline_run_classify` | `False` | Run classification |
| `pipeline_run_track` | `True` | Run tracking |
| `pipeline_run_plugins` | `False` | Run selected plugins (custom analyses) |
| `pipeline_run_postprocess` | `False` | Run postprocessing |
| `pipeline_run_profiling` | `False` | Run profiling |
| `pipeline_dry_run` | `False` | Validate configuration without running |
| `pipeline_use_gpu` | `True` | Pipeline page: run stages with GPU enabled |
| `pipeline_continue_on_error` | `False` | Pipeline page: continue with remaining files after a failure |
| `pipeline_force_rerun` | `False` | Force rerun ignoring existing outputs |
| `pipeline_continue_from` | `beginning` | Resume from stage: beginning, last_completed, or stage name |
| `pipeline_selected_scenes` | `_(empty)_` | Comma-separated scenes to process (empty = all) |
| `recipe_id` | `_(empty)_` | Recipe or preset these processing settings came from (set when one is applied; recorded with any setting changed since in the OME-Zarr provenance) |

## Plugins

_1 parameter(s) in stage `plugins`._

| Parameter | Default | Description |
|---|---|---|
| `plugin_selected` | `_(empty)_` | Comma-separated plugin names to run in the plugins stage |

## Postprocess

_50 parameter(s) in stage `postprocess`._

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
| `post_chunk_mode` | `auto` | Chunking mode: auto (targets ~16 MB per chunk, fastest to read), fixed (xy_chunk/z_chunk), or nvme (one chunk per volume - fastest to write, ~7x slower to read) |
| `post_xy_chunk` | `1024` | XY chunk size for zarr |
| `post_z_chunk` | `8` | Z chunk size for zarr (fixed mode). 8 planes is ~14 MB on a 917x958 uint16 stack, which reads fastest |
| `post_full_xy_chunk` | `False` | Use full XY extent as chunk size |
| `post_full_z_chunk` | `False` | Use full Z extent as chunk size |
| `post_clevel` | `1` | Compression level (0-5) |
| `post_compression_backend` | `blosc` | Compression backend |
| `post_threads` | `8` | Threads per worker |
| `post_workers` | `4` | Parallel workers |
| `post_gpu_batch_size` | `8` | Volumes per GPU batch encode (nvCOMP). Higher=faster but more VRAM. 4=safe, 8=balanced, 12=aggressive. |
| `post_prefetch_readers` | `4` | Prefetch reader count |
| `post_zarr_format` | `2` | Zarr format version: 2 (default, widest viewer compatibility) or 3. Sharding (post_sharding_enabled) needs 3 |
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
| `post_manifest_grouping` | `per_scene` | Manifest grouping mode: per_scene, per_type (anything else groups per_scene) |
| `post_include_performance_report_artifacts` | `false` | Include performance report artifacts in packaging |
| `post_include_config_artifacts` | `true` | Include config artifacts in packaging |

## Profiling

_18 parameter(s) in stage `profiling`._

| Parameter | Default | Description |
|---|---|---|
| `prof_feature_table` | `_(empty)_` | Feature table to profile (blank = <project>/features/features.parquet) |
| `prof_feature_families` | `all` | Feature columns to profile, by prefix: cp, gpu, emb (comma-separated) or all |
| `prof_aggregation_level` | `well` | Profile level: site or well (objects -> sites -> wells) |
| `prof_aggregation_statistic` | `median` | Aggregation statistic: median or mean |
| `prof_corrections` | `mad` | Batch-correction steps, comma-separated from sphering, mad, harmony (always run in the paper's order; the paper uses all three, sphering needs more control wells than features, harmony needs bfs2[harmony]) |
| `prof_feature_selection` | `True` | pycytominer feature selection on hand-crafted (cp_/gpu_) columns |
| `prof_batch_column` | `Metadata_Batch` | Experimental batch column (Harmony variable; retrieval positives differ in it) |
| `prof_control_column` | `Metadata_control_type` | Column marking negative-control wells |
| `prof_control_label` | `negcon` | Value of the control column for negative controls (sphering reference, never retrieved) |
| `prof_perturbation_column` | `Metadata_broad_sample` | Column(s) naming the perturbation, comma-separated; the first non-empty one per well wins |
| `prof_annotation_column` | `Metadata_paper_target` | Annotation NSCB retrieves by (gene target) |
| `prof_tasks` | `PNSB,PNSBW,NSCB` | Retrieval tasks to score, comma-separated from PNSB, PNSBW, NSCB |
| `prof_null_size` | `100000` | copairs mAP null distribution size |
| `prof_fdr_threshold` | `0.05` | Benjamini-Hochberg significance level for retrieved groups |
| `prof_map_thresholds` | `0.25,0.5,0.75,0.95` | mAP levels at which retrieved groups are counted |
| `prof_engine` | `dense` | AP engine: dense (exact, scales to whole screens) or copairs (same numbers) |
| `prof_embedding_methods` | `umap,tsne` | 2-D maps of the profiles, comma-separated from umap, tsne (blank = none) |
| `prof_seed` | `0` | Random seed (mAP null, Harmony, UMAP, t-SNE) |

## Qc

_21 parameter(s) in stage `qc`._

| Parameter | Default | Description |
|---|---|---|
| `qc_chain` | `_(empty)_` | Preprocessing chain of the features table read in every project, e.g. BROffsetCorrected_Crop (blank = each project's main table; projects on different chains are refused) |
| `qc_predictions_name` | `_(empty)_` | Classifier run whose predicted_class is read (blank = the newest) |
| `qc_batch_columns` | `auto` | Columns whose combined value is the batch, comma-separated, or auto (harvested instrument + acquisition date when they differ, else one batch per project, else per scene) |
| `qc_batch_map` | `_(empty)_` | CSV with columns project,batch grouping projects into batches (relative to the first project; needs qc_batch_columns=auto) |
| `qc_biology_columns` | `auto` | Biology a correction must keep (treatment, predicted_class), comma-separated; auto picks those with values in every batch; blank turns the confounding check off |
| `qc_control_column` | `_(empty)_` | Column marking negative-control rows (set with qc_control_label, or leave both blank) |
| `qc_control_label` | `_(empty)_` | Value of qc_control_column on negative-control rows |
| `qc_unit_column` | `scene_key` | Unit nested in batch for unit-level statistics (scene_key or a well column) |
| `qc_bridge_column` | `Metadata_Well` | Column whose values imaged in two or more batches are bridges (separates technical shifts from biology) |
| `qc_feature_families` | `all` | Feature columns to assess: gpu, cp, emb, emb:<model> (comma-separated) or all |
| `qc_max_cells_per_batch` | `3000` | Seeded cells sampled per batch for cell-level and multivariate metrics (at least 100) |
| `qc_eps2_thresholds` | `0.01,0.06,0.14` | Kruskal-Wallis epsilon-squared cut-offs for mild, moderate, severe |
| `qc_unit_omega2_thresholds` | `0.1,0.25,0.5` | Unit-level omega-squared cut-offs for mild, moderate, severe |
| `qc_classifier_skill_thresholds` | `0.1,0.3,0.6` | Chance-rescaled batch-classifier skill cut-offs for mild, moderate, severe |
| `qc_embedding_methods` | `pca` | Maps drawn in the report, comma-separated from pca, umap, pacmap, tsne (the report draws PCA; others are listed as skipped) |
| `qc_candidate_corrections` | `robust_z,ratio_median,quantile,combat` | Corrections tried on the QC sample and re-scored before one is recommended (blank = recommend without trying any) |
| `qc_run_classifier_gap` | `True` | Score classifier transfer between batches when annotations allow |
| `qc_hash_inputs` | `fast` | Fingerprint of each input table in the provenance: fast (size, mtime, first and last MiB), full or none |
| `qc_report_formats` | `html,json,csv` | Report files to write, comma-separated from html, json, csv, pdf |
| `qc_seed` | `0` | Seed of every sample and model in the report |
| `qc_title` | `_(empty)_` | Report title (blank = derived from the batches) |

## State

_1 parameter(s) in stage `state`._

| Parameter | Default | Description |
|---|---|---|
| `stages_completed` | `_(empty)_` | Comma-separated list of completed pipeline stages |

<!-- END GENERATED PARAMS -->
