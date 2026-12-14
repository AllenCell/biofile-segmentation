"""Static default parameter rows for the BFS2 processing_parameters CSV.

This module is a leaf — it imports nothing from bfs2 — so the data can be
referenced from both ``bfs2.config.params_io`` (the streamlit-free CSV
helpers) and ``bfs2.ui.streamlit_app.params`` (the Streamlit-aware
wrappers) without creating import cycles between ``bfs2.ui`` and
``bfs2.api`` / ``bfs2.cli``.
"""

from __future__ import annotations

PARAMS_COLUMNS = ["Parameter", "Value", "Stage", "Description"]

# Default parameters - aligned with processing_parameters.csv
# These are ONLY used when creating a new project without an existing CSV

DEFAULT_PARAMS = [
    # IO/General
    {"Parameter": "raw", "Value": "", "Stage": "io", "Description": "Path to raw image file or directory"},
    {
        "Parameter": "input_mode",
        "Value": "Single Path",
        "Stage": "io",
        "Description": "Input mode: Single Path or CSV File of Paths",
    },
    {"Parameter": "project_root", "Value": "", "Stage": "io", "Description": "Root folder for outputs"},
    {"Parameter": "scene", "Value": "", "Stage": "io", "Description": "Scene selection (name, index, range, or 'all')"},
    {"Parameter": "tp_range", "Value": "", "Stage": "io", "Description": "Timepoint range (e.g., '1-10' or '5')"},
    {
        "Parameter": "nuclei_channel_index",
        "Value": "",
        "Stage": "io",
        "Description": "Nuclei channel index (set in Load Data)",
    },
    {
        "Parameter": "nuclei_channel_index_secondary",
        "Value": "-1",
        "Stage": "io",
        "Description": "Second nuclei channel index for dual H2B experiments (-1 = disabled)",
    },
    {
        "Parameter": "nuclei_merge_enabled",
        "Value": "False",
        "Stage": "preprocessing",
        "Description": "Merge two nuclei channels into a synthetic channel after preprocessing",
    },
    {
        "Parameter": "nuclei_merge_method",
        "Value": "sum",
        "Stage": "preprocessing",
        "Description": "Method to merge nuclei channels: sum | max | mean",
    },
    {
        "Parameter": "merged_nuclei_channel_index",
        "Value": "",
        "Stage": "preprocessing",
        "Description": "Synthetic merged nuclei channel index written by preprocessing (dual nuclei mode)",
    },
    {
        "Parameter": "cyto_channel_index",
        "Value": "",
        "Stage": "io",
        "Description": "Cytoplasm channel index (set in Load Data)",
    },
    {
        "Parameter": "bf_channel_index",
        "Value": "",
        "Stage": "io",
        "Description": "Brightfield channel index for label-free prediction (set in Load Data)",
    },
    {"Parameter": "debug_mode", "Value": "False", "Stage": "general", "Description": "Enable verbose debug logging"},
    {
        "Parameter": "debug_auto_reload",
        "Value": "False",
        "Stage": "debug",
        "Description": "Auto-reload previous settings on startup",
    },
    {
        "Parameter": "debug_params_csv_path",
        "Value": "",
        "Stage": "debug",
        "Description": "Path to processing_parameters.csv to auto-load",
    },
    {
        "Parameter": "debug_filelist_csv_path",
        "Value": "",
        "Stage": "debug",
        "Description": "Path to filelist CSV to auto-load",
    },
    {"Parameter": "channel_count", "Value": "0", "Stage": "io", "Description": "Number of channels in raw data"},
    {"Parameter": "br_path", "Value": "", "Stage": "io", "Description": "Path to black reference file"},
    {
        "Parameter": "bead_path",
        "Value": "",
        "Stage": "io",
        "Description": "Path to bead calibration stack for the channel-alignment affine (blank = no alignment)",
    },
    {
        "Parameter": "channel_name_map",
        "Value": "",
        "Stage": "io",
        "Description": "JSON blob mapping channel index -> name (used for BR channel matching)",
    },
    {
        "Parameter": "file_list_csv",
        "Value": "",
        "Stage": "io",
        "Description": "Path to file list CSV for multi-file mode",
    },
    {
        "Parameter": "csv_filepath",
        "Value": "",
        "Stage": "io",
        "Description": "Path to the input CSV-of-paths selected on the Pipeline tab (mirrors file_list_csv)",
    },
    # Crop - Settings
    {
        "Parameter": "crop_enabled",
        "Value": "False",
        "Stage": "load_data",
        "Description": "Enable 3D bounding box cropping",
    },
    {
        "Parameter": "crop_use_label_free",
        "Value": "False",
        "Stage": "load_data",
        "Description": "Use label-free prediction for crop ROI detection",
    },
    {
        "Parameter": "crop_save_outputs",
        "Value": "False",
        "Stage": "load_data",
        "Description": "Save ROI visualization and histogram stats to LoadData folder",
    },
    {
        "Parameter": "crop_percentage",
        "Value": "115",
        "Stage": "load_data",
        "Description": "Crop percentage (5-200%, >100% pads ROI)",
    },
    {"Parameter": "crop_xy_only", "Value": "False", "Stage": "load_data", "Description": "Crop XY only"},
    {
        "Parameter": "crop_remove_zero_padding",
        "Value": "False",
        "Stage": "load_data",
        "Description": "Remove zero-padded borders",
    },
    {
        "Parameter": "crop_use_specific_timepoint",
        "Value": "False",
        "Stage": "load_data",
        "Description": "Use specific timepoint for crop",
    },
    {
        "Parameter": "crop_timepoint",
        "Value": "0",
        "Stage": "load_data",
        "Description": "Timepoint for crop calculation",
    },
    {"Parameter": "crop_roi_channel", "Value": "0", "Stage": "load_data", "Description": "Channel for ROI detection"},
    {
        "Parameter": "crop_min_roi_x",
        "Value": "256",
        "Stage": "load_data",
        "Description": "3D crop: minimum ROI width in X voxels",
    },
    {
        "Parameter": "crop_min_roi_y",
        "Value": "256",
        "Stage": "load_data",
        "Description": "3D crop: minimum ROI height in Y voxels",
    },
    {
        "Parameter": "crop_min_roi_z",
        "Value": "10",
        "Stage": "load_data",
        "Description": "3D crop: minimum ROI depth in Z voxels",
    },
    {
        "Parameter": "crop_z_detect_channels",
        "Value": "",
        "Stage": "load_data",
        "Description": "Comma-separated channel indices for Z-extent detection",
    },
    {
        "Parameter": "crop_z_obj_count",
        "Value": "True",
        "Stage": "load_data",
        "Description": "3D-bbox Z-extent from a per-slice OBJECT count instead of a pixel fraction: count compact bright connected components per slice and set the Z end at the last slice with any. Robust to autofluorescence / out-of-focus scatter, which stays above the noise floor well past the objects (fooling a pixel-fraction) but forms no compact objects. Computed on the original volumes before the BR rescale. GPU-accelerated (batched in-slice connected components).",
    },
    {
        "Parameter": "crop_z_obj_min_area",
        "Value": "30",
        "Stage": "load_data",
        "Description": "Only used when crop_z_obj_count=True: minimum connected-component area (px) to count as a nucleus/membrane object. Excludes single-pixel noise specks. Lower to keep dimmer/smaller boundary objects.",
    },
    {
        "Parameter": "crop_z_obj_max_area",
        "Value": "4000",
        "Stage": "load_data",
        "Description": "Only used when crop_z_obj_count=True: maximum connected-component area (px) to count as an object. Excludes very large diffuse blobs. Raise if objects are larger at your resolution.",
    },
    {
        "Parameter": "crop_z_obj_min_count",
        "Value": "1",
        "Stage": "load_data",
        "Description": "Only used when crop_z_obj_count=True: minimum number of compact objects a slice must have to be inside the Z-extent. 1 = most inclusive (stop at the last slice with any object).",
    },
    {
        "Parameter": "crop_z_obj_min_count_frac",
        "Value": "0.10",
        "Stage": "load_data",
        "Description": "Only used when crop_z_obj_count=True: a slice must also reach this fraction of the PEAK per-slice object count to be inside the Z-extent. Scales the floor to how dense the sample is, so a stack whose empty planes still yield a stray object or two does not extend the Z range to the full stack. 0 disables (crop_z_obj_min_count alone).",
    },
    {
        "Parameter": "crop_z_obj_pad",
        "Value": "4",
        "Stage": "load_data",
        "Description": "Only used when crop_z_obj_count=True: extend the object-count Z bounds by this many slices on each side (clamped to the stack). A small generous margin so dim boundary slices just past the last countable object are kept (bias toward more slices, never crop too early).",
    },
    {
        "Parameter": "crop_z_scatter_fallback",
        "Value": "True",
        "Stage": "load_data",
        "Description": "Only used when crop_z_obj_count=True: when the object-count Z-extent covers the WHOLE stack (no boundary found), trim the stack ends where the object count still sees objects but no nucleus-scale band-pass blob (DoG, thresholded per slice against its own noise) persists across 3 slices inside the XY box. Granular-scatter plates (e.g. 3500008806) make the far side's out-of-focus glow break into thousands of compact noise objects on every slice, which the object count cannot tell from nuclei. Only a run of >= crop_z_scatter_min_trim such end slices is trimmed; extents that already end inside the stack, and XY-only crops, are never changed.",
    },
    {
        "Parameter": "crop_z_scatter_min_trim",
        "Value": "10",
        "Stage": "load_data",
        "Description": "Only used by crop_z_scatter_fallback: the fewest contiguous end slices it may trim. A slice is trimmable only when the object count calls it occupied but it holds no band-pass blob persisting across 3 slices; a shorter run is left alone, so sparse real tissue at the stack ends is never shaved off.",
    },
    {
        "Parameter": "crop_xy_mip_stretch_pct",
        "Value": "98.5",
        "Stage": "load_data",
        "Description": "XY-crop detection: high percentile for contrast-stretching the ROI-channel Z-MIP before a low Otsu threshold finds the tissue edge. A LOW value (98-99) blows out the brightest few % of pixels so the DIM membrane edge survives — missing dim edge signal (cropping into tissue) is worse than saturating hot pixels. Robust to granular out-of-focus scatter that makes a raw percentile/robust threshold blow the XY box up to the full frame.",
    },
    {
        "Parameter": "crop_xy_mip_close_iter",
        "Value": "10",
        "Stage": "load_data",
        "Description": "XY-crop detection: binary_closing iterations to consolidate the fragmented membrane MIP mask into a solid tissue region before taking its largest-connected-component bbox. Larger = fills bigger gaps in the membrane network.",
    },
    {
        "Parameter": "crop_xy_mip_open_iter",
        "Value": "3",
        "Stage": "load_data",
        "Description": "XY-crop detection: binary_opening iterations to drop isolated scatter specks from the membrane MIP mask before the largest-connected-component bbox. Larger = removes bigger specks (raise if peripheral scatter still inflates the XY box).",
    },
    {"Parameter": "crop_use_gpu", "Value": "True", "Stage": "load_data", "Description": "Use GPU for crop calculation"},
    {
        "Parameter": "crop_apply_br",
        "Value": "True",
        "Stage": "load_data",
        "Description": "Apply BR subtraction before ROI detection",
    },
    {
        "Parameter": "crop_min_component_pct",
        "Value": "30.0",
        "Stage": "load_data",
        "Description": "Minimum component percentage for crop ROI",
    },
    {
        "Parameter": "crop_threshold_mode",
        "Value": "percentile",
        "Stage": "load_data",
        "Description": "Crop threshold mode: percentile, manual",
    },
    {
        "Parameter": "crop_threshold_percentile",
        "Value": "95.0",
        "Stage": "load_data",
        "Description": "Percentile threshold for crop ROI detection",
    },
    {
        "Parameter": "crop_threshold_manual",
        "Value": "100",
        "Stage": "load_data",
        "Description": "Manual threshold for crop ROI detection",
    },
    # Crop - Bounds (per-file, used when calculated)
    {"Parameter": "crop_z_min", "Value": "", "Stage": "load_data", "Description": "Crop Z minimum"},
    {"Parameter": "crop_z_max", "Value": "", "Stage": "load_data", "Description": "Crop Z maximum"},
    {"Parameter": "crop_y_min", "Value": "", "Stage": "load_data", "Description": "Crop Y minimum"},
    {"Parameter": "crop_y_max", "Value": "", "Stage": "load_data", "Description": "Crop Y maximum"},
    {"Parameter": "crop_x_min", "Value": "", "Stage": "load_data", "Description": "Crop X minimum"},
    {"Parameter": "crop_x_max", "Value": "", "Stage": "load_data", "Description": "Crop X maximum"},
    # Channel Names
    {"Parameter": "ch0_name", "Value": "", "Stage": "io", "Description": "Channel 0 name"},
    {"Parameter": "ch1_name", "Value": "", "Stage": "io", "Description": "Channel 1 name"},
    {"Parameter": "ch2_name", "Value": "", "Stage": "io", "Description": "Channel 2 name"},
    {"Parameter": "ch3_name", "Value": "", "Stage": "io", "Description": "Channel 3 name"},
    {
        "Parameter": "channels_to_process",
        "Value": "all",
        "Stage": "io",
        "Description": "Channels to process (comma-separated or 'all')",
    },
    {
        "Parameter": "debug_mode_preproc",
        "Value": "False",
        "Stage": "preprocessing",
        "Description": "Enable debug mode for preprocessing",
    },
    # Black Reference
    {
        "Parameter": "blackref_enabled",
        "Value": "False",
        "Stage": "preprocessing",
        "Description": "Enable black reference correction",
    },
    {"Parameter": "blackref_mode", "Value": "offset", "Stage": "preprocessing", "Description": "Mode: offset or image"},
    {
        "Parameter": "blackref_channels",
        "Value": "all",
        "Stage": "preprocessing",
        "Description": "Channels to correct (comma-separated or 'all')",
    },
    {
        "Parameter": "blackref_pixel_offset",
        "Value": "100",
        "Stage": "preprocessing",
        "Description": "Fixed pixel offset value",
    },
    {
        "Parameter": "blackref_nd2_pattern",
        "Value": "*_BR*",
        "Stage": "preprocessing",
        "Description": "BR file glob pattern",
    },
    {
        "Parameter": "blackref_qc_per_position",
        "Value": "False",
        "Stage": "preprocessing",
        "Description": "BR QC scope: False = one set per BR file (default), True = one set per position (shows each position's own crop / fixed-pattern noise). Only applies when blackref_save_projections is on.",
    },
    {
        "Parameter": "blackref_save_projections",
        "Value": "False",
        "Stage": "preprocessing",
        "Description": "Save BR QC outputs (median projection, column-profile TIFF/MP4, sensor metrics). Written once per BR file, not per image.",
    },
    {
        "Parameter": "blackref_skip_if_exists",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Skip if output exists",
    },
    {
        "Parameter": "blackref_glob",
        "Value": "*.tif*",
        "Stage": "preprocessing",
        "Description": "Black reference: filename glob for input frames",
    },
    {
        "Parameter": "blackref_compression",
        "Value": "zlib",
        "Stage": "preprocessing",
        "Description": "Black reference: TIFF compression codec",
    },
    {
        "Parameter": "blackref_compresslevel",
        "Value": "6",
        "Stage": "preprocessing",
        "Description": "Black reference: TIFF compression level",
    },
    # Z-Attenuation - Core Settings
    {
        "Parameter": "zatt_enabled",
        "Value": "False",
        "Stage": "preprocessing",
        "Description": "Enable z-attenuation correction",
    },
    {"Parameter": "zatt_use_gpu", "Value": "True", "Stage": "preprocessing", "Description": "Use GPU acceleration"},
    {"Parameter": "zatt_z_model", "Value": "exp", "Stage": "preprocessing", "Description": "Z model: exp, ma, none"},
    {
        "Parameter": "zatt_z_fit_auto",
        "Value": "max_hi",
        "Stage": "preprocessing",
        "Description": "Z fit detection: none, max_hi, max_stat",
    },
    {
        "Parameter": "zatt_time_model",
        "Value": "auto",
        "Stage": "preprocessing",
        "Description": "Time model: auto, exp, ma, none",
    },
    {"Parameter": "zatt_time_window", "Value": "7", "Stage": "preprocessing", "Description": "Moving average window"},
    {
        "Parameter": "zatt_max_gain",
        "Value": "10.0",
        "Stage": "preprocessing",
        "Description": "Maximum allowed gain factor",
    },
    {"Parameter": "zatt_save_plots", "Value": "True", "Stage": "preprocessing", "Description": "Save diagnostic plots"},
    {"Parameter": "zatt_save_fits", "Value": "True", "Stage": "preprocessing", "Description": "Save fit data"},
    {
        "Parameter": "zatt_skip_if_exists",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Skip if output exists",
    },
    {
        "Parameter": "zatt_regenerate_plots_only",
        "Value": "False",
        "Stage": "preprocessing",
        "Description": "Only regenerate diagnostic plots without reprocessing",
    },
    # Z-Attenuation - Advanced Settings
    {
        "Parameter": "zatt_channels",
        "Value": "all",
        "Stage": "preprocessing",
        "Description": "Channels to correct (comma-separated or 'all')",
    },
    {"Parameter": "zatt_apply_gain", "Value": "True", "Stage": "preprocessing", "Description": "Apply gain correction"},
    {
        "Parameter": "zatt_z_boost_min_auto",
        "Value": "fit_start",
        "Stage": "preprocessing",
        "Description": "Z boost min detection: none, max_hi, max_stat, fit_start",
    },
    {"Parameter": "zatt_time_edge_trim", "Value": "3", "Stage": "preprocessing", "Description": "Trim edge timepoints"},
    {
        "Parameter": "zatt_time_auto_exp_margin",
        "Value": "0.98",
        "Stage": "preprocessing",
        "Description": "Auto-exposure margin (0.98 = exp must be 2% better)",
    },
    {
        "Parameter": "zatt_boost_only_z",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Boost only Z (not time)",
    },
    {
        "Parameter": "zatt_boost_only_t",
        "Value": "auto",
        "Stage": "preprocessing",
        "Description": "Boost only along time: True | False | auto (auto -> True for falling stats, False for rising)",
    },
    {
        "Parameter": "zatt_target_percentile",
        "Value": "99.0",
        "Stage": "preprocessing",
        "Description": "Target percentile for normalization",
    },
    {
        "Parameter": "zatt_z_fit_end_auto",
        "Value": "occupancy",
        "Stage": "preprocessing",
        "Description": "How to find z_fit_end, the object z-extent above which the exp fit stops and the gain is pinned to 1 (so the out-of-focus slices above the objects are not boosted, which amplifies the noise floor). 'occupancy' (recommended) = deepest slice with enough above-noise pixels; 'snr' = SNR floor; 'frac' = fraction-of-peak signal; 'none' = disable.",
    },
    {
        "Parameter": "zatt_trust_crop_extent",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "When the input's Z was object-count 3D-bbox cropped (crop_enabled=True, not crop_xy_only, crop_z_obj_count=True), the cropped Z already IS the object extent (the crop trims to the last slice with a compact object + crop_z_obj_pad). Trust it: fit and boost the z-gain across the FULL cropped stack instead of re-detecting z_fit_end via occupancy, unless zatt_debris_clamp_fit_end (on by default) cuts that extent where the debris-masked signal falls below zatt_debris_clamp_frac of its peak, which on a strongly attenuated stack can also trim the dimmest deep nuclei; set zatt_debris_clamp_fit_end=False to keep the full trusted extent. The two detectors disagree — a few dim nuclei near the top cover <1% of the frame area, so occupancy (an areal fraction) truncates z_fit_end early even though the crop's compact-object count kept those slices — which left the dim top uncorrected and inflated the target over the truncated bright band (~1.5x over-boost of the lower band). Only affects object-count Z-cropped, non-LLS inputs without a manual z_fit_end/nuclei-range override; set False to always re-detect z_fit_end.",
    },
    {
        "Parameter": "zatt_occ_k",
        "Value": "4.0",
        "Stage": "preprocessing",
        "Description": "Occupancy object threshold = global_bg + zatt_occ_k * global_noise. Pixels above this count as object. Lower to include dimmer objects (deeper z_fit_end), raise to require brighter objects.",
    },
    {
        "Parameter": "zatt_occ_floor",
        "Value": "0.01",
        "Stage": "preprocessing",
        "Description": "Minimum above-noise pixel fraction (1% = fraction of a slice above the object-noise threshold) for a slice to still count as containing objects. z_fit_end is the deepest slice above this floor; higher cuts z_fit_end lower (at the object thin-out), lower runs z_fit_end to the top of the stack and boosts empty/dim top slices. Robust to a single small/dim nucleus (which barely moves a percentile), so full gain is kept through dim object slices and only the truly empty top is cut.",
    },
    {
        "Parameter": "zatt_gain_taper",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Positional boundary taper: ease the z-gain to 1 over the last zatt_gain_taper_width slices below z_fit_end so there is no hard seam. Unlike a signal-level taper it never reduces gain inside the object range — dim object slices keep full normalization.",
    },
    {
        "Parameter": "zatt_gain_taper_width",
        "Value": "4",
        "Stage": "preprocessing",
        "Description": "Number of z-slices below z_fit_end over which the gain is eased to 1 (0 = hard cut at the boundary). Keep small so full gain is preserved through the object range.",
    },
    {
        "Parameter": "zatt_debris_mask",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Mask compact bright apoptotic/mitotic objects from the per-slice signal used for the z-attenuation exp fit. Apoptotic bodies / mitotic figures are small, very-bright condensed blobs that inflate a slice's p99.5 signal where they sit, tilting the gain fit (deep slices, where interphase signal is dim, are hit hardest -> the fit tail flattens -> deep gain drops -> the top of the stack is under-boosted/too dim). They overlap bright interphase nuclei in intensity but are morphologically compact. When True, per slice: threshold bright pixels at bg + zatt_debris_bright_k*(p90-bg), label connected components, drop those with area <= zatt_debris_area_max (compact), and compute the signal on the rest. Nuclei-specific (membrane channels have no such outliers).",
    },
    {
        "Parameter": "zatt_debris_bright_k",
        "Value": "2.0",
        "Stage": "preprocessing",
        "Description": "Only used when zatt_debris_mask=True: bright-pixel threshold for apoptotic/mitotic detection = bg + zatt_debris_bright_k * (p90 - bg), where p90 is the interphase-robust bright-nucleus anchor (the sparse apoptotic fraction can't move it). Lower to catch dimmer outliers (risks interphase); raise to only catch the brightest.",
    },
    {
        "Parameter": "zatt_debris_area_max",
        "Value": "60",
        "Stage": "preprocessing",
        "Description": "Only used when zatt_debris_mask=True: maximum connected-component area (pixels, at processing resolution) for a bright object to be treated as apoptotic/mitotic and masked. Compact blobs (<= this) are apoptotic bodies / mitotic figures; larger bright components are interphase nuclei and are kept. Raise if apoptotic objects are larger at your resolution; lower to be more conservative.",
    },
    {
        "Parameter": "zatt_debris_area_max_um2",
        "Value": "20.0",
        "Stage": "preprocessing",
        "Description": "Debris-mask max object area in um^2 (magnification-adaptive; converted to pixels via voxel_xy_um). Bright compact objects at or below this area are treated as debris - apoptotic bodies, mitotic figures, calibration beads - and excluded from the per-slice signal the z-attenuation exp fit is built on; larger bright components are interphase nuclei and are kept. Matches the denoise self-calibration knob (selfcal_area_max_um2). Supersedes the pixel-valued zatt_debris_area_max, which is only used when voxel_xy_um is unknown: 60 px is 1.26 um^2 at 0.145 um voxels, far too small to catch beads.",
    },
    {
        "Parameter": "zatt_gpu_slots",
        "Value": "auto",
        "Stage": "preprocessing",
        "Description": "Concurrent volumes per GPU for the z-attenuation APPLY step. 'auto' sizes it from free VRAM, which is conservative and commonly lands on 1 slot/device (2 concurrent files on a 2-GPU box) regardless of cpu_workers - cpu_workers governs the CPU prepass, not this. Set an integer to force more concurrency when VRAM allows; too high will OOM the apply step.",
    },
    {
        "Parameter": "zatt_time_hi_pct",
        "Value": "75.0",
        "Stage": "preprocessing",
        "Description": "Signal percentile used for the TIME (photobleaching) curve only; the z-axis fit keeps zatt q_hi (99.5). A proliferating culture puts its cell-cycle variation at the TOP of the intensity distribution - H2B roughly doubles from G1 to G2 as DNA replicates, and condensed mitotic chromatin is 2-4x an interphase nucleus - so p99.5 tracks cycle phase as much as bleaching. A lower quantile follows the G1/interphase population and leaves a cleaner decay for the fit. Raise toward 99.5 to recover the old behaviour.",
    },
    {
        "Parameter": "zatt_lattice_sheet_angle_deg",
        "Value": "30.0",
        "Stage": "preprocessing",
        "Description": "Lattice light-sheet angle measured from the COVERSLIP PLANE, in degrees (typical LLS: 30-32.45). Only used when dataset_modality resolves to lattice_lightsheet. This is the optical geometry and it is what decides the oblique beam axis: dx/dz = 1/tan(angle), scaled by voxel_z/voxel_xy for index space, so 30 deg on isotropic voxels gives |m|=1.73 (60 deg from the z axis). The bright-voxel-centroid tilt estimator tracks the SPECIMEN rather than the beam, so it is used only to pick the direction and is rescaled to this magnitude - with a warning - when the two disagree by more than 15 deg.",
    },
    {
        "Parameter": "zatt_debris_clamp_fit_end",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Clamp z_fit_end to the deepest slice that still carries non-debris signal. A manual/LLS nuclei range and zatt_trust_crop_extent both bypass the object-extent detector; when the crop's own object counter counted debris (beads pass its area window), the trusted extent runs past the last nucleus and the exp fit extrapolates a large gain onto bead-and-noise planes. Applies only to those authoritative extents (nuclei range, manual or trusted-crop z_fit_end), never to the auto-detected one. It cuts only where the debris-masked signal falls below zatt_debris_clamp_frac of its peak, so on a >10x-attenuated stack it can also trim the dimmest deep nuclei; set False to keep the full trusted extent.",
    },
    {
        "Parameter": "zatt_debris_clamp_frac",
        "Value": "0.1",
        "Stage": "preprocessing",
        "Description": "Only used when zatt_debris_clamp_fit_end=True: the debris-masked signal must stay above this fraction of its peak for a slice to count as containing objects. Raise to cut the fit back further, lower to keep more dim slices.",
    },
    {
        "Parameter": "zatt_snr_end",
        "Value": "0.30",
        "Stage": "preprocessing",
        "Description": "Only used when zatt_z_fit_end_auto='snr': z_fit_end SNR floor. Fraction of per-volume peak SNR when zatt_snr_relative=True (default), else absolute.",
    },
    {
        "Parameter": "zatt_snr_relative",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Only used when zatt_z_fit_end_auto='snr': interpret zatt_snr_end as a fraction of per-volume peak SNR (real data never reaches SNR~0 at the out-of-focus top, so an absolute floor never fires). Set False for an absolute SNR.",
    },
    {
        "Parameter": "zatt_time_fit_auto",
        "Value": "max",
        "Stage": "preprocessing",
        "Description": "Time exp fit window: max -> fit on decay tail from smoothed peak; none -> full series",
    },
    {
        "Parameter": "zatt_nuclei_zrange_auto",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Lattice-lightsheet only: auto-detect bright-nuclei z range to restrict the z exp fit (keeps the dim background slabs outside the wedge from flattening the fit). Ignored for epifluorescence, which fits/applies the exp across the full stack so the gain stays a continuous monotonic inverse of the depth decay.",
    },
    {
        "Parameter": "zatt_nuclei_hi_frac",
        "Value": "0.5",
        "Stage": "preprocessing",
        "Description": "Threshold fraction of max per-z hi for auto nuclei range detection",
    },
    {
        "Parameter": "zatt_nuclei_z_lo",
        "Value": "",
        "Stage": "preprocessing",
        "Description": "Manual lower z bound for nuclei range (blank = auto)",
    },
    {
        "Parameter": "zatt_nuclei_z_hi",
        "Value": "",
        "Stage": "preprocessing",
        "Description": "Manual upper z bound for nuclei range (blank = auto)",
    },
    {
        "Parameter": "dataset_modality",
        "Value": "auto",
        "Stage": "preprocessing",
        "Description": "Dataset modality: auto | epifluorescence | lattice_lightsheet. 'auto' detects lattice lightsheet from voxel isotropy (a deskewed LLS volume is near-isotropic, voxel_z/voxel_xy <= 1.5; a confocal/epi stack is ~3x anisotropic). LLS enables the oblique beam-axis attenuation correction and its XZ/YZ MIP QC page. Auto-detection warns rather than falling back silently when the voxel sizes are unset.",
    },
    {
        "Parameter": "zatt_lattice_n_t_bins",
        "Value": "64",
        "Stage": "preprocessing",
        "Description": "Number of bins along the oblique beam axis for LLS attenuation profile",
    },
    {"Parameter": "zatt_z_chunk", "Value": "32", "Stage": "preprocessing", "Description": "Z chunking for processing"},
    {"Parameter": "zatt_prepass_fast", "Value": "True", "Stage": "preprocessing", "Description": "Fast prepass mode"},
    {"Parameter": "zatt_xy_stride", "Value": "16", "Stage": "preprocessing", "Description": "XY stride for sampling"},
    {
        "Parameter": "zatt_save_z_fits",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Save Z fit data separately",
    },
    {"Parameter": "zatt_stream_write", "Value": "True", "Stage": "preprocessing", "Description": "Stream write output"},
    {
        "Parameter": "zatt_input_source",
        "Value": "auto",
        "Stage": "preprocessing",
        "Description": "Z-attenuation input source override: auto, raw, blackref_corrected, denoised, custom",
    },
    # Label-Free Prediction
    {
        "Parameter": "label_free_enabled",
        "Value": "False",
        "Stage": "preprocessing",
        "Description": "Enable label-free prediction from brightfield",
    },
    {
        "Parameter": "label_free_backend",
        "Value": "tensorrt",
        "Stage": "preprocessing",
        "Description": (
            "Label-free inference backend (pytorch or tensorrt). tensorrt uses an engine only after it "
            "matches PyTorch in a post-build check, and runs on PyTorch when TensorRT, CUDA or a verified "
            "engine is unavailable"
        ),
    },
    {
        "Parameter": "label_free_model_dir",
        "Value": "models/labelfree",
        "Stage": "preprocessing",
        "Description": "Directory containing label-free model subdirectories",
    },
    {
        "Parameter": "lf_model_voxel_z_um",
        "Value": "",
        "Stage": "preprocessing",
        "Description": (
            "Z spacing (um) the label-free model was trained at (e.g. 0.5). When it differs from voxel_z_um, "
            "the brightfield stack is resampled along z (linear) to this spacing before prediction and the "
            "prediction is resampled back to the stack's planes. Empty = predict at the stack's own z spacing"
        ),
    },
    {
        "Parameter": "lf_temporal_context",
        "Value": "0",
        "Stage": "preprocessing",
        "Description": (
            "Brightfield frames the label-free model takes on each side of a timepoint (k): the model sees "
            "t-k..t+k of the same scene as input channels, the edge frame repeated at the first and last "
            "timepoint. Must equal the checkpoint's (bfs train_labelfree --temporal-context); a mismatch is "
            "refused. 0 = the frame alone"
        ),
    },
    {
        "Parameter": "lf_tta",
        "Value": "none",
        "Stage": "preprocessing",
        "Description": (
            "Label-free test-time augmentation: none, or d4_xy = predict under the 8 in-plane dihedral transforms "
            "(rot90 x flip in Y/X, no z flip), map each prediction back and average them (8x the prediction time; "
            "needs a patch that is square in Y and X). As with every label-free setting, a prediction that already "
            "exists is reused: remove it to predict again after changing the mode"
        ),
    },
    {
        "Parameter": "lf_roi_size",
        "Value": "",
        "Stage": "preprocessing",
        "Description": "Label-free inference patch size (e.g., 32,256,256). Empty = use model config default.",
    },
    {
        "Parameter": "lf_sw_batch_size",
        "Value": "4",
        "Stage": "preprocessing",
        "Description": "Sliding window batch size for label-free inference (higher = faster TRT, more VRAM)",
    },
    {
        "Parameter": "lf_overlap",
        "Value": "0.25",
        "Stage": "preprocessing",
        "Description": "Sliding window overlap ratio (0.0-0.5, higher = better stitching, slower)",
    },
    {
        "Parameter": "lf_model_variant",
        "Value": "",
        "Stage": "preprocessing",
        "Description": "Label-free model variant name (e.g., Nikon_40x_WI_case0)",
    },
    {
        "Parameter": "lf_model_variant_path",
        "Value": "",
        "Stage": "preprocessing",
        "Description": "Full resolved path to label-free model variant directory (for provenance)",
    },
    {
        "Parameter": "lf_nuclei_ckpt_path",
        "Value": "",
        "Stage": "preprocessing",
        "Description": "Full path to nuclei label-free model checkpoint (for provenance)",
    },
    {
        "Parameter": "lf_cell_ckpt_path",
        "Value": "",
        "Stage": "preprocessing",
        "Description": "Full path to cell label-free model checkpoint (for provenance)",
    },
    {
        "Parameter": "lf_nuclei_channel_index",
        "Value": "",
        "Stage": "preprocessing",
        "Description": "Virtual channel index for label-free nuclei (auto-set)",
    },
    {
        "Parameter": "lf_cell_channel_index",
        "Value": "",
        "Stage": "preprocessing",
        "Description": "Virtual channel index for label-free cell (auto-set)",
    },
    {
        "Parameter": "lf_models_to_run",
        "Value": "both",
        "Stage": "preprocessing",
        "Description": "Which label-free compartments to run: both, nuclei, or cell",
    },
    # Label-free rescaling
    {
        "Parameter": "lf_rescale_mode",
        "Value": "dynamic",
        "Stage": "preprocessing",
        "Description": "Label-free rescaling method: dynamic (percentile) or constant (user-set thresholds)",
    },
    {
        "Parameter": "lf_ch0_out_min",
        "Value": "0.0",
        "Stage": "preprocessing",
        "Description": "Label-free nuclei (ch0) output float min threshold",
    },
    {
        "Parameter": "lf_ch0_out_max",
        "Value": "1.0",
        "Stage": "preprocessing",
        "Description": "Label-free nuclei (ch0) output float max threshold",
    },
    {
        "Parameter": "lf_ch1_out_min",
        "Value": "0.0",
        "Stage": "preprocessing",
        "Description": "Label-free cell (ch1) output float min threshold",
    },
    {
        "Parameter": "lf_ch1_out_max",
        "Value": "1.0",
        "Stage": "preprocessing",
        "Description": "Label-free cell (ch1) output float max threshold",
    },
    # Denoise - Core Settings
    {"Parameter": "denoise_enabled", "Value": "False", "Stage": "denoise", "Description": "Run CP3 denoising"},
    {
        "Parameter": "denoise_model",
        "Value": "denoise_cyto3",
        "Stage": "denoise",
        "Description": (
            "Cellpose 3 restoration model: `denoise_`, `deblur_` or `oneclick_` (trained on every degradation: "
            "noise, blur and downsampling) followed by `cyto3`, `cyto2` or `nuclei`, and for cyto2/nuclei the "
            "`per_`/`seg_`/`rec_` loss variants (e.g. `deblur_nuclei`, `denoise_per_nuclei`); also "
            "`upsample_cyto3` and `upsample_nuclei`"
        ),
    },
    {
        "Parameter": "denoise_method",
        "Value": "selfcal",
        "Stage": "denoise",
        "Description": "Rescaling method: selfcal, dynamic, constant (selfcal: per-position recast computed in one pass and held across timepoints)",
    },
    {
        "Parameter": "denoise_eval_mode",
        "Value": "3d",
        "Stage": "denoise",
        "Description": "Evaluation mode: slice or 3d",
    },
    {
        "Parameter": "denoise_norm",
        "Value": "percentile",
        "Stage": "denoise",
        "Description": "Normalization: none, minmax, percentile",
    },
    {"Parameter": "denoise_p_low", "Value": "1.0", "Stage": "denoise", "Description": "Lower percentile"},
    {"Parameter": "denoise_p_high", "Value": "99.0", "Stage": "denoise", "Description": "Upper percentile"},
    {"Parameter": "denoise_channels", "Value": "0", "Stage": "denoise", "Description": "Channels to denoise"},
    {
        "Parameter": "denoise_skip_if_exists",
        "Value": "True",
        "Stage": "denoise",
        "Description": "Skip if output exists",
    },
    {"Parameter": "denoise_use_gpu", "Value": "True", "Stage": "denoise", "Description": "Use GPU for denoising"},
    # Bead Channel Alignment (post-denoise)
    {
        "Parameter": "align_enabled",
        "Value": "False",
        "Stage": "denoise",
        "Description": "Apply bead channel alignment (moving FL -> reference/brightfield) after denoise",
    },
    {
        "Parameter": "align_transform_path",
        "Value": "configs/channel_alignment.json",
        "Stage": "denoise",
        "Description": "Per-barcode channel-alignment transforms JSON (relative to project root)",
    },
    {
        "Parameter": "align_transform_kind",
        "Value": "affine",
        "Stage": "denoise",
        "Description": "Transform model fit from the bead stack: affine (default; full 3D, also corrects rotation/scale/shear) or translation (rigid only). Affine on per-scene cropped stacks is rebased by each scene's crop origin.",
    },
    {
        "Parameter": "align_ref_camera_channels",
        "Value": "",
        "Stage": "denoise",
        "Description": "Channel names (comma-separated, as they appear in the image metadata) sharing the reference camera. These are never warped — they are co-registered by construction. Blank = auto-derive from the channel-role table (brightfield + nuclei).",
    },
    {
        "Parameter": "align_ref_channel",
        "Value": "",
        "Stage": "denoise",
        "Description": "Which reference-camera channel is the fixed volume every moving channel is registered against. Must be a fluorescence channel (beads are bright point sources there; in brightfield they are rings the fit would chase). Blank = auto-derive (nuclei, else brightfield).",
    },
    {
        "Parameter": "align_interp_order",
        "Value": "1",
        "Stage": "denoise",
        "Description": "Interpolation order for the channel-alignment warp (1 = linear)",
    },
    {
        "Parameter": "align_edge_crop",
        "Value": "True",
        "Stage": "denoise",
        "Description": "Crop all channels to their common valid FOV after warping (no zero rim)",
    },
    {
        "Parameter": "align_crop_siblings",
        "Value": "True",
        "Stage": "denoise",
        "Description": "Propagate the bead-aligned edge-crop to the other preprocessing outputs (Raw, BROffsetCorrected, AttenuationCorrected, LabelFree, ... with whatever crop suffix is in use) so every preprocessing output shares the same Z/XY dims. Crop-only (intermediates are not re-warped).",
    },
    # Denoise - Advanced Settings
    {
        "Parameter": "denoise_input_source",
        "Value": "raw",
        "Stage": "denoise",
        "Description": "Input source: raw, blackref_corrected, zatt_corrected, custom",
    },
    {
        "Parameter": "denoise_input_path",
        "Value": "",
        "Stage": "denoise",
        "Description": "Custom input path (used when input_source=custom)",
    },
    {
        "Parameter": "denoise_compression",
        "Value": "zstd",
        "Stage": "denoise",
        "Description": "TIFF compression codec for denoised output: zstd, zlib, none",
    },
    {
        "Parameter": "denoise_save_queue_depth",
        "Value": "0",
        "Stage": "denoise",
        "Description": "Save queue depth (0 = auto: file_workers * 2)",
    },
    {
        "Parameter": "denoise_max_inflight",
        "Value": "0",
        "Stage": "denoise",
        "Description": "Max in-flight GPU tasks (0 = auto: gpu_slots + 2)",
    },
    {
        "Parameter": "denoise_force_device_sharding",
        "Value": "true",
        "Stage": "denoise",
        "Description": "Use single subprocess with fair slot queue across GPUs",
    },
    {
        "Parameter": "denoise_cudnn_benchmark",
        "Value": "true",
        "Stage": "denoise",
        "Description": "Enable cuDNN benchmark autotune (one-time cost, faster subsequent inference)",
    },
    {
        "Parameter": "denoise_use_bfloat16",
        "Value": "False",
        "Stage": "denoise",
        "Description": "Use bfloat16 precision for denoise inference",
    },
    {
        "Parameter": "denoise_compile_model",
        "Value": "False",
        "Stage": "denoise",
        "Description": "Use torch.compile for the denoise net",
    },
    {
        "Parameter": "denoise_use_tensorrt",
        "Value": "True",
        "Stage": "denoise",
        "Description": "Use ONNX->TensorRT engine for denoise net (cached .plan)",
    },
    {
        "Parameter": "denoise_gpu_tiler",
        "Value": "False",
        "Stage": "denoise",
        "Description": "Run Cellpose tiling/averaging on the GPU instead of per-plane in NumPy (same output; lifts the GIL ceiling on gpu_slots scaling)",
    },
    {
        "Parameter": "denoise_trt_batch_size",
        "Value": "36",
        "Stage": "denoise",
        "Description": "Tiles per forward pass for the GPU tiler; also the TensorRT engine's max batch",
    },
    {
        "Parameter": "denoise_trt_cache_dir",
        "Value": "",
        "Stage": "denoise",
        "Description": "Override TensorRT .plan cache location (default: $BFS2_TRT_CACHE_DIR/denoise when set, as in the Docker image, else the Cellpose model dir, <cellpose_models>/<model>_trt; honors CELLPOSE_LOCAL_MODELS_PATH)",
    },
    {
        "Parameter": "denoise_max_runtime_s",
        "Value": "0",
        "Stage": "denoise",
        "Description": "Denoise watchdog: kill a shard after this many seconds (0 = no limit)",
    },
    {
        "Parameter": "denoise_stall_timeout_s",
        "Value": "1800",
        "Stage": "denoise",
        "Description": "Denoise watchdog: kill a shard after this many seconds without output",
    },
    {
        "Parameter": "denoise_vram_per_slot_gb",
        "Value": "8.0",
        "Stage": "denoise",
        "Description": "Denoise sharding: VRAM budget per GPU slot in GB",
    },
    {
        "Parameter": "denoise_cuda_visible_devices",
        "Value": "",
        "Stage": "denoise",
        "Description": "Denoise subprocess CUDA_VISIBLE_DEVICES override (empty = derive from gpu_device)",
    },
    # Self-calibrated recast (denoise_method=selfcal). Read by bfs2.preprocessing.denoise_parallel; the
    # defaults match its fallbacks there.
    {
        "Parameter": "selfcal_black_k",
        "Value": "3.0",
        "Stage": "denoise",
        "Description": "Self-calibrated black point: out_min = modal background + k x background-noise sigma (higher clips more dim background)",
    },
    {
        "Parameter": "selfcal_headroom",
        "Value": "0.2",
        "Stage": "denoise",
        "Description": "Self-calibrated out_max headroom: out_max = masked P99.99 x (1 + headroom) (higher keeps bright mitotic nuclei below saturation)",
    },
    {
        "Parameter": "selfcal_bright_k",
        "Value": "3.0",
        "Stage": "denoise",
        "Description": "Self-calibrated debris mask brightness: mask = mode + k x (p90 - mode); masked objects do not set out_max",
    },
    {
        "Parameter": "selfcal_area_max_um2",
        "Value": "20.0",
        "Stage": "denoise",
        "Description": "Self-calibrated debris mask: largest compact bright object (um^2) excluded from out_max",
    },
    {
        "Parameter": "selfcal_black_point_frac",
        "Value": "0.1",
        "Stage": "denoise",
        "Description": "Self-calibrated black point cap as a fraction of out_max",
    },
    {
        "Parameter": "selfcal_black_k_sweep",
        "Value": "",
        "Stage": "denoise",
        "Description": "Comma-separated black point k values: writes one extra uint16 stack per k for inspection",
    },
    {
        "Parameter": "selfcal_reference_tp",
        "Value": "",
        "Stage": "denoise",
        "Description": "Self-calibrated recast reference timepoint (the T number in the file names): each position's recast is measured on it and held for every other timepoint. Blank = each position's first timepoint in the run. A run that leaves this timepoint out needs the recast recorded in selfcal_recast.json, or it fails",
    },
    # Cross-project denoise normalisation (bfs2.preprocessing.denoise_profile) and dynamic baseline.
    {
        "Parameter": "denoise_profile_scope",
        "Value": "filelist",
        "Stage": "denoise",
        "Description": "Cross-project denoise profile scope: filelist (every scene row of this project), scenes (denoise_profile_scenes of this project) or projects (every project in denoise_profile_project_roots)",
    },
    {
        "Parameter": "denoise_profile_scenes",
        "Value": "",
        "Stage": "denoise",
        "Description": "Cross-project denoise profile: scene indices for scope=scenes, e.g. 0-11 or 0,3,5",
    },
    {
        "Parameter": "denoise_profile_project_roots",
        "Value": "",
        "Stage": "denoise",
        "Description": "Cross-project denoise profile: project roots for scope=projects, separated by ';' (plates from different scopes or days that feed one classifier)",
    },
    {
        "Parameter": "denoise_profile_reference",
        "Value": "",
        "Stage": "denoise",
        "Description": "Cross-project denoise profile reference: a project root (designated reference plate), 'median' (median of plates), or empty for this project",
    },
    {
        "Parameter": "denoise_profile_anchor",
        "Value": "percentile",
        "Stage": "denoise",
        "Description": "Cross-project denoise profile signal anchor: percentile (high percentile of foreground) or control (the same percentile over denoise_profile_control_scenes only)",
    },
    {
        "Parameter": "denoise_profile_anchor_pct",
        "Value": "99.0",
        "Stage": "denoise",
        "Description": "Cross-project denoise profile: percentile of the debris-masked foreground used as the signal anchor",
    },
    {
        "Parameter": "denoise_profile_control_scenes",
        "Value": "",
        "Stage": "denoise",
        "Description": "Cross-project denoise profile: this project's control scene indices (control wells) for anchor=control",
    },
    {
        "Parameter": "denoise_profile_timepoints",
        "Value": "first",
        "Stage": "denoise",
        "Description": "Cross-project denoise profile sample: first (first timepoint of each scene) or N (N timepoints spread across each time-lapse)",
    },
    {
        "Parameter": "denoise_profile_json",
        "Value": "",
        "Stage": "denoise",
        "Description": "Cross-project denoise profile: the shared JSON the last profile wrote (every plate's statistics, the reference, sampled scenes/timepoints, code version)",
    },
    {
        "Parameter": "denoise_dynamic_baseline",
        "Value": "none",
        "Stage": "denoise",
        "Description": "Dynamic denoise recast baseline: none (per-stack dynamic recast), selfcal (scene selfcal recast) or constant (the const_ch recast, e.g. from the cross-project profile); drift from the scene's first timepoint is bounded and smoothed",
    },
    {
        "Parameter": "denoise_dynamic_max_adjust",
        "Value": "0.1",
        "Stage": "denoise",
        "Description": "Dynamic baseline: largest per-timepoint drift correction, as a fraction of the baseline recast (scale and black point)",
    },
    {
        "Parameter": "denoise_dynamic_smoothing",
        "Value": "0.3",
        "Stage": "denoise",
        "Description": "Dynamic baseline: EMA weight of each new timepoint's drift (1 = no smoothing)",
    },
    {
        "Parameter": "denoise_recast_use_tile_levels",
        "Value": "False",
        "Stage": "denoise",
        "Description": "Optimize-contrast recast from sidecar tile-norm levels (floor/ceiling) instead of mode/P99.99",
    },
    {
        "Parameter": "cp3_python",
        "Value": "",
        "Stage": "denoise",
        "Description": "Cellpose 3 Python executable path (takes priority)",
    },
    {"Parameter": "cp3_env_name", "Value": "bfs2-cp3", "Stage": "denoise", "Description": "Environment name for CP3"},
    {
        "Parameter": "cp3_env_type",
        "Value": "venv",
        "Stage": "denoise",
        "Description": "Environment type: conda, uv, or venv",
    },
    {
        "Parameter": "cp3_env_path",
        "Value": "",
        "Stage": "denoise",
        "Description": "Path to venv/uv environment (if not using conda)",
    },
    # Denoise - Per-Channel Constant Rescaling Parameters
    # out_min/out_max are FLOAT thresholds applied to denoised output before uint16 conversion
    # Channel 0
    {
        "Parameter": "const_ch0_raw_max",
        "Value": "2000",
        "Stage": "denoise",
        "Description": "Ch0 input raw max for [0,1] scaling",
    },
    {
        "Parameter": "const_ch0_out_min",
        "Value": "0.0",
        "Stage": "denoise",
        "Description": "Ch0 float threshold: values below become 0",
    },
    {
        "Parameter": "const_ch0_out_max",
        "Value": "1.0",
        "Stage": "denoise",
        "Description": "Ch0 float threshold: maps to 65535",
    },
    # Channel 1
    {
        "Parameter": "const_ch1_raw_max",
        "Value": "2000",
        "Stage": "denoise",
        "Description": "Ch1 input raw max for [0,1] scaling",
    },
    {
        "Parameter": "const_ch1_out_min",
        "Value": "0.0",
        "Stage": "denoise",
        "Description": "Ch1 float threshold: values below become 0",
    },
    {
        "Parameter": "const_ch1_out_max",
        "Value": "1.0",
        "Stage": "denoise",
        "Description": "Ch1 float threshold: maps to 65535",
    },
    # Channel 2
    {
        "Parameter": "const_ch2_raw_max",
        "Value": "2000",
        "Stage": "denoise",
        "Description": "Ch2 input raw max for [0,1] scaling",
    },
    {
        "Parameter": "const_ch2_out_min",
        "Value": "0.0",
        "Stage": "denoise",
        "Description": "Ch2 float threshold: values below become 0",
    },
    {
        "Parameter": "const_ch2_out_max",
        "Value": "1.0",
        "Stage": "denoise",
        "Description": "Ch2 float threshold: maps to 65535",
    },
    # Channel 3
    {
        "Parameter": "const_ch3_raw_max",
        "Value": "2000",
        "Stage": "denoise",
        "Description": "Ch3 input raw max for [0,1] scaling",
    },
    {
        "Parameter": "const_ch3_out_min",
        "Value": "0.0",
        "Stage": "denoise",
        "Description": "Ch3 float threshold: values below become 0",
    },
    {
        "Parameter": "const_ch3_out_max",
        "Value": "1.0",
        "Stage": "denoise",
        "Description": "Ch3 float threshold: maps to 65535",
    },
    # Raw extraction
    {"Parameter": "save_raw", "Value": "False", "Stage": "preprocessing", "Description": "Save raw TIFFs"},
    {
        "Parameter": "raw_skip_if_exists",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Skip raw extraction if exists",
    },
    # Thread Pool Settings (unified controls)
    {
        "Parameter": "io_workers",
        "Value": "4",
        "Stage": "preprocessing",
        "Description": "I/O workers for downloads/file operations (optimal: 4 for ND2)",
    },
    {
        "Parameter": "cpu_workers",
        "Value": "8",
        "Stage": "preprocessing",
        "Description": "CPU workers for black ref/z-attenuation",
    },
    {"Parameter": "gpu_workers", "Value": "2", "Stage": "preprocessing", "Description": "GPU workers for denoising"},
    {
        "Parameter": "gpu_device",
        "Value": "0",
        "Stage": "preprocessing",
        "Description": "Primary GPU device ID",
    },
    {
        "Parameter": "gpu_devices",
        "Value": "auto",
        "Stage": "preprocessing",
        "Description": "GPU device IDs (comma-separated, or 'auto' for all)",
    },
    {
        "Parameter": "gpu_slots_per_device",
        "Value": "1",
        "Stage": "preprocessing",
        "Description": "Max concurrent GPU tasks per device",
    },
    {
        "Parameter": "gpu_auto_tune",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Auto-tune GPU slots per device",
    },
    {
        "Parameter": "parallel_scenes",
        "Value": "4",
        "Stage": "preprocessing",
        "Description": "Scenes to process in parallel per stage (higher = more memory)",
    },
    # Intensity Analysis
    {
        "Parameter": "intensity_sample_count",
        "Value": "5",
        "Stage": "preprocessing",
        "Description": "Timepoints to sample for intensity analysis",
    },
    # Pixel sizes
    {"Parameter": "voxel_xy_um", "Value": "", "Stage": "metadata", "Description": "XY pixel size in micrometers"},
    {
        "Parameter": "frame_interval_min",
        "Value": "",
        "Stage": "metadata",
        "Description": "Minutes per frame (time axis for exports/metrics; blank = label frames by index)",
    },
    {"Parameter": "voxel_z_um", "Value": "", "Stage": "metadata", "Description": "Z step size in micrometers"},
    # TIFF-folder input parsing (see bfs2/io/tiff_folder.py)
    {
        "Parameter": "tiff_scene_layout",
        "Value": "auto",
        "Stage": "io",
        "Description": "TIFF-folder scene layout: auto, single_scene, flat_multi_scene, subdir_per_scene",
    },
    {
        "Parameter": "tiff_filename_regex",
        "Value": "",
        "Stage": "io",
        "Description": "Custom regex for TIFF filename parsing (empty = use named_groups_STC preset)",
    },
    {
        "Parameter": "pixel_size_xy",
        "Value": "",
        "Stage": "metadata",
        "Description": "XY pixel size in micrometers (alias for voxel_xy_um)",
    },
    {"Parameter": "anisotropy_ratio", "Value": "", "Stage": "metadata", "Description": "Z/XY anisotropy ratio"},
    {
        "Parameter": "voxel_xy_um_from_file",
        "Value": "",
        "Stage": "metadata",
        "Description": "XY pixel size last copied from image metadata ('unknown' = the data reported none). Bookkeeping: voxel_xy_um differing from it is a user override that file metadata never replaces. Blank = not yet recorded.",
    },
    {
        "Parameter": "voxel_z_um_from_file",
        "Value": "",
        "Stage": "metadata",
        "Description": "Z step last copied from image metadata ('unknown' = the data reported none). Bookkeeping: voxel_z_um differing from it is a user override that file metadata never replaces. Blank = not yet recorded.",
    },
    # Segmentation - General
    {
        "Parameter": "seg_nuclei_input_source",
        "Value": "auto",
        "Stage": "segment",
        "Description": (
            "Input source for nuclei segmentation. auto: the folder the enabled preprocessing writes "
            "(black reference, attenuation correction, denoising), so 'Raw (no preprocessing)' when none "
            "is enabled. Or name one, e.g. 'Raw Denoised'"
        ),
    },
    {
        "Parameter": "seg_cell_input_source",
        "Value": "auto",
        "Stage": "segment",
        "Description": (
            "Input source for cell segmentation. auto: the folder the enabled preprocessing writes, "
            "without denoising (brightfield is segmented un-denoised). Or name one, e.g. "
            "'Fixed Offset Corrected'"
        ),
    },
    {
        "Parameter": "seg_structure_enable",
        "Value": "False",
        "Stage": "segment",
        "Description": "Enable structure segmentation (Nellie)",
    },
    {
        "Parameter": "seg_structure_input_source",
        "Value": "Raw (no preprocessing)",
        "Stage": "segment",
        "Description": "Input source for structure segmentation",
    },
    {
        "Parameter": "seg_structure_channel_index",
        "Value": "0",
        "Stage": "segment",
        "Description": "Channel index for structure segmentation input (legacy single-channel)",
    },
    {
        "Parameter": "seg_structure_channels",
        "Value": "",
        "Stage": "segment",
        "Description": "Selected FL channels for structure segmentation (comma list, one mask per channel)",
    },
    {
        "Parameter": "seg_structure_debris_filter",
        "Value": "cell",
        "Stage": "segment",
        "Description": "Drop structure objects (MegaSeg and Nellie) that touch no object of this compartment's "
        "Cellpose masks before the masks are saved: none, nuclei (for nuclei-only datasets) or cell. Objects "
        "partly inside are kept. Needs exactly one segmentation folder holding that compartment's masks for the "
        "scene, and is skipped with a warning otherwise. On Tom20, cell drops ~8% of Nellie organelles, 3.5% of "
        "the volume.",
    },
    {
        "Parameter": "feat_struct_volume",
        "Value": "True",
        "Stage": "features",
        "Description": "Measure structure volume (voxels, um3, fraction) per compartment from *_megaseg/nellie_masks",
    },
    {
        "Parameter": "feat_struct_intensity",
        "Value": "True",
        "Stage": "features",
        "Description": "Measure structure-channel intensity stats within structure-compartment overlap",
    },
    {
        "Parameter": "feat_struct_instances",
        "Value": "True",
        "Stage": "features",
        "Description": "Per-structure-object tables (<features>_structure_<engine>_C<ch>.csv: shape, intensity, parent nucleus/cell ids) + per-compartment counts and aggregates",
    },
    {
        "Parameter": "seg_structure_model",
        "Value": "nellie",
        "Stage": "segment",
        "Description": "Structure segmentation engine: nellie (Frangi organelles/branches), megaseg (CytoDL "
        "semantic mask) or subcellseg (SubCellSeg semantic mask, one model for 13 tagged structures)",
    },
    {
        "Parameter": "megaseg_model_path",
        "Value": "models/megaseg",
        "Stage": "segment",
        "Description": "Path to MegaSeg CytoDL checkpoint dir (or .ckpt file)",
    },
    {
        "Parameter": "megaseg_threshold",
        "Value": "0.5",
        "Stage": "segment",
        "Description": "MegaSeg sigmoid probability threshold for the binary structure mask",
    },
    {
        "Parameter": "megaseg_min_volume_um3",
        "Value": "0.1",
        "Stage": "segment",
        "Description": "Drop MegaSeg objects (3-D connected components) smaller than this volume in um3 before the "
        "mask is saved; 0 keeps every speck. Needs voxel_xy_um / voxel_z_um. On Tom20, 0.1 removes 23-54% of objects "
        "and <0.25% of the volume (docs/nellie_structure_tuning.md).",
    },
    {
        "Parameter": "megaseg_overlap",
        "Value": "0.25",
        "Stage": "segment",
        "Description": "MegaSeg sliding-window overlap ratio (0.0-0.5)",
    },
    {
        "Parameter": "megaseg_sw_batch_size",
        "Value": "1",
        "Stage": "segment",
        "Description": "MegaSeg sliding-window batch size (tiles per forward pass)",
    },
    {
        "Parameter": "megaseg_roi_size",
        "Value": "",
        "Stage": "segment",
        "Description": "Optional MegaSeg patch size override 'Z,Y,X' (blank uses checkpoint value)",
    },
    {
        "Parameter": "subcellseg_model_path",
        "Value": "models/subcellseg",
        "Stage": "segment",
        "Description": "SubCellSeg weights file (.pt, or a subcellseg finetune .ckpt) or a folder holding one: "
        "subcellseg_v1.pt, then best.ckpt/last.ckpt (also under checkpoints/), then a single weights file under "
        "any name. A folder with several other weights files is an error; one without weights receives the "
        "released subcellseg_v1.pt (~65 MB, SHA-256 checked) on first use.",
    },
    {
        "Parameter": "subcellseg_threshold",
        "Value": "0.5",
        "Stage": "segment",
        "Description": "SubCellSeg probability at or above which a voxel is structure (0.5 = the paper's masks)",
    },
    {
        "Parameter": "subcellseg_min_volume_um3",
        "Value": "0",
        "Stage": "segment",
        "Description": "Drop SubCellSeg objects (3-D connected components) smaller than this volume in um3 before "
        "the mask is saved; 0 keeps everything, as subcellseg predict does. Needs voxel_xy_um / voxel_z_um.",
    },
    {
        "Parameter": "subcellseg_overlap",
        "Value": "0.3",
        "Stage": "segment",
        "Description": "SubCellSeg sliding-window overlap ratio (0.3 = the paper's setting; patches are 32x128x128 "
        "with uniform blending)",
    },
    {
        "Parameter": "subcellseg_sw_batch_size",
        "Value": "4",
        "Stage": "segment",
        "Description": "SubCellSeg sliding-window batch size (patches per forward pass; lower it if the GPU runs "
        "out of memory)",
    },
    {
        "Parameter": "seg_nellie_track",
        "Value": "False",
        "Stage": "segment",
        "Description": "Track Nellie organelles and branches over time (BFS2 overlap tracker on the per-timepoint "
        "masks; writes `tracked/<masks>_tracked/<scene>_C<ch>/` like nuclei tracking: `*_tracked.tif`, "
        "`object_id_to_track_id.csv`, `track_events.csv` with motility in um/min)",
    },
    {
        "Parameter": "seg_nellie_track_min_volume_um3",
        "Value": "0.1",
        "Stage": "segment",
        "Description": "Nellie tracking: objects smaller than this (um3) are not tracked (per-frame segmentation "
        "flickers at that size, and each speck would start a track)",
    },
    {
        "Parameter": "seg_nellie_track_max_speed_um_min",
        "Value": "15.0",
        "Stage": "segment",
        "Description": "Nellie tracking: max speed (um/min) for linking an object that overlaps nothing; "
        "times frame_interval_min gives the allowed distance per frame (x frames skipped for a gap)",
    },
    {
        "Parameter": "seg_nellie_track_max_gap",
        "Value": "1",
        "Stage": "segment",
        "Description": "Nellie tracking: frames an object may vanish for and still keep its track (0 = no gap closing)",
    },
    {
        "Parameter": "seg_nellie_track_min_overlap_frac",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Nellie tracking: an overlap links two objects only if it covers at least this fraction "
        "of the smaller one (0-1; 0 = any contact)",
    },
    {
        "Parameter": "seg_nellie_features",
        "Value": "False",
        "Stage": "segment",
        "Description": "Export Nellie's own organelle/branch/image features per timepoint (~9 s per timepoint); "
        "collected into features_nellie_<level>.csv",
    },
    {
        "Parameter": "seg_nellie_device",
        "Value": "auto",
        "Stage": "segment",
        "Description": "Nellie execution backend: auto, cpu, gpu",
    },
    {
        "Parameter": "seg_nellie_workers",
        "Value": "1",
        "Stage": "segment",
        "Description": "Timepoints Nellie segments at once, each in its own process: a number, or auto (by CPU cores "
        "and ~8 GB of RAM per worker). 1 by default: on a GPU the remaining Nellie steps queue on the device, and 8 "
        "workers ran no faster than 1 on Tom20. Worth raising for seg_nellie_device=cpu.",
    },
    {
        "Parameter": "seg_nellie_low_memory",
        "Value": "False",
        "Stage": "segment",
        "Description": "Use Nellie low-memory execution paths",
    },
    {
        "Parameter": "seg_nellie_max_chunk_voxels",
        "Value": "1000000",
        "Stage": "segment",
        "Description": "Maximum voxels per Nellie low-memory chunk",
    },
    {
        "Parameter": "seg_nellie_filter_remove_edges",
        "Value": "False",
        "Stage": "segment",
        "Description": "Aggressively zero edge responses in Nellie filter",
    },
    {
        "Parameter": "seg_nellie_filter_min_radius_um",
        "Value": "0.25",
        "Stage": "segment",
        "Description": "Minimum Frangi structure radius in micrometers",
    },
    {
        "Parameter": "seg_nellie_filter_max_radius_um",
        "Value": "1.75",
        "Stage": "segment",
        "Description": "Maximum Frangi structure radius in micrometers (1.75 tuned on Tom20 mitochondria; the Nellie "
        "plugin default 1.0 splits dim mitochondria, see docs/nellie_structure_tuning.md)",
    },
    {
        "Parameter": "seg_nellie_filter_alpha_sq",
        "Value": "0.5",
        "Stage": "segment",
        "Description": "Nellie Frangi alpha_sq parameter",
    },
    {
        "Parameter": "seg_nellie_filter_beta_sq",
        "Value": "0.5",
        "Stage": "segment",
        "Description": "Nellie Frangi beta_sq parameter",
    },
    {
        "Parameter": "seg_nellie_filter_frob_thresh",
        "Value": "",
        "Stage": "segment",
        "Description": "Optional fixed Nellie Frangi Frobenius threshold",
    },
    {
        "Parameter": "seg_nellie_filter_frob_thresh_division",
        "Value": "4.0",
        "Stage": "segment",
        "Description": "Division factor for Nellie's auto Frobenius threshold: higher keeps dimmer structure, 0 turns "
        "the threshold off (4 tuned on Tom20; the Nellie plugin default is 2)",
    },
    {
        "Parameter": "seg_nellie_filter_max_threshold_samples",
        "Value": "1000000",
        "Stage": "segment",
        "Description": "Maximum samples for Nellie filter threshold estimation",
    },
    {
        "Parameter": "seg_nellie_label_threshold",
        "Value": "",
        "Stage": "segment",
        "Description": "Optional fixed threshold for Nellie labelling",
    },
    {
        "Parameter": "seg_nellie_label_otsu_thresh_intensity",
        "Value": "False",
        "Stage": "segment",
        "Description": "Use Otsu intensity thresholding in Nellie labelling",
    },
    {
        "Parameter": "seg_nellie_label_chunk_z",
        "Value": "",
        "Stage": "segment",
        "Description": "Optional Z chunk size for Nellie labelling",
    },
    {
        "Parameter": "seg_nellie_label_flush_interval",
        "Value": "1",
        "Stage": "segment",
        "Description": "How often Nellie flushes label memmaps to disk",
    },
    {
        "Parameter": "seg_nellie_min_volume_um3",
        "Value": "0.1",
        "Stage": "segment",
        "Description": "Drop Nellie organelle and branch objects smaller than this volume in um3 before the masks are "
        "saved (3-D images only; a 2-D image has no volume to filter); 0 keeps every speck. seg_nellie_label_min_radius_um does not do this: it runs before Nellie's final "
        "smoothing, which shrinks objects. On Tom20, 0.1 removes 10-13% of organelles and ~0.1% of the volume. "
        "Nellie's own feature tables (seg_nellie_features) drop the same objects.",
    },
    {
        "Parameter": "seg_nellie_label_min_radius_um",
        "Value": "0.25",
        "Stage": "segment",
        "Description": "Minimum object radius kept after Nellie labelling",
    },
    {
        "Parameter": "seg_nellie_label_threshold_sampling_pixels",
        "Value": "1000000",
        "Stage": "segment",
        "Description": "Maximum sampled pixels for Nellie label threshold estimation",
    },
    {
        "Parameter": "seg_nellie_label_histogram_nbins",
        "Value": "256",
        "Stage": "segment",
        "Description": "Histogram bins for Nellie label threshold estimation",
    },
    {
        "Parameter": "seg_nellie_network_min_radius_um",
        "Value": "0.20",
        "Stage": "segment",
        "Description": "Minimum radius for Nellie network analysis",
    },
    {
        "Parameter": "seg_nellie_network_max_radius_um",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Maximum radius for Nellie network analysis",
    },
    {"Parameter": "seg_run_nuclei", "Value": "True", "Stage": "segment", "Description": "Run nuclei segmentation"},
    {"Parameter": "seg_run_cyto", "Value": "False", "Stage": "segment", "Description": "Run cell segmentation"},
    {"Parameter": "seg_downsample", "Value": "2", "Stage": "segment", "Description": "Downsample factor"},
    {
        "Parameter": "seg_batch_size",
        "Value": "32",
        "Stage": "segment",
        "Description": "Cellpose network batch (tiles per forward), the segmentation GPU memory dial. A GPU "
        "that cannot hold it runs the largest power of two that fits instead, with a warning; the batch "
        "changes the network's rounding slightly, so set one that fits every machine for identical masks",
    },
    {
        "Parameter": "seg_batch_workers",
        "Value": "1",
        "Stage": "segment",
        "Description": "Parallel workers for batch processing",
    },
    {"Parameter": "seg_roi_enable", "Value": "True", "Stage": "segment", "Description": "Enable ROI detection"},
    {
        "Parameter": "seg_use_gpu",
        "Value": "True",
        "Stage": "segment",
        "Description": "Use GPU for Cellpose segmentation",
    },
    {"Parameter": "seg_gpu_device", "Value": "auto", "Stage": "segment", "Description": "Primary GPU device ID"},
    {
        "Parameter": "seg_gpu_devices",
        "Value": "auto",
        "Stage": "segment",
        "Description": "GPU device IDs (comma-separated, or 'auto' for all)",
    },
    {
        "Parameter": "seg_gpu_slots_per_device",
        "Value": "1",
        "Stage": "segment",
        "Description": "Max concurrent segmentation tasks per GPU",
    },
    {
        "Parameter": "seg_gpu_auto_tune",
        "Value": "True",
        "Stage": "segment",
        "Description": "Auto-tune segmentation GPU slots",
    },
    {
        "Parameter": "seg_use_tensorrt",
        "Value": "True",
        "Stage": "segment",
        "Description": "Use TensorRT optimization for faster Cellpose inference",
    },
    {
        "Parameter": "seg_tensorrt_exact",
        "Value": "False",
        "Stage": "segment",
        "Description": (
            "TensorRT exact mode for the dino models: build an fp32 engine with fp16 attention whose object "
            "counts match PyTorch fp32 on dim raw stacks (about +69% segmentation time for cpdino, +23% for "
            "cpdino-vitb). Off: the fast fp16 engine, which can shift 1-2 borderline nuclei per raw stack; "
            "denoised stacks match either way"
        ),
    },
    {
        "Parameter": "seg_memfix",
        "Value": "",
        "Stage": "segment",
        "Description": (
            "Opt-in bounded-memory segmentation, comma-separated (empty = off; masks are identical): "
            "pct, lean, input, read, alloc, upsample, band, block, block_cuda, ooc (see bfs2/segmentation/memfix.py). "
            "The BFS_SEG_MEMFIX environment variable overrides it"
        ),
    },
    {
        "Parameter": "seg_band_ram_gb",
        "Value": "",
        "Stage": "segment",
        "Description": (
            "seg_memfix band: host RAM budget in GiB for one block of the band-streamed Cellpose run_3D "
            "(empty = a quarter of the available RAM)"
        ),
    },
    {
        "Parameter": "seg_band_dir",
        "Value": "",
        "Stage": "segment",
        "Description": (
            "seg_memfix band: directory for the disk-backed network output, or 'ram' "
            "(empty = automatic: a local disk with room, else RAM)"
        ),
    },
    {
        "Parameter": "seg_ooc_ram_gb",
        "Value": "",
        "Stage": "segment",
        "Description": (
            "seg_memfix ooc: host RAM budget in GiB for the out-of-core segmentation's chunks and slabs "
            "(empty = a quarter of the available RAM, at least 16); a smaller budget changes only buffer sizes, "
            "never the masks"
        ),
    },
    {
        "Parameter": "seg_ooc_dir",
        "Value": "",
        "Stage": "segment",
        "Description": (
            "seg_memfix ooc: scratch directory for the out-of-core segmentation (~21 bytes per downsampled voxel; "
            "empty = automatic: a local disk with room)"
        ),
    },
    {
        "Parameter": "seg_tile_grid",
        "Value": "anchored",
        "Stage": "segment",
        "Description": (
            "Cellpose segmentation frame: anchored (default: tiles on a fixed lattice at absolute coordinates over "
            "the ROI crop, absolute z resampling, full batches, pixel-unit flow following, statistics of the whole "
            "volume: content that moves with its crop gets the same masks, at about cellpose's cost; "
            "seg_tile_grid_halo also makes them independent of where the crop is cut; refuses the ROI-relative "
            "noise floor) or cellpose (Cellpose's own tiles spread over the ROI crop, statistics of the crop, flow "
            "following in normalised coordinates: the masks of BFS releases before anchored became the default)"
        ),
    },
    {
        "Parameter": "seg_tile_grid_halo",
        "Value": "False",
        "Stage": "segment",
        "Description": (
            "seg_tile_grid=anchored only: segment the ROI grown by a 64-voxel halo, every lattice tile over it "
            "reading real image context from the whole volume, so the masks inside the ROI do not depend on where "
            "the ROI is cut (exact for flow paths within the halo). Costs about 3x the network time"
        ),
    },
    {
        "Parameter": "seg_use_bfloat16",
        "Value": "False",
        "Stage": "segment",
        "Description": (
            "Run the PyTorch Cellpose network in bfloat16 instead of fp32 when TensorRT is not used "
            "(about 2x faster and half the weight VRAM). Off so a PyTorch run gives the same masks "
            "as a TensorRT run: bf16 segmented 100 nuclei where fp32 and TensorRT find 113 on a raw "
            "low-irradiance stack. TensorRT engines always build from the fp32 checkpoint"
        ),
    },
    {
        "Parameter": "seg_generate_performance_report",
        "Value": "False",
        "Stage": "segment",
        "Description": "Generate performance report CSV after segmentation",
    },
    {"Parameter": "seg_obj_filtering", "Value": "False", "Stage": "segment", "Description": "Enable object filtering"},
    {"Parameter": "seg_min_z_slices", "Value": "4", "Stage": "segment", "Description": "Minimum Z slices per object"},
    {"Parameter": "seg_min_object_volume", "Value": "5000", "Stage": "segment", "Description": "Minimum object volume"},
    {
        "Parameter": "seg_relabel_mode",
        "Value": "cell_by_nuclei",
        "Stage": "segment",
        "Description": "Mask relabeling: cell_by_nuclei, nuclei_by_cell, none",
    },
    {
        "Parameter": "seg_boundary_mode",
        "Value": "none",
        "Stage": "segment",
        "Description": "Boundary handling: shave nuclei, reassign nuclei, expand_cells to contain matched nuclei, none",
    },
    {
        "Parameter": "seg_keep_unmatched",
        "Value": "False",
        "Stage": "segment",
        "Description": "Keep cells without nuclei overlap (assign new IDs)",
    },
    {
        "Parameter": "seg_ensure_sequential",
        "Value": "True",
        "Stage": "segment",
        "Description": "Relabel masks to sequential IDs for CellProfiler",
    },
    {
        "Parameter": "seg_filter_cyto_by_nuclei",
        "Value": "False",
        "Stage": "segment",
        "Description": "Filter cell masks by nuclei overlap",
    },
    {
        "Parameter": "seg_anisotropy_override",
        "Value": "false",
        "Stage": "segment",
        "Description": "Override auto-calculated anisotropy ratio",
    },
    {
        "Parameter": "seg_anisotropy_override_value",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Explicit anisotropy ratio value when override enabled",
    },
    # Segmentation - Cellpose model discovery (the Segment page reads both via
    # get_param to build its model selectors; unregistered, save_params_csv_simple
    # deleted the rows on every GUI save and discovery silently fell back to the
    # bundled default folder).
    {
        "Parameter": "cellpose_model_dir",
        "Value": "models/segmentation_models",
        "Stage": "segment",
        "Description": "Root folder for bundled Cellpose models (relative to repo root)",
    },
    {
        "Parameter": "cellpose_variant",
        "Value": "",
        "Stage": "segment",
        "Description": "Selected Cellpose model variant folder under cellpose_model_dir (empty = flat layout)",
    },
    # Segmentation - Nuclei specific
    {
        "Parameter": "seg_model_nuc",
        "Value": "",
        "Stage": "segment",
        "Description": "Cellpose nuclei model: absolute path to a custom weights file, a built-in name (cpsam, cpsam_v2, cpdino, cpdino-vitb), an https:// or s3:// URL of a weights file (downloaded once into the Cellpose model cache; append #sha256=<hex> to pin it), or empty for the built-in 'cpsam' default",
    },
    {
        "Parameter": "seg_nuclei_method",
        "Value": "3d_flows",
        "Stage": "segment",
        "Description": "Nuclei segmentation method: 2d_stitched, 3d_flows",
    },
    {
        "Parameter": "seg_nuclei_flow_threshold",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Nuclei flow threshold",
    },
    {
        "Parameter": "seg_nuclei_cellprob_threshold",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Nuclei cell probability threshold",
    },
    {
        "Parameter": "seg_nuclei_flow3d_smooth_z",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Nuclei 3D flow smoothing Z-axis",
    },
    {
        "Parameter": "seg_nuclei_flow3d_smooth_xy",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Nuclei 3D flow smoothing XY-axis",
    },
    {
        "Parameter": "seg_nuclei_min_size",
        "Value": "100",
        "Stage": "segment",
        "Description": "Nuclei minimum size (voxels)",
    },
    {
        "Parameter": "seg_nuclei_stitch_threshold",
        "Value": "0.5",
        "Stage": "segment",
        "Description": "Nuclei stitch threshold for 2D stitching",
    },
    # Segmentation - Cell specific
    {
        "Parameter": "seg_model_cyto",
        "Value": "",
        "Stage": "segment",
        "Description": "Cellpose cell model: absolute path to a custom weights file, a built-in name (cpsam, cpsam_v2, cpdino, cpdino-vitb), an https:// or s3:// URL of a weights file (downloaded once into the Cellpose model cache; append #sha256=<hex> to pin it), or empty for the built-in 'cpsam' default",
    },
    {
        "Parameter": "seg_cell_method",
        "Value": "3d_flows",
        "Stage": "segment",
        "Description": "Cell segmentation method: 2d_stitched, 3d_flows",
    },
    {"Parameter": "seg_cell_flow_threshold", "Value": "0.0", "Stage": "segment", "Description": "Cell flow threshold"},
    {
        "Parameter": "seg_cell_cellprob_threshold",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Cell probability threshold",
    },
    {
        "Parameter": "seg_cell_flow3d_smooth_z",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Cell 3D flow smoothing Z-axis",
    },
    {
        "Parameter": "seg_cell_flow3d_smooth_xy",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Cell 3D flow smoothing XY-axis",
    },
    {
        "Parameter": "seg_cell_min_size",
        "Value": "200",
        "Stage": "segment",
        "Description": "Cell minimum size (voxels)",
    },
    {
        "Parameter": "seg_cell_stitch_threshold",
        "Value": "0.5",
        "Stage": "segment",
        "Description": "Cell stitch threshold for 2D stitching",
    },
    # Segmentation - Nuclei 2D preprocessing
    # Segmentation - Nuclei 3D preprocessing
    # Segmentation - Cell 2D preprocessing
    # Segmentation - Cell 3D preprocessing
    # Segmentation - ROI Detection
    {
        "Parameter": "seg_roi_source",
        "Value": "auto",
        "Stage": "segment",
        "Description": "ROI source: auto, nuclei, cyto, channel",
    },
    {
        "Parameter": "seg_roi_source_channel_index",
        "Value": "0",
        "Stage": "segment",
        "Description": "Channel index for ROI detection",
    },
    {
        "Parameter": "seg_roi_threshold_method",
        "Value": "robust",
        "Stage": "segment",
        "Description": "ROI threshold method: robust, otsu, percentile, manual",
    },
    {
        "Parameter": "seg_roi_percentile_value",
        "Value": "85.0",
        "Stage": "segment",
        "Description": "ROI percentile threshold value",
    },
    {
        "Parameter": "seg_roi_manual_threshold",
        "Value": "",
        "Stage": "segment",
        "Description": (
            "ROI intensity threshold for seg_roi_threshold_method=manual, in the segmentation input's units "
            "(required by manual; ignored otherwise)"
        ),
    },
    {
        "Parameter": "seg_roi_padding",
        "Value": "5,8,8",
        "Stage": "segment",
        "Description": "ROI padding (z,y,x pixels)",
    },
    {"Parameter": "seg_roi_min_size", "Value": "1000", "Stage": "segment", "Description": "Minimum ROI size (voxels)"},
    {
        "Parameter": "seg_roi_top_z_include_margin",
        "Value": "5",
        "Stage": "segment",
        "Description": "Include margin at top Z",
    },
    {
        "Parameter": "seg_roi_extend_dim_edges",
        "Value": "True",
        "Stage": "segment",
        "Description": (
            "Grow the detected ROI through dim but real tissue at the specimen's edges (added in #825). False "
            "gives the box ROI detection gave before #825, which reproduces runs made before it (the BFS paper's "
            "Figures 2-4)."
        ),
    },
    {"Parameter": "seg_gpu_roi", "Value": "True", "Stage": "segment", "Description": "Use GPU for ROI detection"},
    {
        "Parameter": "seg_roi_timeout",
        "Value": "0",
        "Stage": "segment",
        "Description": "ROI detection time budget in seconds, checked before each expensive stage (0 = no limit)",
    },
    {
        "Parameter": "seg_skip_roi_if_slow",
        "Value": "True",
        "Stage": "segment",
        "Description": "Past seg_roi_timeout, skip the rest of ROI detection and segment the whole volume (else only warn)",
    },
    {
        "Parameter": "seg_save_roi_visualization",
        "Value": "False",
        "Stage": "segment",
        "Description": "Save ROI visualization images",
    },
    {
        "Parameter": "seg_save_roi_binary_mask",
        "Value": "False",
        "Stage": "segment",
        "Description": "Save ROI binary masks",
    },
    {
        "Parameter": "seg_roi_viz_every_n",
        "Value": "10",
        "Stage": "segment",
        "Description": "ROI viz frequency (every N slices)",
    },
    # Segmentation - Multi-ROI
    {
        "Parameter": "seg_multi_roi_enable",
        "Value": "False",
        "Stage": "segment",
        "Description": "Enable multi-ROI (multiple disconnected regions)",
    },
    {
        "Parameter": "seg_multi_roi_max_components",
        "Value": "5",
        "Stage": "segment",
        "Description": "Maximum ROI components",
    },
    {
        "Parameter": "seg_multi_roi_open_radius",
        "Value": "3",
        "Stage": "segment",
        "Description": "Morphological opening radius",
    },
    # Segmentation - 2D Stitched Method (legacy compatibility)
    {
        "Parameter": "seg_stitch_percentile_low",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Stitched method percentile low",
    },
    {
        "Parameter": "seg_stitch_percentile_high",
        "Value": "99.0",
        "Stage": "segment",
        "Description": "Stitched method percentile high",
    },
    {
        "Parameter": "seg_stitch_norm3d",
        "Value": "True",
        "Stage": "segment",
        "Description": "Stitched method normalize 3D",
    },
    {
        "Parameter": "seg_stitch_invert",
        "Value": "False",
        "Stage": "segment",
        "Description": "Stitched method invert intensity",
    },
    {
        "Parameter": "seg_stitch_stretch_method",
        "Value": "Percentile Stretch",
        "Stage": "segment",
        "Description": "Stitched method stretch type",
    },
    {
        "Parameter": "seg_stitch_enable_percentile_stretch",
        "Value": "True",
        "Stage": "segment",
        "Description": "Stitched method enable stretch",
    },
    {
        "Parameter": "seg_stitch_noise_floor_enable",
        "Value": "False",
        "Stage": "segment",
        "Description": "Stitched method noise floor",
    },
    {
        "Parameter": "seg_stitch_noise_floor_scale",
        "Value": "2.0",
        "Stage": "segment",
        "Description": "Noise floor scale factor (2D-stitched preprocessing)",
    },
    {
        "Parameter": "seg_stitch_noise_floor_min",
        "Value": "0",
        "Stage": "segment",
        "Description": "Noise floor minimum value (2D-stitched preprocessing)",
    },
    {
        "Parameter": "seg_stitch_smooth_radius",
        "Value": "0",
        "Stage": "segment",
        "Description": "Smoothing radius (2D-stitched preprocessing)",
    },
    {
        "Parameter": "seg_stitch_sharpen_radius",
        "Value": "0",
        "Stage": "segment",
        "Description": "Sharpening radius (2D-stitched preprocessing)",
    },
    {
        "Parameter": "seg_stitch_minmax_auto",
        "Value": "True",
        "Stage": "segment",
        "Description": "Min/Max stretch: auto per-timepoint tile-norm bounds (robust floor/ceiling, not literal min/max) (2D-stitched); False = fixed bounds held constant across the timelapse",
    },
    {
        "Parameter": "seg_stitch_minmax_min",
        "Value": "0",
        "Stage": "segment",
        "Description": "Min/Max stretch: fixed minimum (2D-stitched, used when auto is False)",
    },
    {
        "Parameter": "seg_stitch_minmax_max",
        "Value": "65535",
        "Stage": "segment",
        "Description": "Min/Max stretch: fixed maximum (2D-stitched, used when auto is False)",
    },
    {
        "Parameter": "seg_stitch_tile_norm_blocksize",
        "Value": "0",
        "Stage": "segment",
        "Description": "Tile normalization blocksize (2D-stitched; 0 = disabled)",
    },
    {
        "Parameter": "seg_stitch_tile_norm_smooth3d",
        "Value": "0",
        "Stage": "segment",
        "Description": "Tile normalization 3D smoothing (2D-stitched)",
    },
    # Segmentation - 3D Flows Method (legacy compatibility)
    {
        "Parameter": "seg_flow_percentile_low",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "3D flows percentile low",
    },
    {
        "Parameter": "seg_flow_percentile_high",
        "Value": "99.0",
        "Stage": "segment",
        "Description": "3D flows percentile high",
    },
    {"Parameter": "seg_flow_norm3d", "Value": "True", "Stage": "segment", "Description": "3D flows normalize 3D"},
    {"Parameter": "seg_flow_invert", "Value": "False", "Stage": "segment", "Description": "3D flows invert intensity"},
    {
        "Parameter": "seg_flow_stretch_method",
        "Value": "Percentile Stretch",
        "Stage": "segment",
        "Description": "3D flows stretch type",
    },
    {
        "Parameter": "seg_flow_enable_percentile_stretch",
        "Value": "True",
        "Stage": "segment",
        "Description": "3D flows enable stretch",
    },
    {
        "Parameter": "seg_flow_noise_floor_enable",
        "Value": "False",
        "Stage": "segment",
        "Description": "3D flows noise floor",
    },
    {
        "Parameter": "seg_flow_noise_floor_scale",
        "Value": "2.0",
        "Stage": "segment",
        "Description": "Noise floor scale factor (3D-flows preprocessing)",
    },
    {
        "Parameter": "seg_flow_noise_floor_min",
        "Value": "0",
        "Stage": "segment",
        "Description": "Noise floor minimum value (3D-flows preprocessing)",
    },
    {
        "Parameter": "seg_flow_smooth_radius",
        "Value": "0",
        "Stage": "segment",
        "Description": "Smoothing radius (3D-flows preprocessing)",
    },
    {
        "Parameter": "seg_flow_sharpen_radius",
        "Value": "0",
        "Stage": "segment",
        "Description": "Sharpening radius (3D-flows preprocessing)",
    },
    {
        "Parameter": "seg_flow_minmax_auto",
        "Value": "True",
        "Stage": "segment",
        "Description": "Min/Max stretch: auto per-timepoint tile-norm bounds (robust floor/ceiling, not literal min/max) (3D-flows); False = fixed bounds held constant across the timelapse",
    },
    {
        "Parameter": "seg_flow_minmax_min",
        "Value": "0",
        "Stage": "segment",
        "Description": "Min/Max stretch: fixed minimum (3D-flows, used when auto is False)",
    },
    {
        "Parameter": "seg_flow_minmax_max",
        "Value": "65535",
        "Stage": "segment",
        "Description": "Min/Max stretch: fixed maximum (3D-flows, used when auto is False)",
    },
    {
        "Parameter": "seg_flow_tile_norm_blocksize",
        "Value": "0",
        "Stage": "segment",
        "Description": "Tile normalization blocksize (3D-flows; 0 = disabled)",
    },
    {
        "Parameter": "seg_flow_tile_norm_smooth3d",
        "Value": "0",
        "Stage": "segment",
        "Description": "Tile normalization 3D smoothing (3D-flows)",
    },
    # Segmentation - Cell/Cyto 2D Stitched preprocessing (H4: cyto follows seg_cell_method)
    {
        "Parameter": "seg_cell_stitch_percentile_low",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Cell stitched method percentile low",
    },
    {
        "Parameter": "seg_cell_stitch_percentile_high",
        "Value": "99.0",
        "Stage": "segment",
        "Description": "Cell stitched method percentile high",
    },
    {
        "Parameter": "seg_cell_stitch_norm3d",
        "Value": "True",
        "Stage": "segment",
        "Description": "Cell stitched method normalize 3D",
    },
    {
        "Parameter": "seg_cell_stitch_invert",
        "Value": "False",
        "Stage": "segment",
        "Description": "Cell stitched method invert intensity",
    },
    {
        "Parameter": "seg_cell_stitch_stretch_method",
        "Value": "Percentile Stretch",
        "Stage": "segment",
        "Description": "Cell stitched method stretch type",
    },
    {
        "Parameter": "seg_cell_stitch_enable_percentile_stretch",
        "Value": "True",
        "Stage": "segment",
        "Description": "Cell stitched method enable stretch",
    },
    {
        "Parameter": "seg_cell_stitch_noise_floor_enable",
        "Value": "False",
        "Stage": "segment",
        "Description": "Cell stitched method noise floor",
    },
    {
        "Parameter": "seg_cell_stitch_noise_floor_scale",
        "Value": "2.0",
        "Stage": "segment",
        "Description": "Noise floor scale factor (cell 2D-stitched preprocessing)",
    },
    {
        "Parameter": "seg_cell_stitch_noise_floor_min",
        "Value": "0",
        "Stage": "segment",
        "Description": "Noise floor minimum value (cell 2D-stitched preprocessing)",
    },
    {
        "Parameter": "seg_cell_stitch_smooth_radius",
        "Value": "0",
        "Stage": "segment",
        "Description": "Smoothing radius (cell 2D-stitched preprocessing)",
    },
    {
        "Parameter": "seg_cell_stitch_sharpen_radius",
        "Value": "0",
        "Stage": "segment",
        "Description": "Sharpening radius (cell 2D-stitched preprocessing)",
    },
    {
        "Parameter": "seg_cell_stitch_minmax_auto",
        "Value": "True",
        "Stage": "segment",
        "Description": "Min/Max stretch: auto per-timepoint tile-norm bounds (robust floor/ceiling, not literal min/max) (cell 2D-stitched); False = fixed bounds held constant across the timelapse",
    },
    {
        "Parameter": "seg_cell_stitch_minmax_min",
        "Value": "0",
        "Stage": "segment",
        "Description": "Min/Max stretch: fixed minimum (cell 2D-stitched, used when auto is False)",
    },
    {
        "Parameter": "seg_cell_stitch_minmax_max",
        "Value": "65535",
        "Stage": "segment",
        "Description": "Min/Max stretch: fixed maximum (cell 2D-stitched, used when auto is False)",
    },
    {
        "Parameter": "seg_cell_stitch_tile_norm_blocksize",
        "Value": "0",
        "Stage": "segment",
        "Description": "Tile normalization blocksize (cell 2D-stitched; 0 = disabled)",
    },
    {
        "Parameter": "seg_cell_stitch_tile_norm_smooth3d",
        "Value": "0",
        "Stage": "segment",
        "Description": "Tile normalization 3D smoothing (cell 2D-stitched)",
    },
    # Segmentation - Cell/Cyto 3D Flows preprocessing (H4: cyto follows seg_cell_method)
    {
        "Parameter": "seg_cell_flow_percentile_low",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Cell 3D flows percentile low",
    },
    {
        "Parameter": "seg_cell_flow_percentile_high",
        "Value": "99.0",
        "Stage": "segment",
        "Description": "Cell 3D flows percentile high",
    },
    {
        "Parameter": "seg_cell_flow_norm3d",
        "Value": "True",
        "Stage": "segment",
        "Description": "Cell 3D flows normalize 3D",
    },
    {
        "Parameter": "seg_cell_flow_invert",
        "Value": "False",
        "Stage": "segment",
        "Description": "Cell 3D flows invert intensity",
    },
    {
        "Parameter": "seg_cell_flow_stretch_method",
        "Value": "Percentile Stretch",
        "Stage": "segment",
        "Description": "Cell 3D flows stretch type",
    },
    {
        "Parameter": "seg_cell_flow_enable_percentile_stretch",
        "Value": "True",
        "Stage": "segment",
        "Description": "Cell 3D flows enable stretch",
    },
    {
        "Parameter": "seg_cell_flow_noise_floor_enable",
        "Value": "False",
        "Stage": "segment",
        "Description": "Cell 3D flows noise floor",
    },
    {
        "Parameter": "seg_cell_flow_noise_floor_scale",
        "Value": "2.0",
        "Stage": "segment",
        "Description": "Noise floor scale factor (cell 3D-flows preprocessing)",
    },
    {
        "Parameter": "seg_cell_flow_noise_floor_min",
        "Value": "0",
        "Stage": "segment",
        "Description": "Noise floor minimum value (cell 3D-flows preprocessing)",
    },
    {
        "Parameter": "seg_cell_flow_smooth_radius",
        "Value": "0",
        "Stage": "segment",
        "Description": "Smoothing radius (cell 3D-flows preprocessing)",
    },
    {
        "Parameter": "seg_cell_flow_sharpen_radius",
        "Value": "0",
        "Stage": "segment",
        "Description": "Sharpening radius (cell 3D-flows preprocessing)",
    },
    {
        "Parameter": "seg_cell_flow_minmax_auto",
        "Value": "True",
        "Stage": "segment",
        "Description": "Min/Max stretch: auto per-timepoint tile-norm bounds (robust floor/ceiling, not literal min/max) (cell 3D-flows); False = fixed bounds held constant across the timelapse",
    },
    {
        "Parameter": "seg_cell_flow_minmax_min",
        "Value": "0",
        "Stage": "segment",
        "Description": "Min/Max stretch: fixed minimum (cell 3D-flows, used when auto is False)",
    },
    {
        "Parameter": "seg_cell_flow_minmax_max",
        "Value": "65535",
        "Stage": "segment",
        "Description": "Min/Max stretch: fixed maximum (cell 3D-flows, used when auto is False)",
    },
    {
        "Parameter": "seg_cell_flow_tile_norm_blocksize",
        "Value": "0",
        "Stage": "segment",
        "Description": "Tile normalization blocksize (cell 3D-flows; 0 = disabled)",
    },
    {
        "Parameter": "seg_cell_flow_tile_norm_smooth3d",
        "Value": "0",
        "Stage": "segment",
        "Description": "Tile normalization 3D smoothing (cell 3D-flows)",
    },
    {"Parameter": "seg_flow3d_smooth", "Value": "2.0", "Stage": "segment", "Description": "3D flow smoothing factor"},
    # Segmentation - Merge Detection
    {
        "Parameter": "seg_enable_merged",
        "Value": "False",
        "Stage": "segment",
        "Description": "Enable merged cell detection",
    },
    {
        "Parameter": "seg_merged_volume_threshold",
        "Value": "2.0",
        "Stage": "segment",
        "Description": "Volume threshold ratio for merge detection",
    },
    {
        "Parameter": "seg_merged_z_peak_threshold",
        "Value": "2",
        "Stage": "segment",
        "Description": "Z-axis peak threshold for merge detection",
    },
    {
        "Parameter": "seg_merged_score_threshold",
        "Value": "0.4",
        "Stage": "segment",
        "Description": "Detection score threshold",
    },
    {
        "Parameter": "seg_merged_smoothing_sigma",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Smoothing sigma for intensity profile",
    },
    {
        "Parameter": "seg_merged_peak_height_ratio",
        "Value": "0.15",
        "Stage": "segment",
        "Description": "Minimum peak height ratio",
    },
    {
        "Parameter": "seg_merged_peak_prominence_ratio",
        "Value": "0.1",
        "Stage": "segment",
        "Description": "Minimum peak prominence ratio",
    },
    {
        "Parameter": "seg_merged_peak_distance",
        "Value": "4",
        "Stage": "segment",
        "Description": "Minimum peak distance in Z",
    },
    {
        "Parameter": "seg_merged_padding",
        "Value": "1,1,1",
        "Stage": "segment",
        "Description": "ROI padding for re-segmentation (z,y,x)",
    },
    {
        "Parameter": "seg_merged_min_overlap_ratio",
        "Value": "0.5",
        "Stage": "segment",
        "Description": "Minimum overlap ratio for merge assignment",
    },
    {
        "Parameter": "seg_reseg_batch_size",
        "Value": "16",
        "Stage": "segment",
        "Description": "Batch size for re-segmentation",
    },
    # The four cellpose eval settings that decide whether a merged object
    # actually splits. Defaults match eval_3d_flows_for_resegmentation's own, so
    # adding them changes nothing until someone tunes them; they exist so a value
    # found interactively in the sheet reviewer can be carried back to the run.
    {
        "Parameter": "seg_reseg_flow_threshold",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Flow error threshold for merged-nucleus re-segmentation (0 = accept all flows)",
    },
    {
        "Parameter": "seg_reseg_cellprob_threshold",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Cell probability threshold for re-segmentation; lower splits more readily",
    },
    {
        "Parameter": "seg_reseg_min_size",
        "Value": "1000",
        "Stage": "segment",
        "Description": "Minimum voxel count for a re-segmented fragment to be kept",
    },
    {
        "Parameter": "seg_reseg_flow3d_smooth",
        "Value": "1.5",
        "Stage": "segment",
        "Description": "3D flow smoothing sigma for re-segmentation (lower preserves finer separations)",
    },
    # Segmentation - Cellpose Advanced
    {
        "Parameter": "seg_nuclei_normalize",
        "Value": "True",
        "Stage": "segment",
        "Description": "Normalize 3D volume for nuclei",
    },
    {
        "Parameter": "seg_nuclei_niter",
        "Value": "0",
        "Stage": "segment",
        "Description": "Cellpose iterations for nuclei (0=auto)",
    },
    {
        "Parameter": "seg_cell_normalize",
        "Value": "True",
        "Stage": "segment",
        "Description": "Normalize 3D volume for cells",
    },
    {
        "Parameter": "seg_cell_niter",
        "Value": "0",
        "Stage": "segment",
        "Description": "Cellpose iterations for cells (0=auto)",
    },
    # Segmentation - Crop Preprocessing for Re-segmentation
    {
        "Parameter": "seg_enable_crop_preprocessing",
        "Value": "True",
        "Stage": "segment",
        "Description": "Enable crop preprocessing for re-segmentation",
    },
    {
        "Parameter": "seg_crop_percentile_low",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Crop percentile low for contrast stretch",
    },
    {
        "Parameter": "seg_crop_percentile_high",
        "Value": "90.0",
        "Stage": "segment",
        "Description": "Crop percentile high for contrast stretch",
    },
    {
        "Parameter": "seg_crop_normalize",
        "Value": "True",
        "Stage": "segment",
        "Description": "Normalize crop for re-segmentation",
    },
    {
        "Parameter": "seg_crop_norm3d",
        "Value": "True",
        "Stage": "segment",
        "Description": "Normalize crop across 3D volume",
    },
    {
        "Parameter": "seg_crop_invert",
        "Value": "False",
        "Stage": "segment",
        "Description": "Invert crop intensity for re-segmentation",
    },
    {
        "Parameter": "seg_crop_sharpen_radius",
        "Value": "0",
        "Stage": "segment",
        "Description": "Sharpen radius for crop preprocessing",
    },
    {
        "Parameter": "seg_crop_smooth_radius",
        "Value": "0",
        "Stage": "segment",
        "Description": "Smooth radius for crop preprocessing",
    },
    {
        "Parameter": "seg_crop_tile_norm_blocksize",
        "Value": "0",
        "Stage": "segment",
        "Description": "Tile normalization block size for crop preprocessing",
    },
    {
        "Parameter": "seg_save_merged_analysis",
        "Value": "True",
        "Stage": "segment",
        "Description": "Save merged cell analysis data",
    },
    {
        "Parameter": "seg_save_merged_crops",
        "Value": "True",
        "Stage": "segment",
        "Description": "Save merged cell crop images",
    },
    {
        "Parameter": "seg_use_cropped",
        "Value": "False",
        "Stage": "segment",
        "Description": "Use cropped data for segmentation",
    },
    # Segmentation - I/O and Performance
    {
        "Parameter": "seg_use_gpu_filtering",
        "Value": "True",
        "Stage": "segment",
        "Description": "Use GPU for mask filtering",
    },
    {"Parameter": "seg_skip_if_exists", "Value": "False", "Stage": "segment", "Description": "Skip if output exists"},
    {"Parameter": "seg_verbose_logging", "Value": "False", "Stage": "segment", "Description": "Verbose logging"},
    {
        "Parameter": "seg_brightfield_channel",
        "Value": "0",
        "Stage": "segment",
        "Description": "Brightfield channel index for structure segmentation",
    },
    {
        "Parameter": "seg_use_denoised",
        "Value": "True",
        "Stage": "segment",
        "Description": "Segment from denoised outputs when available",
    },
    {
        "Parameter": "seg_use_raw",
        "Value": "False",
        "Stage": "segment",
        "Description": "Segment from raw extraction outputs instead of preprocessed",
    },
    {
        "Parameter": "seg_model_type",
        "Value": "cpsam",
        "Stage": "segment",
        "Description": "Cellpose model type for the direct CLI segmentation request",
    },
    {"Parameter": "seg_debug_mode", "Value": "False", "Stage": "segment", "Description": "Debug mode"},
    {
        "Parameter": "seg_save_preprocess_crops",
        "Value": "False",
        "Stage": "segment",
        "Description": "Save preprocessed crops",
    },
    {
        "Parameter": "seg_save_preprocess_seg_crops",
        "Value": "False",
        "Stage": "segment",
        "Description": "Save segmentation masks at preprocessed crop resolution",
    },
    {
        "Parameter": "seg_load_from_seg_crops",
        "Value": "false",
        "Stage": "segment",
        "Description": "Load segmentation input from previously saved preprocessed crops",
    },
    {
        "Parameter": "seg_fix_fragments_before",
        "Value": "false",
        "Stage": "segment",
        "Description": "Fix fragmented masks before merge detection",
    },
    {
        "Parameter": "seg_fix_fragments_after",
        "Value": "false",
        "Stage": "segment",
        "Description": "Fix fragmented masks after merge detection",
    },
    {
        "Parameter": "seg_fragment_max_pct",
        "Value": "10",
        "Stage": "segment",
        "Description": "Maximum fragment size (percent of parent) to merge",
    },
    {
        "Parameter": "seg_fix_plane_bleed",
        "Value": "false",
        "Stage": "segment",
        "Description": (
            "Give voxels Cellpose's 3-D flows carried into a neighbouring nucleus back to it, one z-plane at a "
            "time (segmentation/plane_bleed.fix_plane_bleed). A plane piece goes to the nucleus it mostly "
            "touches when it is small for its own label or a concave crescent pressed into a convex "
            "neighbour. Runs on nuclei before fragment merge and harmonization, with or without cells; "
            "refused by the out-of-core path."
        ),
    },
    {
        "Parameter": "seg_mitotic_correction",
        "Value": "false",
        "Stage": "segment",
        "Description": (
            "Repair the nuclei masks of strongly anisotropic data (e.g. 2 um planes at 0.26 um pixels) before "
            "tracking (segmentation/mitotic_correction.py): join a mitotic figure's pieces, give flow-bleed plane "
            "pieces back (includes seg_fix_plane_bleed), join a nucleus cut into pieces, split two nuclei stacked "
            "in z, and re-cut boundaries along the nucleus's own curve. With "
            "seg_mitotic_correction_membrane_dir it also moves seams onto the membrane and splits labels holding "
            "two cells. Fitted on a mouse organoid; leave off for data that segments cleanly. CPU; needs the "
            "nuclei intensity volume; refused by the out-of-core path."
        ),
    },
    {
        "Parameter": "seg_mitotic_correction_membrane_dir",
        "Value": "",
        "Stage": "segment",
        "Description": (
            "Folder of membrane-channel volumes (e.g. denoised CAAX) for seg_mitotic_correction, one per "
            "timepoint, named like the nuclei input with _C<nuclei_channel_index>_ replaced by "
            "_C<cyto_channel_index>_. A relative folder is read from the nuclei input's own folder, so '.' "
            "is this run's own denoised membrane channel (denoise both channels). Blank = run only the steps "
            "that need no membrane."
        ),
    },
    {
        "Parameter": "seg_merge_fragments",
        "Value": "false",
        "Stage": "segment",
        "Description": (
            "Merge over-segmented nucleus fragments back into their parent label before the mask is "
            "written, via segmentation/fragment_merge.merge_oversegmented_nuclei. Distinct from "
            "seg_fix_fragments_before/after, which repair plane-DISCONNECTED voxels inside one label: "
            "this joins SEPARATE labels that are pieces of one nucleus. Rule A catches a sliver beside a "
            "large parent, Rule B a mitotic ~50/50 split (sphericity-gated), Rule C a crosswise-sliced "
            "elongated mitotic figure (cross-contact, shape-agnostic -- the rule that fires on anaphase "
            "and telophase chromatin, where merging two halves of a dumbbell LOWERS sphericity and so "
            "Rule B cannot help)."
        ),
    },
    {
        "Parameter": "seg_reject_hot_specks",
        "Value": "",
        "Stage": "segment",
        "Description": (
            "Erase fiducial beads before the merge rules run. A phagocytosed bead segments as a "
            "small near-point-source object far brighter than any nucleus (measured: p99 53899 "
            "against a population median of 9645, at 218 um^3 against 839); left in it becomes a "
            "track and can be absorbed INTO a real nucleus's mask. Blank or false = off."
        ),
    },
    {
        "Parameter": "seg_hot_speck_brightness_factor",
        "Value": "3.0",
        "Stage": "segment",
        "Description": (
            "How many times the frame's MEDIAN per-object p99 intensity an object must reach to "
            "count as a bead. Relative, not an absolute count, so gain/exposure changes cannot "
            "silently switch the test off. 0 disables it."
        ),
    },
    {
        "Parameter": "seg_hot_speck_max_um3",
        "Value": "600",
        "Stage": "segment",
        "Description": (
            "A bead must ALSO be smaller than this. Brightness alone would reject a genuinely "
            "bright mitotic nucleus, so both conditions are required."
        ),
    },
    {
        "Parameter": "seg_merge_union_max_um3",
        "Value": "",
        "Stage": "segment",
        "Description": (
            "Rule D ceiling in um^3 (blank or 0 = rule off). Two TOUCHING labels are merged when their "
            "COMBINED volume stays below this and their contact fraction clears the rule's threshold. "
            "This is stoichiometry, not geometry: set it below twice the smallest real interphase "
            "nucleus and two pieces summing under it cannot BE two nuclei whatever shape they make. It "
            "catches the anaphase/telophase halves that Rule B rejects, because merging two lobes of a "
            "dumbbell LOWERS sphericity. For H2B (interphase 600-1400 um^3) a 1000 um^3 ceiling was "
            "measured to separate cleanly: pairs under it had contact fraction 0.11-0.19 against "
            "0.03-0.04 for the 3000 pairs above it. Contact fraction alone does NOT separate them "
            "(real neighbours reach 0.14-0.16), so the ceiling is what makes the rule safe."
        ),
    },
    {
        "Parameter": "seg_merge_rounds",
        "Value": "1",
        "Stage": "segment",
        "Description": (
            "How many times to re-run the merge rules on their own output, stopping early when a round "
            "changes nothing. MEASURED AS A NO-OP on a lattice H2B series: rounds=1 and rounds=3 gave "
            "identical output (1884 objects over 10 frames, 27 Rule D merges), because the union-find "
            "already chains merges transitively within a single pass. Default 1; raising it costs a full "
            "extra pass per round for no measured gain. Kept because a dataset whose median nucleus volume "
            "shifts sharply after merging (Rule A's threshold is a fraction of that median) could behave "
            "differently -- measure before raising it."
        ),
    },
    {
        "Parameter": "seg_merge_min_volume_um3",
        "Value": "",
        "Stage": "segment",
        "Description": (
            "Objects below this volume are dropped after merging (blank or 0 = keep everything). Applies "
            "only when seg_merge_fragments is on. Expressed in um^3 and converted to voxels from the "
            "resolved voxel sampling, so the same value carries across datasets with different sampling. "
            "Set it to the smallest real nucleus for the biology: for H2B the smallest mitotic nuclei are "
            "~150-200 um^3, so 150 removes apoptotic debris and beads without touching a real nucleus. "
            "Leaving it blank keeps sub-nuclear debris, which becomes short spurious tracks downstream."
        ),
    },
    {
        "Parameter": "track_fragment_correction",
        "Value": "false",
        "Stage": "track",
        "Description": (
            "After tracking, merge over-segmented pieces back into their parent and TRACK AGAIN. Uses the "
            "one signal a per-frame merger cannot have: how long the object survived. Volume alone cannot "
            "separate a piece from a real mitotic nucleus (both are 150-600 um^3), but duration can -- at a "
            "~5 min cadence a real mitotic figure lasts ~9-12 frames. Costs a second tracking pass."
        ),
    },
    {
        "Parameter": "track_fragment_rejoin",
        "Value": "false",
        "Stage": "track",
        "Description": (
            "After tracking, rejoin the pieces a prophase nucleus was segmented into, then TRACK AGAIN. "
            "A nucleus that loses a real share of its volume in one frame, while a small piece sits inside "
            "the footprint it occupied last frame and touches it more than anything else, gets that piece "
            "back. Refuses a real division, whose two daughters conserve the parent's volume. Costs a "
            "second tracking pass."
        ),
    },
    {
        "Parameter": "track_appearance_weight",
        "Value": "0.03",
        "Stage": "track",
        "Description": (
            "Weight of the intensity appearance term: the change in a nucleus's mean and std "
            "intensity between frames, in units of the frame's spread of those values across nuclei, "
            "capped at 1. Breaks near-ties the masks cannot (at 0.03 it can only change a link whose "
            "geometric cost margin is under 0.03); larger weights broke more links than they fixed on "
            "the CTC training data. Acts only when intensity images are found; 0 disables it."
        ),
    },
    {
        "Parameter": "track_link_model",
        "Value": "default",
        "Stage": "track",
        "Description": (
            "Learned scorer that may veto a division the tracking gates admitted: a small gradient-"
            "boosted tree model over the candidate's geometry, sizes, signal, border contact, track "
            "history, appearance, link costs and local density, trained on the Cell Tracking Challenge "
            "ground truth (scripts/train_tracking_scorer.py). It only refuses candidates the gates "
            "already admit, so it never creates a division. 'default' uses the model shipped with BFS2, a "
            "path uses that model JSON, 'none' switches it off."
        ),
    },
    {
        "Parameter": "track_intensity_image_folder",
        "Value": "",
        "Stage": "track",
        "Description": (
            "Folder of the intensity volumes the masks were segmented from, matched to the masks by "
            "name (<stem>_cp_masks.tif <- <stem>.tif), for the appearance term. Empty uses the "
            "project's preprocessed folder for these masks (segmented/<P>_<method> -> preprocessed/<P>)."
        ),
    },
    {
        "Parameter": "track_bead_filter",
        "Value": "false",
        "Stage": "track",
        "Description": (
            "This dataset contains fiducial beads: filter them out of tracking. A property of the SAMPLE, "
            "unrelated to the Load Data bead_path (the bead stack for channel alignment), which tracking "
            "never reads. After tracking, beads are removed -- keeping the best track_bead_keep_fiducials "
            "as stage-drift references -- and the masks are TRACKED AGAIN. A detection is removed only "
            "when its whole TRACK is bright and small: at least track_bead_min_run consecutive frames "
            "above track_bead_min_intensity and under track_bead_max_um3, and at least 80% of that "
            "track's own detections bead-like. One frame cannot separate a bead from an anaphase daughter "
            "-- both measure p99 48-55k at 326-548 um3 -- and neither can the run length alone; the track "
            "must also live track_bead_min_track_frames and move under track_bead_max_motion_um. Reads "
            "the intensity volumes the masks were segmented from (see track_bead_image_folder) and needs "
            "track_bead_min_intensity; when either is missing the run says so and tracks without it."
        ),
    },
    {
        "Parameter": "track_bead_image_folder",
        "Value": "",
        "Stage": "track",
        "Description": (
            "Folder of intensity volumes for the bead filter, matching the masks by timepoint. Blank "
            "(the usual case): track_intensity_image_folder, else the project's preprocessed folder the "
            "masks were segmented from (segmented/<P>_<method> -> preprocessed/<P>). Not the Load Data "
            "bead_path: that is the channel-alignment bead stack, a separate acquisition."
        ),
    },
    {
        "Parameter": "track_bead_min_intensity",
        "Value": "0",
        "Stage": "track",
        "Description": (
            "Absolute p99 intensity at or above which an object may be a bead, in the units of the "
            "preprocessed volumes (48000 on the AICS61 lattice denoised data: beads 51-56k, interphase "
            "nuclei below ~37k). Set per dataset, not derived: it depends on the camera, the dye and the "
            "denoise rescale, and the one data-derived form tried, a ratio to the frame median, missed 17% "
            "of bead detections because a frame crowded with mitotic chromatin lifts the median. 0 with "
            "track_bead_filter on: the run says the threshold is missing and tracks without the filter."
        ),
    },
    {
        "Parameter": "track_bead_min_track_frames",
        "Value": "10",
        "Stage": "track",
        "Description": (
            "Frames a track must live before it can be called a bead. A bright+small RUN is NOT enough: "
            "on an annotated series, confirmed anaphase nuclei stayed bright and small for 6 frames, so a "
            "run rule alone deleted eight real nuclei, six of them mitotic. A fiducial bead is a fixed "
            "marker that persists. A second review (2026-09-25) confirmed beads of 25-28 frames that a 35-frame "
            "floor let through; nothing but those beads is removed at 10 on that series, and the anaphase "
            "tracks that looked bead-like lasted at most 8 frames. "
            "Tuned for precision: leaving a bead in costs one object, deleting a mitotic nucleus teaches "
            "the model to erase them."
        ),
    },
    {
        "Parameter": "track_bead_max_motion_um",
        "Value": "2.5",
        "Stage": "track",
        "Description": (
            "Mean centroid step, in microns per frame, above which an object moves like a nucleus rather "
            "than a fixed fiducial marker. Applied together with track_bead_min_track_frames. This decides "
            "what IS a bead; track_bead_fiducial_max_drift_um decides which beads are kept."
        ),
    },
    {
        "Parameter": "track_bead_keep_fiducials",
        "Value": "5",
        "Stage": "track",
        "Description": (
            "Beads KEPT as stage-drift references instead of erased. Deleting every bead destroys the "
            "fixed markers downstream drift correction depends on. The best few are retained: full "
            "length, least drift, furthest from any nucleus, nearest the coverslip (z minimum). 0 "
            "restores the old behaviour of erasing all of them. Retained fiducials are excluded from "
            "tracking_statistics.csv, which reports nuclei only."
        ),
    },
    {
        "Parameter": "track_bead_fiducial_max_drift_um",
        "Value": "3.0",
        "Stage": "track",
        "Description": (
            "Upper limit on a fiducial's PEAK per-frame displacement, in microns. NOT 'never moves': the "
            "stage itself drifts and that drift is the signal being measured. On the AICS61 lattice "
            "series the fiducials peak at 2.51-2.77 um per frame (17-19 voxels) while averaging only "
            "0.46-0.50, so a limit applied to the mean would delete every marker on a drifting stage."
        ),
    },
    {
        "Parameter": "track_bead_fiducial_min_nucleus_dist_um",
        "Value": "10.0",
        "Stage": "track",
        "Description": (
            "How far a fiducial must stay from every nucleus, in microns. A phagocytosed bead travels "
            "with the cell and is useless as a drift reference: on the AICS61 series the three beads "
            "that were taken up came within 7.8-8.6 um of a nucleus, while every usable fiducial stayed "
            "at least 14.9 um away."
        ),
    },
    {
        "Parameter": "track_bead_max_um3",
        "Value": "600",
        "Stage": "track",
        "Description": "Objects at or above this volume are nuclei whatever their intensity.",
    },
    {
        "Parameter": "track_bead_min_run",
        "Value": "3",
        "Stage": "track",
        "Description": (
            "Consecutive frames a track must stay bright AND small before its detections are dropped. "
            "This alone does not separate beads from anaphase daughters: annotated daughters stayed "
            "bright and small for up to 6 frames. track_bead_min_track_frames and "
            "track_bead_max_motion_um are what protect them."
        ),
    },
    {
        "Parameter": "track_merge_split",
        "Value": "false",
        "Stage": "track",
        "Description": (
            "After tracking, split objects the tracks reveal as two nuclei fused, then TRACK AGAIN. A "
            "merged object jumps to >=1.6x its own recent volume while covering two nuclei that each have "
            "their own history in the previous frame; those two seed a watershed inside it. Refuses a "
            "mitotic nucleus flickering between whole and pieces, and any seed covering less than 30% of "
            "its own volume. Costs a second tracking pass."
        ),
    },
    {
        "Parameter": "track_merge_split_min_history",
        "Value": "5",
        "Stage": "track",
        "Description": (
            "Frames a candidate's track must LIVE in total for it to seed a split -- not frames it had "
            "already run when the merge happened. Those differ: a nucleus entering the field and merging "
            "on its second frame has 1 frame of history and 100 frames of life, and judging it on the "
            "former threw away real splits. A transient over-segmentation still fails, because a 1-2 "
            "frame blip has a short track either way. Lower it and mitotic figures get cut in half."
        ),
    },
    {
        "Parameter": "track_merge_split_min_own_median",
        "Value": "1.4",
        "Stage": "track",
        "Description": (
            "A merged object is split only when its volume reaches this multiple of the merged track's OWN "
            "median volume over its whole life. A chronically large nucleus that dips for one frame clears "
            "the 1.6x-baseline test the moment it returns to its usual size, because the baseline measured "
            "the dip. On the AICS61 series that shape was every reviewer-confirmed false split (0.87-1.24x "
            "their own median, against 1.57-2.68x for every confirmed split). Lower it and those return; "
            "raise it past about 1.5 and real fusions start being refused. 0 disables the guard."
        ),
    },
    {
        "Parameter": "track_merge_split_next_frame",
        "Value": "false",
        "Stage": "track",
        "Description": (
            "When the previous frame cannot divide a planned merge (its nuclei are already fused there, or "
            "were cut short by an earlier split), divide it with the NEXT frame's two nuclei instead -- only "
            "if the merged object holds at least 0.9x their usual volumes together (volume conservation) "
            "and neither is itself oversized in that frame. Needs track_merge_split. On a 600-frame mouse "
            "organoid series it split 14 of 88 merges the previous frame could not: 12 two-nucleus merges "
            "and 2 newborn sisters still fused at birth, and refused every single-nucleus case."
        ),
    },
    {
        "Parameter": "track_merge_split_backward",
        "Value": "false",
        "Stage": "track",
        "Description": (
            "When a neighbour swells by a nucleus for up to 3 frames and then divides into its own size plus that "
            "nucleus, split the swollen frames backward from the frame it comes apart in, so a newborn daughter "
            "that fused into it keeps a mask of her own. Only when the swelling begins as a nucleus beside it "
            "divides. Needs track_merge_split. On the Liberali mouse organoid (v5 fine-tune + "
            "seg_mitotic_correction) it raised the gold divisions found T13-T272 from 20/26 with 8 false to 21/26 "
            "with 7 false, held out unchanged (14/15, 8 false)."
        ),
    },
    {
        "Parameter": "track_merge_split_clean_cut",
        "Value": "false",
        "Stage": "track",
        "Description": (
            "After a merge split, give the plane pieces its cut leaves on the wrong side back to the "
            "nucleus they touch (the plane-bleed rule of seg_fix_plane_bleed, applied to the new pieces "
            "only). Needs track_merge_split; dense frames only."
        ),
    },
    {
        "Parameter": "track_write_corrected_masks",
        "Value": "false",
        "Stage": "track",
        "Description": (
            "Also write the segmentation masks AFTER the tracking corrections (bead removal, mitotic "
            "resplit, fragment merge and rejoin, merge splits), keeping segmentation label ids, to "
            "segmented/<segmentation folder>_corrected/<position>/<stem>_cp_masks.tif. The original "
            "Cellpose masks are never overwritten; point features or harmonization at the corrected "
            "folder to use them. Written only when a corrective pass runs."
        ),
    },
    {
        "Parameter": "track_mitotic_resplit",
        "Value": "false",
        "Stage": "track",
        "Description": (
            "After tracking, give a mitotic nucleus back the chromatin the segmentation handed to a "
            "touching interphase neighbour, then TRACK AGAIN. The tracks show it: a bright track loses "
            "volume while a neighbour within 15 um swells by about as much, for the few frames of the "
            "mitosis. Their masks are re-divided on the image: the neighbour is seeded by its own "
            "footprint in the frame before, the chromatin outside it goes back to the mitotic nucleus, "
            "a second separate chromatin mass becomes a new object (a daughter) and dim haze is "
            "dropped. Built on a mouse intestinal organoid H2B light-sheet series (~10 min, 2 um z "
            "steps); on in the mouse_organoid profile only. Reads the image the masks were segmented "
            "from (see track_mitotic_resplit_image_folder). Costs a second tracking pass."
        ),
    },
    {
        "Parameter": "track_lineage_override_csv",
        "Value": "",
        "Stage": "track",
        "Description": (
            "A curated object_id_to_track_id.csv (BFS's own format: scene_id, timepoint, object_id, "
            "track_id, parent_id). After tracking and the corrective passes, the tracker's assignment of "
            "detections to tracks and the track parents are replaced by it, and every output -- tracked "
            "masks, tracking_data.json, the LUT, the statistics, the GEFF -- is rebuilt from it. Every row "
            "must name a detection the run has, or the override is refused and the run's own tracking is "
            "kept; run detections it does not cover keep their run identity, renumbered above its largest "
            "track id. Blank = off."
        ),
    },
    {
        "Parameter": "track_mitotic_resplit_image_folder",
        "Value": "",
        "Stage": "track",
        "Description": (
            "Folder of the intensity volumes the masks were segmented from, for the mitotic resplit, "
            "matched to the masks by name. Blank (the usual case): track_intensity_image_folder, else "
            "the project's preprocessed folder the masks were segmented from "
            "(segmented/<P>_<method> -> preprocessed/<P>)."
        ),
    },
    {
        "Parameter": "track_fragment_max_frames",
        "Value": "5",
        "Stage": "track",
        "Description": (
            "A sub-interphase track this short or shorter is treated as an over-segmented piece. Keep it "
            "well BELOW the number of frames a real mitotic figure spans at your cadence (~9-12 frames at "
            "5 min), or real mitotic nuclei will be merged away."
        ),
    },
    {
        "Parameter": "track_fragment_max_um3",
        "Value": "600",
        "Stage": "track",
        "Description": (
            "Only tracks whose median volume is below this are eligible. Set it to the bottom of the "
            "interphase range (H2B: 600 um^3) so a whole nucleus is never treated as a piece."
        ),
    },
    {
        "Parameter": "track_fragment_union_max_um3",
        "Value": "1600",
        "Stage": "track",
        "Description": (
            "A piece is merged only when piece + parent stays below this, so a piece cannot be glued onto "
            "a nucleus that is already whole. Set just above the top of the interphase range."
        ),
    },
    {"Parameter": "seg_output_folder", "Value": "", "Stage": "segment", "Description": "Custom output folder"},
    # Features - GPU Basic
    {
        "Parameter": "feat_gpu_basic_enabled",
        "Value": "True",
        "Stage": "features",
        "Description": "Enable GPU basic measurements (fast intensity stats)",
    },
    {
        "Parameter": "feat_basic_metrics",
        "Value": "voxels,int_mean,int_std",
        "Stage": "features",
        "Description": "GPU intensity statistics to compute",
    },
    {
        "Parameter": "feat_position_metrics",
        "Value": "centroid,bbox",
        "Stage": "features",
        "Description": "Position metrics: centroid, bbox",
    },
    {"Parameter": "feat_channels", "Value": "0", "Stage": "features", "Description": "Channels to measure"},
    {"Parameter": "feat_all_timepoints", "Value": "true", "Stage": "features", "Description": "Process all timepoints"},
    {"Parameter": "feat_start_tp", "Value": "0", "Stage": "features", "Description": "Start timepoint"},
    {"Parameter": "feat_end_tp", "Value": "-1", "Stage": "features", "Description": "End timepoint (-1=all)"},
    {"Parameter": "feat_tp_step", "Value": "1", "Stage": "features", "Description": "Timepoint step interval"},
    {"Parameter": "feat_gpu_slots", "Value": "2", "Stage": "features", "Description": "Concurrent GPU slots"},
    {
        "Parameter": "label_free_models",
        "Value": "",
        "Stage": "features",
        "Description": "LF models that produced channels in this project (e.g. nuclei,cell; empty = none)",
    },
    {
        "Parameter": "feat_gpu_auto_tune",
        "Value": "True",
        "Stage": "features",
        "Description": "Auto-tune feature GPU slot count",
    },
    {
        "Parameter": "feat_input_source",
        "Value": "",
        "Stage": "features",
        "Description": "Input source directory for feature extraction",
    },
    {
        "Parameter": "track_input_source",
        "Value": "",
        "Stage": "features",
        "Description": "Batch features: tracked-directory prefix to read ({name}_tracked; empty = auto)",
    },
    {
        "Parameter": "feat_plate_metadata_csv",
        "Value": "",
        "Stage": "features",
        "Description": "Plate site table (plate_sites.csv or a filelist with Metadata_* columns); adds "
        "Metadata_Source/Batch/Plate/Well/Site to every object row (empty = off)",
    },
    {
        "Parameter": "feat_plate_annotations",
        "Value": "",
        "Stage": "features",
        "Description": "Per-well perturbation table (CSV/Parquet keyed Metadata_Plate + Metadata_Well) joined "
        "onto the plate columns; needs feat_plate_metadata_csv (empty = off)",
    },
    {
        "Parameter": "feat_plate_annotation_columns",
        "Value": "",
        "Stage": "features",
        "Description": "Comma-separated annotation columns to carry (empty = all non-key columns)",
    },
    {
        "Parameter": "feat_write_batch_metadata",
        "Value": "False",
        "Stage": "features",
        "Description": "Write features/batch_metadata.csv (plate, well, instrument, date, black reference, channel settings per scene) after the features table; reads each source file's header",
    },
    # --- embeddings (W5): bfs2.features.embeddings ---
    {
        "Parameter": "emb_enabled",
        "Value": "False",
        "Stage": "features",
        "Description": "Add self-supervised image embeddings (emb_<model>_<i> columns) to the feature table",
    },
    {
        "Parameter": "emb_model_dir",
        "Value": "models/embeddings",
        "Stage": "features",
        "Description": "Embedding model folder holding <name>/config.yaml + weights (relative = under the "
        "working directory, the project or the install; `bfs models fetch-embedding <name>` fills it)",
    },
    {
        "Parameter": "emb_models",
        "Value": "",
        "Stage": "features",
        "Description": "Comma-separated embedding models to run (empty = every model in emb_model_dir)",
    },
    {
        "Parameter": "emb_level",
        "Value": "fov",
        "Stage": "features",
        "Description": "Embedding level: fov (one vector per field of view, replicated onto its objects, plus "
        "an embeddings/*_fov_embeddings.parquet sidecar) or object (one masked crop per object, 2-D)",
    },
    {
        "Parameter": "emb_batch_size",
        "Value": "64",
        "Stage": "features",
        "Description": "Crops per embedding model forward pass",
    },
    {
        "Parameter": "emb_crop_size",
        "Value": "0",
        "Stage": "features",
        "Description": "Object-level crop size in pixels (0 = the model's own crop size)",
    },
    {
        "Parameter": "emb_channel_order",
        "Value": "",
        "Stage": "features",
        "Description": "Comma-separated channel indices fed to the model's input channels in order "
        "(empty = channels 0..n-1; DINOv2 JUMP expects DNA,ER,RNA,AGP,Mito)",
    },
    # --- end embeddings (W5) ---
    {
        "Parameter": "feat_masks_selected",
        "Value": "",
        "Stage": "features",
        "Description": "Selected mask directories (comma-separated)",
    },
    {
        "Parameter": "feat_all_channels",
        "Value": "true",
        "Stage": "features",
        "Description": "Extract features from all channels",
    },
    {
        "Parameter": "feat_selected_channels",
        "Value": "",
        "Stage": "features",
        "Description": "Selected channel names (comma-separated)",
    },
    {
        "Parameter": "feat_selected_channel_indices",
        "Value": "",
        "Stage": "features",
        "Description": "Selected channel indices (comma-separated)",
    },
    {
        "Parameter": "feat_normalize_channel",
        "Value": "True",
        "Stage": "features",
        "Description": "Normalize intensity values per channel",
    },
    {
        "Parameter": "feat_channel_prefix",
        "Value": "True",
        "Stage": "features",
        "Description": "Prefix feature names with channel name",
    },
    # Features - CellProfiler Enable Flags
    {
        "Parameter": "feat_cp_enabled",
        "Value": "False",
        "Stage": "features",
        "Description": "Enable CellProfiler measurements",
    },
    {
        "Parameter": "cp_use_gpu",
        "Value": "True",
        "Stage": "features",
        "Description": "Use GPU for CellProfiler measurements",
    },
    {
        "Parameter": "cp_enable_intensity",
        "Value": "True",
        "Stage": "features",
        "Description": "CP: Intensity statistics (mean, std, quartiles)",
    },
    {
        "Parameter": "cp_enable_sizeshape",
        "Value": "True",
        "Stage": "features",
        "Description": "CP: Size and shape morphology",
    },
    {
        "Parameter": "cp_enable_texture",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Haralick texture (GLCM) - slow",
    },
    {
        "Parameter": "cp_enable_granularity",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Granularity spectrum",
    },
    {
        "Parameter": "cp_enable_radial_distribution",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Radial intensity distribution",
    },
    {
        "Parameter": "cp_enable_radial_zernikes",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Radial Zernike descriptors",
    },
    {
        "Parameter": "cp_enable_zernike",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Zernike shape moments",
    },
    {
        "Parameter": "cp_enable_ferret",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Feret diameter (caliper)",
    },
    {
        "Parameter": "cp_enable_neighbors",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Neighbor relationships (touching)",
    },
    {
        "Parameter": "feat_shape_basic",
        "Value": "",
        "Stage": "features",
        "Description": "Basic shape metrics to compute (empty = none; non-empty auto-enables CellProfiler sizeshape)",
    },
    {
        "Parameter": "feat_shape_advanced",
        "Value": "",
        "Stage": "features",
        "Description": "Advanced shape metrics to compute",
    },
    {
        "Parameter": "feat_percentiles",
        "Value": "",
        "Stage": "features",
        "Description": "Intensity percentiles to compute (empty = none; non-empty auto-enables CellProfiler intensity)",
    },
    {
        "Parameter": "feat_cp_areashape",
        "Value": "",
        "Stage": "features",
        "Description": "CellProfiler AreaShape metrics to compute",
    },
    {
        "Parameter": "feat_cp_intensity",
        "Value": "",
        "Stage": "features",
        "Description": "CellProfiler Intensity metrics to compute",
    },
    {
        "Parameter": "feat_cp_texture",
        "Value": "",
        "Stage": "features",
        "Description": "CellProfiler Texture metrics to compute (empty = none)",
    },
    {
        "Parameter": "feat_cp_neighbors",
        "Value": "",
        "Stage": "features",
        "Description": "CellProfiler Neighbors metrics to compute (empty = none)",
    },
    {
        "Parameter": "feat_neighbors",
        "Value": "False",
        "Stage": "features",
        "Description": "Compute request-level neighbor metrics",
    },
    {
        "Parameter": "feat_n_neighbors",
        "Value": "5",
        "Stage": "features",
        "Description": "Neighbor metrics: number of nearest neighbors",
    },
    {
        "Parameter": "feat_n_rings",
        "Value": "5",
        "Stage": "features",
        "Description": "Radial metrics: number of concentric rings",
    },
    {
        "Parameter": "feat_radial",
        "Value": "False",
        "Stage": "features",
        "Description": "Compute radial distribution metrics",
    },
    {
        "Parameter": "cp_granularity_image_sample",
        "Value": "0.25",
        "Stage": "features",
        "Description": "CellProfiler granularity: image subsampling fraction",
    },
    {
        "Parameter": "cp_radial_max_radius",
        "Value": "100",
        "Stage": "features",
        "Description": "CellProfiler radial metrics: max radius in pixels",
    },
    {
        "Parameter": "cp_timing_logs",
        "Value": "True",
        "Stage": "features",
        "Description": "Log per-metric CellProfiler timing",
    },
    {
        "Parameter": "cp_enable_overlap",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Object overlap metrics",
    },
    {
        "Parameter": "cp_enable_pearson",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Pearson correlation (colocalization)",
    },
    {
        "Parameter": "cp_enable_manders",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Manders coefficients (colocalization)",
    },
    {
        "Parameter": "cp_enable_costes",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Costes correlation (colocalization)",
    },
    {
        "Parameter": "cp_enable_rwc",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Rank-weighted colocalization",
    },
    {
        "Parameter": "cp_enable_coloc_overlap",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Overlap coefficient and K1/K2 (colocalization)",
    },
    # Features - CellProfiler Parameters
    {"Parameter": "cp_texture_scales", "Value": "3", "Stage": "features", "Description": "CP: Texture distance scales"},
    {
        "Parameter": "cp_texture_gray_levels",
        "Value": "256",
        "Stage": "features",
        "Description": "CP: Texture gray level quantization",
    },
    {
        "Parameter": "cp_granularity_subsample",
        "Value": "0.25",
        "Stage": "features",
        "Description": "CP: Granularity subsampling factor",
    },
    {
        "Parameter": "cp_granularity_element_size",
        "Value": "10",
        "Stage": "features",
        "Description": "CP: Granularity structuring element size",
    },
    {
        "Parameter": "cp_granularity_spectrum_length",
        "Value": "16",
        "Stage": "features",
        "Description": "CP: Granularity spectrum bins",
    },
    {
        "Parameter": "cp_zernike_degree",
        "Value": "9",
        "Stage": "features",
        "Description": "CP: Maximum Zernike polynomial degree",
    },
    {
        "Parameter": "cp_zernike_3d_mode",
        "Value": "projections",
        "Stage": "features",
        "Description": "CP: 3D Zernike mode (projections or full3d)",
    },
    {"Parameter": "cp_radial_bin_count", "Value": "4", "Stage": "features", "Description": "CP: Number of radial bins"},
    {
        "Parameter": "cp_radial_scaled",
        "Value": "True",
        "Stage": "features",
        "Description": "CP: Scale radial bins to object size",
    },
    {
        "Parameter": "cp_sizeshape_advanced",
        "Value": "True",
        "Stage": "features",
        "Description": "CP: Calculate advanced moments (Hu)",
    },
    {
        "Parameter": "cp_sizeshape_new_features",
        "Value": "True",
        "Stage": "features",
        "Description": "CP: Include features not in CellProfiler 4",
    },
    {
        "Parameter": "cp_enable_sizeshape_moments",
        "Value": "False",
        "Stage": "features",
        "Description": "CP: Emit 3D moment/inertia features (matches CPU schema; ~3x sizeshape cost)",
    },
    {
        "Parameter": "cp_coloc_threshold",
        "Value": "15",
        "Stage": "features",
        "Description": "CP: Colocalization threshold percentile",
    },
    # Features - Neighbor Configuration
    {
        "Parameter": "cp_neighbor_mask",
        "Value": "Same as primary",
        "Stage": "features",
        "Description": "Mask for neighbor detection",
    },
    {
        "Parameter": "cp_neighbor_distance_method",
        "Value": "Adjacent (touching)",
        "Stage": "features",
        "Description": "Neighbor detection method",
    },
    {
        "Parameter": "cp_neighbor_expand_distance",
        "Value": "5",
        "Stage": "features",
        "Description": "Neighbor expansion distance (pixels)",
    },
    {
        "Parameter": "cp_neighbor_mask_path",
        "Value": "",
        "Stage": "features",
        "Description": "Relative path to neighbor detection mask directory",
    },
    {
        "Parameter": "cp_neighbor_mask_pattern",
        "Value": "",
        "Stage": "features",
        "Description": "Glob pattern for neighbor mask files",
    },
    # Features - Output Settings
    {
        "Parameter": "feat_compartment_encoding",
        "Value": "Column prefix (nuclei_Area, cyto_Area)",
        "Stage": "features",
        "Description": "Multi-compartment column encoding",
    },
    {
        "Parameter": "feature_output_format",
        "Value": "parquet",
        "Stage": "features",
        "Description": "Output format: parquet, csv, hdf5",
    },
    {
        "Parameter": "feat_output_add_timestamp",
        "Value": "False",
        "Stage": "features",
        "Description": "Add timestamp to output filename",
    },
    {
        "Parameter": "feat_csv_compression",
        "Value": "none",
        "Stage": "features",
        "Description": "CSV output compression: none, gzip, bz2",
    },
    {
        "Parameter": "feat_skip_if_exists",
        "Value": "false",
        "Stage": "features",
        "Description": "Skip feature extraction if output already exists",
    },
    {
        "Parameter": "feat_masks_count",
        "Value": "0",
        "Stage": "features",
        "Description": "Number of configured mask sets (see feat_mask_sets)",
    },
    {
        "Parameter": "feat_mask_sets",
        "Value": "",
        "Stage": "features",
        "Description": 'JSON blob of mask sets: [{"dir":..., "pattern":..., "label":...}, ...]',
    },
    {"Parameter": "feat_split_tp", "Value": "False", "Stage": "features", "Description": "Split output by timepoint"},
    {"Parameter": "feat_split_scene", "Value": "False", "Stage": "features", "Description": "Split output by scene"},
    {"Parameter": "feat_include_meta", "Value": "True", "Stage": "features", "Description": "Include metadata columns"},
    {
        "Parameter": "feat_physical_units",
        "Value": "True",
        "Stage": "features",
        "Description": "Convert to physical units (um)",
    },
    # Features - Performance
    {"Parameter": "feature_use_gpu", "Value": "True", "Stage": "features", "Description": "Use GPU acceleration"},
    {
        "Parameter": "feat_gpu_device",
        "Value": "auto",
        "Stage": "features",
        "Description": "GPU device IDs (comma-separated, or 'auto' for all)",
    },
    {"Parameter": "feat_gpu_batch", "Value": "10000", "Stage": "features", "Description": "Objects per GPU batch"},
    {
        "Parameter": "feat_clear_cache",
        "Value": "True",
        "Stage": "features",
        "Description": "Clear GPU cache per timepoint",
    },
    {"Parameter": "feat_io_workers", "Value": "4", "Stage": "features", "Description": "I/O workers"},
    {"Parameter": "feat_compute_workers", "Value": "8", "Stage": "features", "Description": "Compute workers"},
    {"Parameter": "feat_prefetch", "Value": "16", "Stage": "features", "Description": "Prefetch queue size"},
    {
        "Parameter": "feat_chunk_size",
        "Value": "4",
        "Stage": "features",
        "Description": "Timepoints per feature-extraction chunk",
    },
    {
        "Parameter": "feat_memory_limit",
        "Value": "32",
        "Stage": "features",
        "Description": "Feature-extraction memory budget in GB",
    },
    # Tracking - Core Settings
    {
        "Parameter": "track_profile",
        "Value": "auto",
        "Stage": "track",
        "Description": (
            "Tracking profile for this dataset. auto: when tracking is set up for a run, detect it from "
            "the acquisition -- Zeiss Lattice Lightsheet data (CZI Microscope 'Lattice Lightsheet' / "
            "AcquisitionMode 'LatticeLightsheet', also carried into stitched OME-TIFFs) or "
            "dataset_modality=lattice_lightsheet gets the 'lattice' profile, the Figure 5 lattice "
            "settings, written into every tracking setting still at its default; a setting you changed "
            "is kept. Anything else is left on the defaults. Once applied this row holds the profile "
            "name and the CSV is used as written. none: never apply a profile automatically (turning "
            "the profile off on the Track page also restores the defaults it replaced)."
        ),
    },
    {
        "Parameter": "track_method",
        "Value": "overlap",
        "Stage": "track",
        "Description": (
            "Frame-linking method. overlap (Hungarian assignment on an overlap + distance cost) is the only "
            "one implemented; hungarian and hybrid are older names for it and run the same matcher"
        ),
    },
    {
        "Parameter": "track_search_radius",
        "Value": "auto",
        "Stage": "track",
        "Description": "Search radius (auto or pixels)",
    },
    {
        "Parameter": "track_search_radius_um",
        "Value": "25.0",
        "Stage": "track",
        "Description": "Search radius in micrometers (physical units)",
    },
    {
        "Parameter": "track_physical_units",
        "Value": "False",
        "Stage": "track",
        "Description": "Use physical units (µm) instead of pixels",
    },
    {"Parameter": "track_masks_folder", "Value": "", "Stage": "track", "Description": "Input mask folder for tracking"},
    {
        "Parameter": "track_mask_channel_index",
        "Value": "",
        "Stage": "track",
        "Description": "Channel index filter for selected tracking mask source",
    },
    {
        "Parameter": "track_mitosis_detection",
        "Value": "True",
        "Stage": "track",
        "Description": "Enable mitosis detection (read by the tune-tracking sweep harness)",
    },
    {"Parameter": "track_gap_closing", "Value": "True", "Stage": "track", "Description": "Enable gap closing"},
    {"Parameter": "track_max_gap", "Value": "3", "Stage": "track", "Description": "Maximum gap length"},
    {"Parameter": "track_gap_frames", "Value": "2", "Stage": "track", "Description": "Max frames to skip when linking"},
    {"Parameter": "track_anisotropy", "Value": "True", "Stage": "track", "Description": "Enable anisotropy correction"},
    # Tracking - Cost Weights (live params used by orchestrator)
    {
        "Parameter": "track_size_weight",
        "Value": "0.3",
        "Stage": "track",
        "Description": "Weight for size similarity in cost function",
    },
    {
        "Parameter": "track_motion_weight",
        "Value": "0.0",
        "Stage": "track",
        "Description": "Weight for motion prediction in cost function",
    },
    {"Parameter": "track_global_window", "Value": "6", "Stage": "track", "Description": "Global tracking window size"},
    {
        "Parameter": "track_max_jump_factor",
        "Value": "1.5",
        "Stage": "track",
        "Description": "Max jump multiplier for search radius",
    },
    {
        "Parameter": "track_max_z_step",
        "Value": "5.0",
        "Stage": "track",
        "Description": "Max Z movement per frame (µm). Converted to voxels using voxel_z_um; the gate adds one z-slice for centroid quantisation.",
    },
    {
        "Parameter": "track_dist_weight_in_cost",
        "Value": "0.10",
        "Stage": "track",
        "Description": "Distance weight in cost function",
    },
    {
        "Parameter": "track_min_overlap_fraction",
        "Value": "0.03",
        "Stage": "track",
        "Description": "Minimum overlap fraction for linking",
    },
    {
        "Parameter": "track_split_on_outlier_step",
        "Value": "True",
        "Stage": "track",
        "Description": "Split tracks on outlier steps",
    },
    {
        "Parameter": "track_outlier_k_sigma",
        "Value": "3.0",
        "Stage": "track",
        "Description": "Outlier detection threshold (sigma)",
    },
    # Tracking - Phenotype-Based Track Splitting
    {
        "Parameter": "phenotype_split",
        "Value": "False",
        "Stage": "track",
        "Description": "Enable phenotype-based track splitting using classifier predictions",
    },
    {
        "Parameter": "phenotype_split_predictions",
        "Value": "",
        "Stage": "track",
        "Description": "Path to predictions CSV (auto-detected from classify stage if empty)",
    },
    {
        "Parameter": "phenotype_split_transitions",
        "Value": "",
        "Stage": "track",
        "Description": "Phenotype transitions that trigger splits (e.g. mitotic:interphase)",
    },
    {
        "Parameter": "phenotype_split_confidence",
        "Value": "0.5",
        "Stage": "track",
        "Description": "Minimum prediction confidence for phenotype splitting",
    },
    # Tracking - Division & Merge
    {
        "Parameter": "track_allow_division",
        "Value": "True",
        "Stage": "track",
        "Description": "Enable tracking of dividing cells",
    },
    {
        "Parameter": "track_mitosis_cost_threshold",
        "Value": "0.7",
        "Stage": "track",
        "Description": "Mitosis: both parent→daughter link costs must be below this to call a division (lower = stricter)",
    },
    {
        "Parameter": "track_daughter_max_distance_factor",
        "Value": "2.0",
        "Stage": "track",
        "Description": "Mitosis: max daughter-from-parent distance as a factor of the base link distance; used only with track_global_window 0 (the sliding-window tracker runs no volume mitosis detection)",
    },
    {
        "Parameter": "track_daughter_volume_ratio_max",
        "Value": "3.0",
        "Stage": "track",
        "Description": "Mitosis: max allowed volume ratio between the two daughters; used only with track_global_window 0 (the sliding-window tracker runs no volume mitosis detection)",
    },
    {
        "Parameter": "track_mitosis_volume_percentile",
        "Value": "25.0",
        "Stage": "track",
        "Description": "Mitosis: percentile of a track's volumes defining its normal pre-division volume; used only with track_global_window 0 (the sliding-window tracker runs no volume mitosis detection)",
    },
    {
        "Parameter": "track_min_track_length_for_mitosis",
        "Value": "3",
        "Stage": "track",
        "Description": "Mitosis: a parent must persist at least this many frames before it may divide; used only with track_global_window 0 (the sliding-window tracker runs no volume mitosis detection)",
    },
    {
        "Parameter": "track_mitosis_phenotype_validation",
        "Value": "False",
        "Stage": "track",
        "Description": "Mitosis: use the classifier phenotype (metaphase/anaphase) as an orthogonal check to recover under-segmented daughters / reject volume-only false divisions (reuses phenotype_split_predictions)",
    },
    # Tracking - Track Filtering
    {
        "Parameter": "track_min_length",
        "Value": "1",
        "Stage": "track",
        "Description": "Minimum track length (frames); 1=disabled",
    },
    {
        "Parameter": "track_max_length",
        "Value": "0",
        "Stage": "track",
        "Description": "Maximum track length (0=unlimited)",
    },
    {
        "Parameter": "track_min_displacement",
        "Value": "0.0",
        "Stage": "track",
        "Description": "Minimum total displacement (pixels)",
    },
    {
        "Parameter": "track_max_displacement",
        "Value": "0.0",
        "Stage": "track",
        "Description": "Maximum total displacement (0=unlimited)",
    },
    {
        "Parameter": "track_min_volume_um3",
        "Value": "0.0",
        "Stage": "track",
        "Description": "Drop nuclei below this volume (µm³) at extraction; 0=no filter",
    },
    {
        "Parameter": "track_start_before",
        "Value": "0",
        "Stage": "track",
        "Description": "Must start before this frame (0=disabled)",
    },
    {
        "Parameter": "track_end_after",
        "Value": "0",
        "Stage": "track",
        "Description": "Must end after this frame (0=disabled)",
    },
    {
        "Parameter": "track_max_gap_frac",
        "Value": "1.0",
        "Stage": "track",
        "Description": "Max fraction of track that can be gaps",
    },
    {
        "Parameter": "track_remove_edge",
        "Value": "False",
        "Stage": "track",
        "Description": "Remove tracks touching image edges",
    },
    {
        "Parameter": "track_remove_incomplete",
        "Value": "False",
        "Stage": "track",
        "Description": "Remove tracks not spanning full series",
    },
    {
        "Parameter": "track_remove_div_artifacts",
        "Value": "False",
        "Stage": "track",
        "Description": "Remove short daughter tracks",
    },
    # Tracking - Performance
    {"Parameter": "track_use_gpu", "Value": "True", "Stage": "track", "Description": "GPU acceleration for tracking"},
    {"Parameter": "track_gpu_device", "Value": "auto", "Stage": "track", "Description": "GPU device ID"},
    {
        "Parameter": "track_gpu_devices",
        "Value": "auto",
        "Stage": "track",
        "Description": "GPU device IDs (comma-separated, or 'auto' for all)",
    },
    {
        "Parameter": "track_gpu_slots_per_device",
        "Value": "1",
        "Stage": "track",
        "Description": "Max concurrent tracking tasks per GPU",
    },
    {
        "Parameter": "track_gpu_auto_tune",
        "Value": "True",
        "Stage": "track",
        "Description": "Auto-tune tracking GPU slots",
    },
    {"Parameter": "track_workers", "Value": "8", "Stage": "track", "Description": "Worker threads for tracking"},
    {
        "Parameter": "track_min_division_separation",
        "Value": "5",
        "Stage": "track",
        "Description": "Minimum frames between successive divisions of one track",
    },
    {
        "Parameter": "track_output_folder",
        "Value": "",
        "Stage": "track",
        "Description": "Explicit tracking output folder override (empty = auto)",
    },
    {
        "Parameter": "track_output_format",
        "Value": "csv",
        "Stage": "track",
        "Description": "Output format: parquet, csv, hdf5",
    },
    {
        "Parameter": "track_skip_existing",
        "Value": "False",
        "Stage": "track",
        "Description": "Skip if tracking output exists",
    },
    {"Parameter": "track_debug", "Value": "False", "Stage": "track", "Description": "Debug mode for tracking"},
    {
        "Parameter": "track_ooc",
        "Value": "False",
        "Stage": "track",
        "Description": (
            "Out-of-core tracking for frames too large for memory: each frame is read a z-slab at a time "
            "together with the frame before it, and the tracker keeps only per-object tables (sizes, "
            "centroids, overlaps between consecutive frames), so memory follows the number of objects "
            "rather than the number of voxels. Tracks, lineage and tracked masks are the same as without it. "
            "The corrective second passes (bead filter, fragment correction, rejoin, merge split) work on "
            "each object's bounding box, read from the file on demand."
        ),
    },
    {
        "Parameter": "track_ooc_ram_gb",
        "Value": "8.0",
        "Stage": "track",
        "Description": "Host memory (GB) for the z-slabs an out-of-core tracking pass holds at once (track_ooc).",
    },
    {
        "Parameter": "track_dump_diagnostics",
        "Value": "False",
        "Stage": "track",
        "Description": "Write per-link track_link_diagnostics.parquet (cost matrix + chosen links) for the lineage-QC export; no effect on tracking results",
    },
    {
        "Parameter": "track_compact_ids",
        "Value": "",
        "Stage": "track",
        "Description": (
            "Renumber tracks to a contiguous 1..N after every deletion (mitosis rewiring, "
            "fragment correction, continuation merge, quality filters). Without it the tracked "
            "masks carry a sparse label space -- one real series produced 388 tracks numbered "
            "1..565 with 177 holes. Off by default because it shifts the label space, which "
            "would invalidate annotations saved against an earlier run."
        ),
    },
    {
        "Parameter": "track_merge_continuations",
        "Value": "False",
        "Stage": "track",
        "Description": "Post-tracking cleanup: merge single-child continuation-relabel tracks (fragmentation) into one track. Only clean relabels merge; ratio~0.5 half-divisions are left alone",
    },
    {
        "Parameter": "track_continuation_max_gap",
        "Value": "2",
        "Stage": "track",
        "Description": "Continuation merge: max frame gap between parent end and child start",
    },
    {
        "Parameter": "track_continuation_ratio_lo",
        "Value": "0.7",
        "Stage": "track",
        "Description": "Continuation merge: min child/parent volume ratio to treat a single-child link as a relabel",
    },
    {
        "Parameter": "track_continuation_ratio_hi",
        "Value": "1.4",
        "Stage": "track",
        "Description": "Continuation merge: max child/parent volume ratio to treat a single-child link as a relabel",
    },
    {
        "Parameter": "track_continuation_max_dist_um",
        "Value": "15.0",
        "Stage": "track",
        "Description": "Continuation merge: max parent-child centroid distance (micrometers) to merge",
    },
    {
        "Parameter": "track_division_recovery",
        "Value": "False",
        "Stage": "track",
        "Description": (
            "Post-tracking division recovery: link a parent track that simply ENDS to the two "
            "brand-new unparented tracks that are its daughters. The per-frame detectors need the "
            "parent to survive the division, so this topology is invisible to them; 19 of 92 "
            "divisions were missed this way on a validated series. Writes lineage links only -- no "
            "track is created, deleted or renumbered"
        ),
    },
    {
        "Parameter": "track_division_recovery_max_dist_um",
        "Value": "11.0",
        "Stage": "track",
        "Description": (
            "Division recovery: max daughter-from-parent centroid distance (micrometers); measured "
            "range on confirmed divisions was 6.9-9.9"
        ),
    },
    {
        "Parameter": "track_division_recovery_conservation_lo",
        "Value": "0.6",
        "Stage": "track",
        "Description": (
            "Division recovery: min combined daughter volume as a fraction of the parent; material "
            "does not vanish across one frame (measured 0.62-1.10)"
        ),
    },
    {
        "Parameter": "track_division_recovery_conservation_hi",
        "Value": "1.25",
        "Stage": "track",
        "Description": "Division recovery: max combined daughter volume as a fraction of the parent",
    },
    {
        "Parameter": "track_division_recovery_ratio_max",
        "Value": "1.5",
        "Stage": "track",
        "Description": (
            "Division recovery: max volume ratio between the two daughters; sister nuclei are "
            "near-equal (measured 1.00-1.35)"
        ),
    },
    {
        "Parameter": "track_division_birth_order",
        "Value": "False",
        "Stage": "track",
        "Description": (
            "Mitosis cleanup: a mother left with more than two daughters first loses the ones born "
            "while she was still alive (she did not divide into them), instead of keeping the two "
            "longest, which can keep one daughter from each of two events and break the real division"
        ),
    },
    {
        "Parameter": "track_sister_refusion_max_frames",
        "Value": "1",
        "Stage": "track",
        "Description": (
            "Mitosis cleanup: a daughter of up to this many frames whose mask then fuses into its own "
            "sister was half of a mother cut in two by segmentation, so the division is removed. 1 "
            "tests one-frame daughters only; the Liberali mouse organoid's 8:1 sampling needs 10"
        ),
    },
    {
        "Parameter": "track_reclaim_stolen_daughters",
        "Value": "False",
        "Stage": "track",
        "Description": (
            "Mitosis repair: when a neighbour that kept its own size took a dividing mother's second "
            "daughter, give the daughter back, so the mother divides and no daughter keeps her id"
        ),
    },
    {
        "Parameter": "track_reclaim_lag_frames",
        "Value": "0",
        "Stage": "track",
        "Description": (
            "Mitosis repair: frames the true mother's volume drop may sit off a stolen daughter's "
            "birth, with volumes read as 3-frame medians (a daughter fused into a neighbour for a "
            "frame). 0 tests the birth frame only; the Liberali mouse organoid needs 1"
        ),
    },
    {
        "Parameter": "track_merge_hidden_max_frames",
        "Value": "2",
        "Stage": "track",
        "Description": (
            "Merge-hidden rejoin: a nucleus the segmentation fused into a neighbour for up to this many "
            "frames gets its own track back when it re-emerges. The Liberali mouse organoid needs 10"
        ),
    },
    {
        "Parameter": "track_merge_hidden_newborn_daughters",
        "Value": "False",
        "Stage": "track",
        "Description": (
            "Merge-hidden rejoin: also give a newborn daughter that fused into a neighbour her own track "
            "back when the neighbour comes apart, so her mother's division is kept"
        ),
    },
    # Tracking - I/O and Output
    {
        "Parameter": "track_save_tracked_masks",
        "Value": "True",
        "Stage": "track",
        "Description": "Write per-timepoint *_tracked.tif label masks (default True; set False for fast param-tuning when only the lineage/geff is needed)",
    },
    {
        "Parameter": "track_save_merged_masks",
        "Value": "False",
        "Stage": "track",
        "Description": "Write a subfolder of TIFF masks containing only nuclei flagged as merged (for napari inspection)",
    },
    {
        "Parameter": "track_save_mitosis_masks",
        "Value": "False",
        "Stage": "track",
        "Description": "Write a subfolder of TIFF masks containing mitotic parent/daughter nuclei (for napari inspection)",
    },
    {
        "Parameter": "track_export_geff",
        "Value": "True",
        "Stage": "track",
        "Description": "Export the tracking lineage graph as a geff (Graph Exchange File Format) Zarr store (tracking_graph.geff)",
    },
    {
        "Parameter": "post_filter",
        "Value": "False",
        "Stage": "track",
        "Description": "Enable trajectory post-filtering after tracking",
    },
    {
        "Parameter": "post_filter_batch_size",
        "Value": "1000",
        "Stage": "track",
        "Description": "Post-filter: tracks per processing batch",
    },
    {
        "Parameter": "post_filter_min_track_len",
        "Value": "10",
        "Stage": "track",
        "Description": "Post-filter: min length for tracks starting after the early-timepoint threshold",
    },
    {
        "Parameter": "post_filter_early_tp",
        "Value": "10",
        "Stage": "track",
        "Description": "Post-filter: timepoint threshold separating early from late track starts",
    },
    {
        "Parameter": "post_filter_max_dpf",
        "Value": "50.0",
        "Stage": "track",
        "Description": "Post-filter: max displacement per frame",
    },
    {
        "Parameter": "post_filter_max_total",
        "Value": "300.0",
        "Stage": "track",
        "Description": "Post-filter: max total displacement",
    },
    {
        "Parameter": "post_filter_max_area_cv",
        "Value": "0.5",
        "Stage": "track",
        "Description": "Post-filter: max area coefficient of variation",
    },
    {
        "Parameter": "post_filter_max_disp_cv",
        "Value": "1.0",
        "Stage": "track",
        "Description": "Post-filter: max displacement coefficient of variation",
    },
    # Classification - Core Settings
    {
        "Parameter": "cls_model_type",
        "Value": "random_forest",
        "Stage": "classification",
        "Description": "Classifier model type",
    },
    {
        "Parameter": "classify_use_gpu",
        "Value": "True",
        "Stage": "classification",
        "Description": "Use GPU acceleration for classifier training and inference",
    },
    {"Parameter": "cls_cv_folds", "Value": "5", "Stage": "classification", "Description": "Cross-validation folds"},
    {
        "Parameter": "cls_normalize",
        "Value": "standard",
        "Stage": "classification",
        "Description": "Feature normalization: standard, minmax, none",
    },
    {
        "Parameter": "cls_custom_classes",
        "Value": "",
        "Stage": "classification",
        "Description": "Custom class labels (comma-separated)",
    },
    {
        "Parameter": "cls_use_top_features",
        "Value": "False",
        "Stage": "classification",
        "Description": "Use top features only",
    },
    {
        "Parameter": "cls_n_top_features",
        "Value": "50",
        "Stage": "classification",
        "Description": "Number of top features to use",
    },
    {
        "Parameter": "cls_pool_project_roots",
        "Value": "",
        "Stage": "classification",
        "Description": "Project roots pooled for multi-project classifier training (semicolon-separated)",
    },
    {
        "Parameter": "cls_pool_search_dir",
        "Value": "",
        "Stage": "classification",
        "Description": "Folder scanned for poolable BFS projects (defaults to the parent of the project root)",
    },
    {
        "Parameter": "cls_min_confidence",
        "Value": "0.5",
        "Stage": "classification",
        "Description": "Minimum classification confidence",
    },
    {
        "Parameter": "cls_feature_families",
        "Value": "",
        "Stage": "classification",
        "Description": "Feature families a classifier trains on, comma-separated union of gpu, cp, emb, "
        "emb:<model> (empty = every feature column)",
    },
    # Classification - classifier benchmark (bfs classifier-benchmark from the Classify page)
    {
        "Parameter": "cls_bench_feature_sets",
        "Value": "gpu+cp,gpu,cp",
        "Stage": "classification",
        "Description": "Comma-separated feature sets to benchmark on identical scene-grouped folds: gpu, cp, "
        "emb, emb:<model>, gold, all, or a+b unions",
    },
    {
        "Parameter": "cls_bench_extra_tables",
        "Value": "",
        "Stage": "classification",
        "Description": "Comma- or semicolon-separated tables keyed (scene_id, timepoint, object_id) joined onto "
        "the feature table before benchmarking, e.g. embedding parquets",
    },
    {
        "Parameter": "cls_bench_gold_model",
        "Value": "",
        "Stage": "classification",
        "Description": "Classifier pickle supplying the 'gold' feature set and the primary model's "
        "hyperparameters (empty = none)",
    },
    {
        "Parameter": "cls_bench_model_type",
        "Value": "random_forest",
        "Stage": "classification",
        "Description": "Primary model scored for every feature set, next to the linear probe and kNN",
    },
    {"Parameter": "cls_bench_folds", "Value": "5", "Stage": "classification", "Description": "Benchmark folds"},
    {
        "Parameter": "cls_bench_repeats",
        "Value": "5",
        "Stage": "classification",
        "Description": "Benchmark repeats (folds are redrawn per repeat with seed + repeat)",
    },
    {"Parameter": "cls_bench_seed", "Value": "0", "Stage": "classification", "Description": "Benchmark seed"},
    {
        "Parameter": "cls_bench_merge_classes",
        "Value": "",
        "Stage": "classification",
        "Description": "Benchmark class merging: empty = none, 'default' = interphase/mitotic/apoptotic, or "
        "'class=coarse,...'",
    },
    {
        "Parameter": "cls_bench_output_dir",
        "Value": "reports/classifier_benchmark",
        "Stage": "classification",
        "Description": "Benchmark output folder (relative = under the project root)",
    },
    # Visualization - Napari Viewer
    {"Parameter": "viz_colormap", "Value": "gray", "Stage": "visualization", "Description": "Image colormap"},
    {
        "Parameter": "viz_selected_annotation_file",
        "Value": "",
        "Stage": "visualization",
        "Description": "Annotation file selected in the data viewer (empty = latest)",
    },
    {
        "Parameter": "dist_features",
        "Value": "",
        "Stage": "visualization",
        "Description": "Feature-distribution figure: features to plot (empty = auto)",
    },
    {
        "Parameter": "track_metrics",
        "Value": "track_length,velocity",
        "Stage": "visualization",
        "Description": "Track-statistics figure: metrics to plot",
    },
    {
        "Parameter": "viz_auto_contrast",
        "Value": "True",
        "Stage": "visualization",
        "Description": "Auto contrast adjustment",
    },
    {"Parameter": "viz_3d", "Value": "False", "Stage": "visualization", "Description": "Enable 3D rendering mode"},
    {"Parameter": "viz_label_colormap", "Value": "default", "Stage": "visualization", "Description": "Labels colormap"},
    {"Parameter": "viz_tracks_display", "Value": "both", "Stage": "visualization", "Description": "Track display mode"},
    {
        "Parameter": "viz_outlines",
        "Value": "False",
        "Stage": "visualization",
        "Description": "Show label outlines only",
    },
    {
        "Parameter": "viz_image_sources",
        "Value": "",
        "Stage": "visualization",
        "Description": "Comma-separated napari image source picks",
    },
    {
        "Parameter": "viz_mask_sources",
        "Value": "",
        "Stage": "visualization",
        "Description": "Comma-separated napari mask source picks",
    },
    {
        "Parameter": "viz_data_source",
        "Value": "Local TIFs",
        "Stage": "visualization",
        "Description": "Napari data source: Local TIFs, OME-Zarr (Postprocessed), Network OME-Zarr Path",
    },
    {
        "Parameter": "viz_network_zarr_root",
        "Value": "",
        "Stage": "visualization",
        "Description": "Network ZarrOut root path for Network OME-Zarr data source",
    },
    {
        "Parameter": "viz_network_image_sources",
        "Value": "",
        "Stage": "visualization",
        "Description": "Comma-separated network napari image source picks",
    },
    {
        "Parameter": "viz_network_mask_sources",
        "Value": "",
        "Stage": "visualization",
        "Description": "Comma-separated network napari mask source picks",
    },
    {
        "Parameter": "viz_enable_annotations",
        "Value": "False",
        "Stage": "visualization",
        "Description": "Enable annotation mode in the napari launch",
    },
    {
        "Parameter": "viz_template_source",
        "Value": "Mitotic Stages (Default)",
        "Stage": "visualization",
        "Description": "Annotation template source for napari",
    },
    {
        "Parameter": "viz_template_name",
        "Value": "custom_annotation_template",
        "Stage": "visualization",
        "Description": "Custom annotation template name",
    },
    {
        "Parameter": "viz_template_format",
        "Value": "JSON",
        "Stage": "visualization",
        "Description": "Annotation template save format: JSON, CSV",
    },
    {
        "Parameter": "viz_annotation_save_name",
        "Value": "annotations",
        "Stage": "visualization",
        "Description": "Annotation output file name",
    },
    {
        "Parameter": "viz_ann_add_timestamp",
        "Value": "True",
        "Stage": "visualization",
        "Description": "Add timestamp to annotation output file",
    },
    {
        "Parameter": "viz_custom_classes",
        "Value": "",
        "Stage": "visualization",
        "Description": "Comma-separated custom annotation class labels",
    },
    {
        "Parameter": "viz_export_name",
        "Value": "training_annotations",
        "Stage": "visualization",
        "Description": "Annotation training-export file name",
    },
    {
        "Parameter": "viz_export_format",
        "Value": "CSV",
        "Stage": "visualization",
        "Description": "Annotation training-export format: CSV, JSON",
    },
    {
        "Parameter": "viz_export_add_timestamp",
        "Value": "True",
        "Stage": "visualization",
        "Description": "Add timestamp to annotation training-export file",
    },
    # Visualization - Quick Preview
    {"Parameter": "preview_source", "Value": "", "Stage": "visualization", "Description": "Preview data source"},
    {"Parameter": "preview_z", "Value": "50", "Stage": "visualization", "Description": "Preview Z slice"},
    {"Parameter": "preview_channel", "Value": "0", "Stage": "visualization", "Description": "Preview channel"},
    {"Parameter": "preview_timepoint", "Value": "0", "Stage": "visualization", "Description": "Preview timepoint"},
    {"Parameter": "preview_colorbar", "Value": "True", "Stage": "visualization", "Description": "Show colorbar"},
    {"Parameter": "preview_log", "Value": "False", "Stage": "visualization", "Description": "Log scale display"},
    # Visualization - Export
    {"Parameter": "export_type", "Value": "Max Projection", "Stage": "visualization", "Description": "Export type"},
    {"Parameter": "export_format", "Value": "PNG", "Stage": "visualization", "Description": "Export format"},
    {"Parameter": "export_scale", "Value": "1x", "Stage": "visualization", "Description": "Export scale factor"},
    {"Parameter": "export_scalebar", "Value": "True", "Stage": "visualization", "Description": "Add scale bar"},
    {"Parameter": "export_timestamp", "Value": "False", "Stage": "visualization", "Description": "Add timestamp"},
    {"Parameter": "export_path", "Value": "", "Stage": "visualization", "Description": "Export directory"},
    {"Parameter": "export_name", "Value": "", "Stage": "visualization", "Description": "Export file name"},
    # Visualization - Figures
    {
        "Parameter": "figure_type",
        "Value": "Cell Count Over Time",
        "Stage": "visualization",
        "Description": "Figure type",
    },
    {"Parameter": "fig_width", "Value": "8.0", "Stage": "visualization", "Description": "Figure width (inches)"},
    {"Parameter": "fig_height", "Value": "6.0", "Stage": "visualization", "Description": "Figure height (inches)"},
    {"Parameter": "fig_dpi", "Value": "300", "Stage": "visualization", "Description": "Figure DPI"},
    {"Parameter": "fig_style", "Value": "default", "Stage": "visualization", "Description": "Figure style"},
    {"Parameter": "fig_fontsize", "Value": "12", "Stage": "visualization", "Description": "Figure font size"},
    # Visualization - Export Options
    {"Parameter": "proj_type", "Value": "max", "Stage": "visualization", "Description": "Projection type"},
    {"Parameter": "proj_z_range", "Value": "", "Stage": "visualization", "Description": "Z range for projection"},
    {"Parameter": "proj_overlay_masks", "Value": "False", "Stage": "visualization", "Description": "Overlay masks"},
    {"Parameter": "proj_opacity", "Value": "0.3", "Stage": "visualization", "Description": "Overlay opacity"},
    {"Parameter": "zstack_fps", "Value": "10", "Stage": "visualization", "Description": "Z-stack movie FPS"},
    {"Parameter": "zstack_bounce", "Value": "False", "Stage": "visualization", "Description": "Z-stack bounce"},
    {"Parameter": "zstack_loops", "Value": "0", "Stage": "visualization", "Description": "Z-stack loops"},
    {"Parameter": "track_fps", "Value": "10", "Stage": "visualization", "Description": "Track video FPS"},
    {"Parameter": "track_tail", "Value": "10", "Stage": "visualization", "Description": "Track tail length"},
    {"Parameter": "track_color_by", "Value": "track_id", "Stage": "visualization", "Description": "Track coloring"},
    {"Parameter": "track_show_ids", "Value": "False", "Stage": "visualization", "Description": "Show track IDs"},
    {"Parameter": "heatmap_feature", "Value": "int_mean", "Stage": "visualization", "Description": "Heatmap feature"},
    {"Parameter": "heatmap_cmap", "Value": "viridis", "Stage": "visualization", "Description": "Heatmap colormap"},
    {"Parameter": "heatmap_normalize", "Value": "True", "Stage": "visualization", "Description": "Normalize heatmap"},
    {"Parameter": "montage_cols", "Value": "4", "Stage": "visualization", "Description": "Montage columns"},
    {"Parameter": "montage_spacing", "Value": "5", "Stage": "visualization", "Description": "Montage spacing"},
    {"Parameter": "montage_type", "Value": "timepoints", "Stage": "visualization", "Description": "Montage type"},
    {"Parameter": "series_step", "Value": "1", "Stage": "visualization", "Description": "Series step"},
    {"Parameter": "series_num", "Value": "0", "Stage": "visualization", "Description": "Number of frames"},
    # Visualization - Figure Options
    {"Parameter": "count_group", "Value": "none", "Stage": "visualization", "Description": "Cell count grouping"},
    {"Parameter": "count_error", "Value": "True", "Stage": "visualization", "Description": "Show error bars"},
    {
        "Parameter": "dist_plot_type",
        "Value": "histogram",
        "Stage": "visualization",
        "Description": "Distribution plot type",
    },
    {
        "Parameter": "class_plot_type",
        "Value": "pie",
        "Stage": "visualization",
        "Description": "Classification plot type",
    },
    {"Parameter": "spatial_projection", "Value": "xy", "Stage": "visualization", "Description": "Spatial projection"},
    {"Parameter": "spatial_color", "Value": "density", "Stage": "visualization", "Description": "Spatial color by"},
    # Classification - Annotation
    {
        "Parameter": "cls_template_source",
        "Value": "Mitotic Stages (Default)",
        "Stage": "classification",
        "Description": "Annotation template source",
    },
    {
        "Parameter": "cls_annotation_save_name",
        "Value": "annotations",
        "Stage": "classification",
        "Description": "Annotation file name",
    },
    {
        "Parameter": "cls_ann_add_timestamp",
        "Value": "True",
        "Stage": "classification",
        "Description": "Add timestamp to annotation file",
    },
    {
        "Parameter": "cls_use_balanced_weights",
        "Value": "False",
        "Stage": "classification",
        "Description": "Use class-balanced sample weights during training",
    },
    {
        "Parameter": "cls_min_samples_leaf",
        "Value": "1",
        "Stage": "classification",
        "Description": "Random-forest minimum samples per leaf (1 = scikit-learn default). Larger values raise recall and false positives together",
    },
    {
        "Parameter": "cls_compare_leaf_sizes",
        "Value": "False",
        "Stage": "classification",
        "Description": "After training, score leaf sizes 1-20 on held-out scenes and save the comparison table",
    },
    {
        "Parameter": "cls_ann_file_mode",
        "Value": "New annotation file",
        "Stage": "classification",
        "Description": "Annotation file mode: New annotation file or Existing annotation file",
    },
    {
        "Parameter": "cls_ann_existing_file",
        "Value": "",
        "Stage": "classification",
        "Description": "Path to existing annotation file (used when cls_ann_file_mode selects existing)",
    },
    # Plugins - selection (per-plugin widget values are stored as plugin_<id>_<key>)
    {
        "Parameter": "plugin_selected",
        "Value": "",
        "Stage": "plugins",
        "Description": "Comma-separated plugin names to run in the plugins stage",
    },
    # Postprocessing - Manifest
    {"Parameter": "post_manifest", "Value": "True", "Stage": "postprocess", "Description": "Generate manifest file"},
    {
        "Parameter": "post_manifest_params",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Include processing parameters in manifest",
    },
    {
        "Parameter": "post_manifest_metadata",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Include file metadata in manifest",
    },
    {
        "Parameter": "post_manifest_provenance",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Include provenance info in manifest",
    },
    {
        "Parameter": "post_manifest_checksums",
        "Value": "False",
        "Stage": "postprocess",
        "Description": "Calculate file checksums (MD5)",
    },
    {
        "Parameter": "post_manifest_format",
        "Value": "yaml",
        "Stage": "postprocess",
        "Description": "Manifest format: json, yaml, csv",
    },
    # Postprocessing - OME-Zarr Export
    {"Parameter": "post_zarr_export", "Value": "True", "Stage": "postprocess", "Description": "Enable OME-Zarr export"},
    {
        "Parameter": "post_zarr_chunk",
        "Value": "auto",
        "Stage": "postprocess",
        "Description": "Zarr chunk size: auto, 64, 128, 256, 512",
    },
    {
        "Parameter": "post_zarr_compression",
        "Value": "blosc",
        "Stage": "postprocess",
        "Description": "Zarr compression: blosc, zlib, none",
    },
    {
        "Parameter": "post_export_raw",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Export raw images to Zarr",
    },
    {
        "Parameter": "post_export_preprocessed",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Export preprocessed images to Zarr",
    },
    {
        "Parameter": "post_export_masks",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Export segmentation masks to Zarr",
    },
    # --- profiling (W6): Cell Painting well profiles and retrieval metrics
    {
        "Parameter": "prof_feature_table",
        "Value": "",
        "Stage": "profiling",
        "Description": "Feature table to profile (blank = <project>/features/features.parquet)",
    },
    {
        "Parameter": "prof_feature_families",
        "Value": "all",
        "Stage": "profiling",
        "Description": "Feature columns to profile, by prefix: cp, gpu, emb (comma-separated) or all",
    },
    {
        "Parameter": "prof_aggregation_level",
        "Value": "well",
        "Stage": "profiling",
        "Description": "Profile level: site or well (objects -> sites -> wells)",
    },
    {
        "Parameter": "prof_aggregation_statistic",
        "Value": "median",
        "Stage": "profiling",
        "Description": "Aggregation statistic: median or mean",
    },
    {
        "Parameter": "prof_corrections",
        "Value": "mad",
        "Stage": "profiling",
        "Description": "Batch-correction steps, comma-separated from sphering, mad, harmony (always run in the paper's order; the paper uses all three, sphering needs more control wells than features, harmony needs bfs2[harmony])",
    },
    {
        "Parameter": "prof_feature_selection",
        "Value": "True",
        "Stage": "profiling",
        "Description": "pycytominer feature selection on hand-crafted (cp_/gpu_) columns",
    },
    {
        "Parameter": "prof_batch_column",
        "Value": "Metadata_Batch",
        "Stage": "profiling",
        "Description": "Experimental batch column (Harmony variable; retrieval positives differ in it)",
    },
    {
        "Parameter": "prof_control_column",
        "Value": "Metadata_control_type",
        "Stage": "profiling",
        "Description": "Column marking negative-control wells",
    },
    {
        "Parameter": "prof_control_label",
        "Value": "negcon",
        "Stage": "profiling",
        "Description": "Value of the control column for negative controls (sphering reference, never retrieved)",
    },
    {
        "Parameter": "prof_perturbation_column",
        "Value": "Metadata_broad_sample",
        "Stage": "profiling",
        "Description": "Column(s) naming the perturbation, comma-separated; the first non-empty one per well wins",
    },
    {
        "Parameter": "prof_annotation_column",
        "Value": "Metadata_paper_target",
        "Stage": "profiling",
        "Description": "Annotation NSCB retrieves by (gene target)",
    },
    {
        "Parameter": "prof_tasks",
        "Value": "PNSB,PNSBW,NSCB",
        "Stage": "profiling",
        "Description": "Retrieval tasks to score, comma-separated from PNSB, PNSBW, NSCB",
    },
    {
        "Parameter": "prof_null_size",
        "Value": "100000",
        "Stage": "profiling",
        "Description": "copairs mAP null distribution size",
    },
    {
        "Parameter": "prof_fdr_threshold",
        "Value": "0.05",
        "Stage": "profiling",
        "Description": "Benjamini-Hochberg significance level for retrieved groups",
    },
    {
        "Parameter": "prof_map_thresholds",
        "Value": "0.25,0.5,0.75,0.95",
        "Stage": "profiling",
        "Description": "mAP levels at which retrieved groups are counted",
    },
    {
        "Parameter": "prof_engine",
        "Value": "dense",
        "Stage": "profiling",
        "Description": "AP engine: dense (exact, scales to whole screens) or copairs (same numbers)",
    },
    {
        "Parameter": "prof_embedding_methods",
        "Value": "umap,tsne",
        "Stage": "profiling",
        "Description": "2-D maps of the profiles, comma-separated from umap, tsne (blank = none)",
    },
    {
        "Parameter": "prof_seed",
        "Value": "0",
        "Stage": "profiling",
        "Description": "Random seed (mAP null, Harmony, UMAP, t-SNE)",
    },
    # --- end profiling (W6)
    # --- batch-effect QC report (bfs qc_report)
    {
        "Parameter": "qc_chain",
        "Value": "",
        "Stage": "qc",
        "Description": "Preprocessing chain of the features table read in every project, e.g. BROffsetCorrected_Crop (blank = each project's main table; projects on different chains are refused)",
    },
    {
        "Parameter": "qc_predictions_name",
        "Value": "",
        "Stage": "qc",
        "Description": "Classifier run whose predicted_class is read (blank = the newest)",
    },
    {
        "Parameter": "qc_batch_columns",
        "Value": "auto",
        "Stage": "qc",
        "Description": "Columns whose combined value is the batch, comma-separated, or auto (harvested instrument + acquisition date when they differ, else one batch per project, else per scene)",
    },
    {
        "Parameter": "qc_batch_map",
        "Value": "",
        "Stage": "qc",
        "Description": "CSV with columns project,batch grouping projects into batches (relative to the first project; needs qc_batch_columns=auto)",
    },
    {
        "Parameter": "qc_biology_columns",
        "Value": "auto",
        "Stage": "qc",
        "Description": "Biology a correction must keep (treatment, predicted_class), comma-separated; auto picks those with values in every batch; blank turns the confounding check off",
    },
    {
        "Parameter": "qc_control_column",
        "Value": "",
        "Stage": "qc",
        "Description": "Column marking negative-control rows (set with qc_control_label, or leave both blank)",
    },
    {
        "Parameter": "qc_control_label",
        "Value": "",
        "Stage": "qc",
        "Description": "Value of qc_control_column on negative-control rows",
    },
    {
        "Parameter": "qc_unit_column",
        "Value": "scene_key",
        "Stage": "qc",
        "Description": "Unit nested in batch for unit-level statistics (scene_key or a well column)",
    },
    {
        "Parameter": "qc_bridge_column",
        "Value": "Metadata_Well",
        "Stage": "qc",
        "Description": "Column whose values imaged in two or more batches are bridges (separates technical shifts from biology)",
    },
    {
        "Parameter": "qc_feature_families",
        "Value": "all",
        "Stage": "qc",
        "Description": "Feature columns to assess: gpu, cp, emb, emb:<model> (comma-separated) or all",
    },
    {
        "Parameter": "qc_max_cells_per_batch",
        "Value": "3000",
        "Stage": "qc",
        "Description": "Seeded cells sampled per batch for cell-level and multivariate metrics (at least 100)",
    },
    {
        "Parameter": "qc_eps2_thresholds",
        "Value": "0.01,0.06,0.14",
        "Stage": "qc",
        "Description": "Kruskal-Wallis epsilon-squared cut-offs for mild, moderate, severe",
    },
    {
        "Parameter": "qc_unit_omega2_thresholds",
        "Value": "0.1,0.25,0.5",
        "Stage": "qc",
        "Description": "Unit-level omega-squared cut-offs for mild, moderate, severe",
    },
    {
        "Parameter": "qc_classifier_skill_thresholds",
        "Value": "0.1,0.3,0.6",
        "Stage": "qc",
        "Description": "Chance-rescaled batch-classifier skill cut-offs for mild, moderate, severe",
    },
    {
        "Parameter": "qc_embedding_methods",
        "Value": "pca",
        "Stage": "qc",
        "Description": "Maps drawn in the report, comma-separated from pca, umap, pacmap, tsne (the report draws PCA; others are listed as skipped)",
    },
    {
        "Parameter": "qc_candidate_corrections",
        "Value": "robust_z,ratio_median,quantile,combat",
        "Stage": "qc",
        "Description": "Corrections tried on the QC sample and re-scored before one is recommended (blank = recommend without trying any)",
    },
    {
        "Parameter": "qc_run_classifier_gap",
        "Value": "True",
        "Stage": "qc",
        "Description": "Score classifier transfer between batches when annotations allow",
    },
    {
        "Parameter": "qc_hash_inputs",
        "Value": "fast",
        "Stage": "qc",
        "Description": "Fingerprint of each input table in the provenance: fast (size, mtime, first and last MiB), full or none",
    },
    {
        "Parameter": "qc_report_formats",
        "Value": "html,json,csv",
        "Stage": "qc",
        "Description": "Report files to write, comma-separated from html, json, csv, pdf",
    },
    {
        "Parameter": "qc_seed",
        "Value": "0",
        "Stage": "qc",
        "Description": "Seed of every sample and model in the report",
    },
    {
        "Parameter": "qc_title",
        "Value": "",
        "Stage": "qc",
        "Description": "Report title (blank = derived from the batches)",
    },
    # --- end batch-effect QC report
    # Pipeline - Stage Control
    {"Parameter": "pipeline_run_preprocess", "Value": "True", "Stage": "pipeline", "Description": "Run preprocessing"},
    {"Parameter": "pipeline_run_segment", "Value": "True", "Stage": "pipeline", "Description": "Run segmentation"},
    {
        "Parameter": "pipeline_run_features",
        "Value": "True",
        "Stage": "pipeline",
        "Description": "Run feature extraction",
    },
    {"Parameter": "pipeline_run_classify", "Value": "False", "Stage": "pipeline", "Description": "Run classification"},
    {"Parameter": "pipeline_run_track", "Value": "True", "Stage": "pipeline", "Description": "Run tracking"},
    {
        "Parameter": "pipeline_run_plugins",
        "Value": "False",
        "Stage": "pipeline",
        "Description": "Run selected plugins (custom analyses)",
    },
    {
        "Parameter": "pipeline_run_postprocess",
        "Value": "False",
        "Stage": "pipeline",
        "Description": "Run postprocessing",
    },
    # --- profiling (W6)
    {"Parameter": "pipeline_run_profiling", "Value": "False", "Stage": "pipeline", "Description": "Run profiling"},
    # Pipeline - Execution Control
    {
        "Parameter": "pipeline_dry_run",
        "Value": "False",
        "Stage": "pipeline",
        "Description": "Validate configuration without running",
    },
    {
        "Parameter": "pipeline_use_gpu",
        "Value": "True",
        "Stage": "pipeline",
        "Description": "Pipeline page: run stages with GPU enabled",
    },
    {
        "Parameter": "pipeline_continue_on_error",
        "Value": "False",
        "Stage": "pipeline",
        "Description": "Pipeline page: continue with remaining files after a failure",
    },
    {
        "Parameter": "pipeline_force_rerun",
        "Value": "False",
        "Stage": "pipeline",
        "Description": "Force rerun ignoring existing outputs",
    },
    {
        "Parameter": "pipeline_continue_from",
        "Value": "beginning",
        "Stage": "pipeline",
        "Description": "Resume from stage: beginning, last_completed, or stage name",
    },
    {
        "Parameter": "pipeline_selected_scenes",
        "Value": "",
        "Stage": "pipeline",
        "Description": "Comma-separated scenes to process (empty = all)",
    },
    {
        "Parameter": "recipe_id",
        "Value": "",
        "Stage": "pipeline",
        "Description": "Recipe or preset these processing settings came from (set when one is applied; recorded with any setting changed since in the OME-Zarr provenance)",
    },
    # State persistence
    {
        "Parameter": "stages_completed",
        "Value": "",
        "Stage": "state",
        "Description": "Comma-separated list of completed pipeline stages",
    },
    # Postprocessing - OME-Zarr Conversion
    {
        "Parameter": "post_chunk_mode",
        "Value": "auto",
        "Stage": "postprocess",
        "Description": (
            "Chunking mode: auto (targets ~16 MB per chunk, fastest to read), fixed (xy_chunk/z_chunk), "
            "or nvme (one chunk per volume - fastest to write, ~7x slower to read)"
        ),
    },
    {"Parameter": "post_xy_chunk", "Value": "1024", "Stage": "postprocess", "Description": "XY chunk size for zarr"},
    {
        "Parameter": "post_z_chunk",
        "Value": "8",
        "Stage": "postprocess",
        "Description": "Z chunk size for zarr (fixed mode). 8 planes is ~14 MB on a 917x958 uint16 stack, which reads fastest",
    },
    {
        "Parameter": "post_full_xy_chunk",
        "Value": "False",
        "Stage": "postprocess",
        "Description": "Use full XY extent as chunk size",
    },
    {
        "Parameter": "post_full_z_chunk",
        "Value": "False",
        "Stage": "postprocess",
        "Description": "Use full Z extent as chunk size",
    },
    {"Parameter": "post_clevel", "Value": "1", "Stage": "postprocess", "Description": "Compression level (0-5)"},
    {
        "Parameter": "post_compression_backend",
        "Value": "blosc",
        "Stage": "postprocess",
        "Description": "Compression backend",
    },
    {"Parameter": "post_threads", "Value": "8", "Stage": "postprocess", "Description": "Threads per worker"},
    {"Parameter": "post_workers", "Value": "4", "Stage": "postprocess", "Description": "Parallel workers"},
    {
        "Parameter": "post_gpu_batch_size",
        "Value": "8",
        "Stage": "postprocess",
        "Description": "Volumes per GPU batch encode (nvCOMP). Higher=faster but more VRAM. 4=safe, 8=balanced, 12=aggressive.",
    },
    {
        "Parameter": "post_prefetch_readers",
        "Value": "4",
        "Stage": "postprocess",
        "Description": "Prefetch reader count",
    },
    {
        "Parameter": "post_zarr_format",
        "Value": "2",
        "Stage": "postprocess",
        "Description": "Zarr format version: 2 (default, widest viewer compatibility) or 3. Sharding (post_sharding_enabled) needs 3",
    },
    {
        "Parameter": "post_output_dir_name",
        "Value": "ZarrOut",
        "Stage": "postprocess",
        "Description": "Output subdirectory for zarr files",
    },
    {
        "Parameter": "post_nvcomp_devices",
        "Value": "",
        "Stage": "postprocess",
        "Description": "GPU devices for nvCOMP compression",
    },
    {
        "Parameter": "post_selected_tiff_targets",
        "Value": "",
        "Stage": "postprocess",
        "Description": "Pipe-delimited selected folder targets for conversion",
    },
    {
        "Parameter": "post_selected_channel_indices",
        "Value": "",
        "Stage": "postprocess",
        "Description": "Comma-delimited selected channel indices",
    },
    {
        "Parameter": "post_layer_name_components",
        "Value": "Subfolder|Position",
        "Stage": "postprocess",
        "Description": "Pipe-delimited layer name components: Folder|Subfolder|Position",
    },
    # Postprocessing - Network Copy
    {
        "Parameter": "post_network_base",
        "Value": "",
        "Stage": "postprocess",
        "Description": "Network base path for copy",
    },
    {
        "Parameter": "post_copy_workers",
        "Value": "8",
        "Stage": "postprocess",
        "Description": "Threads for network copy",
    },
    {
        "Parameter": "post_overwrite",
        "Value": "False",
        "Stage": "postprocess",
        "Description": "Overwrite existing files",
    },
    # Postprocessing - Manifest
    {
        "Parameter": "post_manifest_output",
        "Value": "",
        "Stage": "postprocess",
        "Description": "Manifest output directory",
    },
    {"Parameter": "post_manifest_name", "Value": "", "Stage": "postprocess", "Description": "Short manifest name"},
    # Postprocessing - Folder filters
    {
        "Parameter": "post_include_image_folders",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Include image folders in conversion",
    },
    {
        "Parameter": "post_include_mask_folders",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Include mask folders in conversion",
    },
    {
        "Parameter": "post_include_image_zarrs",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Include image zarrs for copy/manifest",
    },
    {
        "Parameter": "post_include_mask_zarrs",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Include mask zarrs for copy/manifest",
    },
    {
        "Parameter": "post_pyramid_enabled",
        "Value": "False",
        "Stage": "postprocess",
        "Description": "Generate multi-resolution pyramid levels",
    },
    {
        "Parameter": "post_pyramid_levels",
        "Value": "0",
        "Stage": "postprocess",
        "Description": "Number of pyramid levels (0 = auto)",
    },
    {
        "Parameter": "post_sharding_enabled",
        "Value": "False",
        "Stage": "postprocess",
        "Description": "Enable chunk sharding (requires Zarr v3)",
    },
    {
        "Parameter": "post_shard_z_blocks",
        "Value": "0",
        "Stage": "postprocess",
        "Description": "Z-chunk blocks per shard (0 = full Z stack)",
    },
    {
        "Parameter": "post_selected_zarr_dirs",
        "Value": "",
        "Stage": "postprocess",
        "Description": "Pipe-delimited selected zarr dirs for copy",
    },
    {
        "Parameter": "post_selected_artifact_items",
        "Value": "",
        "Stage": "postprocess",
        "Description": "Pipe-delimited selected artifact items for packaging",
    },
    {
        "Parameter": "post_include_feature_artifacts",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Include feature artifacts",
    },
    {
        "Parameter": "post_include_classification_artifacts",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Include classification artifacts",
    },
    {
        "Parameter": "post_include_tracking_artifacts",
        "Value": "True",
        "Stage": "postprocess",
        "Description": "Include tracking artifacts",
    },
    {
        "Parameter": "post_manifest_grouping",
        "Value": "per_scene",
        "Stage": "postprocess",
        "Description": "Manifest grouping mode: per_scene, per_type (anything else groups per_scene)",
    },
    {
        "Parameter": "post_include_performance_report_artifacts",
        "Value": "false",
        "Stage": "postprocess",
        "Description": "Include performance report artifacts in packaging",
    },
    {
        "Parameter": "post_include_config_artifacts",
        "Value": "true",
        "Stage": "postprocess",
        "Description": "Include config artifacts in packaging",
    },
    # Classification - extended params
    {
        "Parameter": "cls_model_file",
        "Value": "",
        "Stage": "classification",
        "Description": "Path to trained model file",
    },
    {
        "Parameter": "classification_model_dir",
        "Value": "models/classification",
        "Stage": "classification",
        "Description": "Directory of bundled classifiers resolved by name (project-local models take priority)",
    },
    {
        "Parameter": "cls_features_file",
        "Value": "",
        "Stage": "classification",
        "Description": "Path to features file for classification",
    },
    {
        "Parameter": "cls_annotations_file",
        "Value": "",
        "Stage": "classification",
        "Description": "Path to annotations file for training",
    },
    {
        "Parameter": "cls_annotation_image_sources",
        "Value": "",
        "Stage": "classification",
        "Description": "Image sources for annotation (comma-separated)",
    },
    {
        "Parameter": "cls_annotation_mask_sources",
        "Value": "",
        "Stage": "classification",
        "Description": "Mask sources for annotation (comma-separated)",
    },
    {
        "Parameter": "analytics_catalog_dir",
        "Value": "",
        "Stage": "analytics",
        "Description": "Override location for the global feature catalog (default: ~/.bfs2/catalog)",
    },
    {
        "Parameter": "analytics_auto_register",
        "Value": "True",
        "Stage": "analytics",
        "Description": "Auto-register feature runs to the catalog after run_features() completes",
    },
    {
        "Parameter": "analytics_default_union_mode",
        "Value": "by_name",
        "Stage": "analytics",
        "Description": "DuckDB union mode for cross-run aggregation: all | by_name | intersect",
    },
]
