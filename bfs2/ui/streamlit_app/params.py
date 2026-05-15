"""
Parameter management for BFS2 Streamlit UI.

Handles loading, saving, and updating processing_parameters.csv files.
This is the single source of truth for all pipeline parameters.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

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
        "Parameter": "file_list_csv",
        "Value": "",
        "Stage": "io",
        "Description": "Path to file list CSV for multi-file mode",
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
    {"Parameter": "crop_percentage", "Value": "20", "Stage": "load_data", "Description": "Crop percentage (10-50%)"},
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
        "Parameter": "crop_z_detect_channels",
        "Value": "",
        "Stage": "load_data",
        "Description": "Comma-separated channel indices for Z-extent detection",
    },
    {"Parameter": "crop_use_gpu", "Value": "True", "Stage": "load_data", "Description": "Use GPU for crop calculation"},
    {"Parameter": "crop_mode", "Value": "auto", "Stage": "load_data", "Description": "Crop mode: auto, manual, none"},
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
        "Parameter": "blackref_auto_detect",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Auto-detect BR files",
    },
    {
        "Parameter": "blackref_nd2_pattern",
        "Value": "*_BR*",
        "Stage": "preprocessing",
        "Description": "BR file glob pattern",
    },
    {
        "Parameter": "blackref_save_projections",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Save median-projected BR images",
    },
    {
        "Parameter": "blackref_skip_if_exists",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Skip if output exists",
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
    {
        "Parameter": "zatt_boost_only",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Only boost (never attenuate)",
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
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Boost only time (not Z)",
    },
    {
        "Parameter": "zatt_target_percentile",
        "Value": "60.0",
        "Stage": "preprocessing",
        "Description": "Target percentile for normalization",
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
    {
        "Parameter": "zatt_nz_samples",
        "Value": "5",
        "Stage": "preprocessing",
        "Description": "Number of Z samples for prepass",
    },
    {
        "Parameter": "zatt_full_xy_stride",
        "Value": "2",
        "Stage": "preprocessing",
        "Description": "XY stride for full pass stats",
    },
    {
        "Parameter": "zatt_z_apply_chunk",
        "Value": "16",
        "Stage": "preprocessing",
        "Description": "Z chunk size for apply step",
    },
    {
        "Parameter": "zatt_safety_headroom",
        "Value": "0.98",
        "Stage": "preprocessing",
        "Description": "Anti-clip safety headroom",
    },
    {"Parameter": "zatt_snr_lo_q", "Value": "16.0", "Stage": "preprocessing", "Description": "SNR low quantile"},
    {"Parameter": "zatt_snr_hi_q", "Value": "84.0", "Stage": "preprocessing", "Description": "SNR high quantile"},
    {"Parameter": "zatt_stream_write", "Value": "True", "Stage": "preprocessing", "Description": "Stream write output"},
    {
        "Parameter": "zatt_read_memmap",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Use memory mapping for reads",
    },
    {
        "Parameter": "zatt_tiff_compress",
        "Value": "True",
        "Stage": "preprocessing",
        "Description": "Compress output TIFFs",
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
        "Value": "pytorch",
        "Stage": "preprocessing",
        "Description": "Label-free inference backend (pytorch or tensorrt)",
    },
    {
        "Parameter": "label_free_model_dir",
        "Value": "models/labelfree",
        "Stage": "preprocessing",
        "Description": "Directory containing label-free model subdirectories",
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
    {"Parameter": "denoise_model", "Value": "denoise_cyto3", "Stage": "denoise", "Description": "Denoise model name"},
    {
        "Parameter": "denoise_method",
        "Value": "dynamic",
        "Stage": "denoise",
        "Description": "Rescaling method: dynamic or constant",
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
    {"Parameter": "denoise_black_offset", "Value": "0", "Stage": "denoise", "Description": "Black offset value"},
    {
        "Parameter": "denoise_save_raw",
        "Value": "False",
        "Stage": "denoise",
        "Description": "Save raw alongside denoised",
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
        "Value": "0",
        "Stage": "preprocessing",
        "Description": "GPU device IDs (comma-separated)",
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
    {"Parameter": "voxel_z_um", "Value": "", "Stage": "metadata", "Description": "Z step size in micrometers"},
    {
        "Parameter": "pixel_size_xy",
        "Value": "",
        "Stage": "metadata",
        "Description": "XY pixel size in micrometers (alias for voxel_xy_um)",
    },
    {"Parameter": "anisotropy_ratio", "Value": "", "Stage": "metadata", "Description": "Z/XY anisotropy ratio"},
    # Segmentation - General
    {
        "Parameter": "seg_nuclei_input_source",
        "Value": "Raw Denoised",
        "Stage": "segment",
        "Description": "Input source for nuclei segmentation (denoised for fluorescent)",
    },
    {
        "Parameter": "seg_cell_input_source",
        "Value": "Fixed Offset Corrected",
        "Stage": "segment",
        "Description": "Input source for cell segmentation (non-denoised for brightfield)",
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
        "Description": "Channel index for structure segmentation input",
    },
    {
        "Parameter": "seg_nellie_label_level",
        "Value": "organelle",
        "Stage": "segment",
        "Description": "Nellie label level: organelle, branch",
    },
    {
        "Parameter": "seg_nellie_device",
        "Value": "auto",
        "Stage": "segment",
        "Description": "Nellie execution backend: auto, cpu, gpu",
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
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Maximum Frangi structure radius in micrometers",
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
        "Value": "2.0",
        "Stage": "segment",
        "Description": "Division factor for Nellie auto Frobenius threshold",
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
    {
        "Parameter": "seg_lf_nuclei",
        "Value": "False",
        "Stage": "segment",
        "Description": "Segment label-free nuclei channel",
    },
    {
        "Parameter": "seg_lf_cell",
        "Value": "False",
        "Stage": "segment",
        "Description": "Segment label-free cell channel",
    },
    {"Parameter": "seg_downsample", "Value": "2", "Stage": "segment", "Description": "Downsample factor"},
    {"Parameter": "seg_batch_size", "Value": "32", "Stage": "segment", "Description": "Batch size for inference"},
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
        "Value": "False",
        "Stage": "segment",
        "Description": "Use TensorRT optimization for faster Cellpose inference",
    },
    {
        "Parameter": "seg_compile_model",
        "Value": "False",
        "Stage": "segment",
        "Description": "Use torch.compile with max-autotune (ignored if TRT enabled)",
    },
    {
        "Parameter": "seg_use_bfloat16",
        "Value": "False",
        "Stage": "segment",
        "Description": "Use bfloat16 precision for TRT engine (vs fp16)",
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
        "Description": "Nuclei boundary handling: shave, reassign, none",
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
    # Segmentation - Nuclei specific
    {
        "Parameter": "seg_model_nuc",
        "Value": "",
        "Stage": "segment",
        "Description": "Absolute path to Cellpose nuclei weights file (empty = built-in 'nuclei')",
    },
    {
        "Parameter": "seg_nuclei_method",
        "Value": "2d_stitched",
        "Stage": "segment",
        "Description": "Nuclei segmentation method: 2d_stitched, 3d_flows",
    },
    {
        "Parameter": "seg_nuclei_flow_threshold",
        "Value": "0.4",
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
        "Value": "3.0",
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
        "Value": "1000",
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
        "Description": "Absolute path to Cellpose cell weights file (empty = built-in 'cpsam')",
    },
    {
        "Parameter": "seg_cell_method",
        "Value": "2d_stitched",
        "Stage": "segment",
        "Description": "Cell segmentation method: 2d_stitched, 3d_flows",
    },
    {"Parameter": "seg_cell_flow_threshold", "Value": "0.4", "Stage": "segment", "Description": "Cell flow threshold"},
    {
        "Parameter": "seg_cell_cellprob_threshold",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Cell probability threshold",
    },
    {
        "Parameter": "seg_cell_flow3d_smooth_z",
        "Value": "3.0",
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
        "Value": "2000",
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
    {
        "Parameter": "seg_nuclei_2d_stretch_method",
        "Value": "Percentile Stretch",
        "Stage": "segment",
        "Description": "Nuclei 2D contrast stretch method",
    },
    {
        "Parameter": "seg_nuclei_2d_enable_percentile_stretch",
        "Value": "True",
        "Stage": "segment",
        "Description": "Nuclei 2D enable percentile stretch",
    },
    {
        "Parameter": "seg_nuclei_2d_percentile_low",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Nuclei 2D percentile low",
    },
    {
        "Parameter": "seg_nuclei_2d_percentile_high",
        "Value": "90.0",
        "Stage": "segment",
        "Description": "Nuclei 2D percentile high",
    },
    {
        "Parameter": "seg_nuclei_2d_norm3d",
        "Value": "True",
        "Stage": "segment",
        "Description": "Nuclei 2D normalize across 3D volume",
    },
    {
        "Parameter": "seg_nuclei_2d_invert",
        "Value": "False",
        "Stage": "segment",
        "Description": "Nuclei 2D invert intensity",
    },
    # Segmentation - Nuclei 3D preprocessing
    {
        "Parameter": "seg_nuclei_3d_stretch_method",
        "Value": "Percentile Stretch",
        "Stage": "segment",
        "Description": "Nuclei 3D contrast stretch method",
    },
    {
        "Parameter": "seg_nuclei_3d_enable_percentile_stretch",
        "Value": "True",
        "Stage": "segment",
        "Description": "Nuclei 3D enable percentile stretch",
    },
    {
        "Parameter": "seg_nuclei_3d_percentile_low",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Nuclei 3D percentile low",
    },
    {
        "Parameter": "seg_nuclei_3d_percentile_high",
        "Value": "90.0",
        "Stage": "segment",
        "Description": "Nuclei 3D percentile high",
    },
    {
        "Parameter": "seg_nuclei_3d_norm3d",
        "Value": "True",
        "Stage": "segment",
        "Description": "Nuclei 3D normalize across volume",
    },
    {
        "Parameter": "seg_nuclei_3d_invert",
        "Value": "False",
        "Stage": "segment",
        "Description": "Nuclei 3D invert intensity",
    },
    # Segmentation - Cell 2D preprocessing
    {
        "Parameter": "seg_cell_2d_stretch_method",
        "Value": "Percentile Stretch",
        "Stage": "segment",
        "Description": "Cell 2D contrast stretch method",
    },
    {
        "Parameter": "seg_cell_2d_enable_percentile_stretch",
        "Value": "True",
        "Stage": "segment",
        "Description": "Cell 2D enable percentile stretch",
    },
    {
        "Parameter": "seg_cell_2d_percentile_low",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Cell 2D percentile low",
    },
    {
        "Parameter": "seg_cell_2d_percentile_high",
        "Value": "90.0",
        "Stage": "segment",
        "Description": "Cell 2D percentile high",
    },
    {
        "Parameter": "seg_cell_2d_norm3d",
        "Value": "True",
        "Stage": "segment",
        "Description": "Cell 2D normalize across 3D volume",
    },
    {
        "Parameter": "seg_cell_2d_invert",
        "Value": "False",
        "Stage": "segment",
        "Description": "Cell 2D invert intensity",
    },
    # Segmentation - Cell 3D preprocessing
    {
        "Parameter": "seg_cell_3d_stretch_method",
        "Value": "Percentile Stretch",
        "Stage": "segment",
        "Description": "Cell 3D contrast stretch method",
    },
    {
        "Parameter": "seg_cell_3d_enable_percentile_stretch",
        "Value": "True",
        "Stage": "segment",
        "Description": "Cell 3D enable percentile stretch",
    },
    {
        "Parameter": "seg_cell_3d_percentile_low",
        "Value": "1.0",
        "Stage": "segment",
        "Description": "Cell 3D percentile low",
    },
    {
        "Parameter": "seg_cell_3d_percentile_high",
        "Value": "90.0",
        "Stage": "segment",
        "Description": "Cell 3D percentile high",
    },
    {
        "Parameter": "seg_cell_3d_norm3d",
        "Value": "True",
        "Stage": "segment",
        "Description": "Cell 3D normalize across volume",
    },
    {
        "Parameter": "seg_cell_3d_invert",
        "Value": "False",
        "Stage": "segment",
        "Description": "Cell 3D invert intensity",
    },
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
        "Parameter": "seg_roi_padding",
        "Value": "5,8,8",
        "Stage": "segment",
        "Description": "ROI padding (z,y,x pixels)",
    },
    {"Parameter": "seg_roi_min_size", "Value": "1000", "Stage": "segment", "Description": "Minimum ROI size (voxels)"},
    {
        "Parameter": "seg_roi_timeout",
        "Value": "300",
        "Stage": "segment",
        "Description": "ROI detection timeout (seconds)",
    },
    {
        "Parameter": "seg_roi_top_z_include_margin",
        "Value": "5",
        "Stage": "segment",
        "Description": "Include margin at top Z",
    },
    {"Parameter": "seg_skip_roi_if_slow", "Value": "True", "Stage": "segment", "Description": "Skip ROI if too slow"},
    {"Parameter": "seg_gpu_roi", "Value": "True", "Stage": "segment", "Description": "Use GPU for ROI detection"},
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
        "Parameter": "seg_multi_roi_min_gap_vox",
        "Value": "50",
        "Stage": "segment",
        "Description": "Minimum gap between ROIs (voxels)",
    },
    {
        "Parameter": "seg_multi_roi_open_radius",
        "Value": "3",
        "Stage": "segment",
        "Description": "Morphological opening radius",
    },
    {
        "Parameter": "seg_roi_temporal_smoothing",
        "Value": "False",
        "Stage": "segment",
        "Description": "Smooth ROI across time",
    },
    {
        "Parameter": "seg_roi_smoothing_window",
        "Value": "3",
        "Stage": "segment",
        "Description": "Temporal smoothing window size",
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
        "Value": "90.0",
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
        "Parameter": "seg_stitch_noise_floor_value",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "Stitched method noise floor value",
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
        "Value": "90.0",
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
        "Parameter": "seg_flow_noise_floor_value",
        "Value": "0.0",
        "Stage": "segment",
        "Description": "3D flows noise floor value",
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
        "Parameter": "seg_merged_threshold",
        "Value": "2.0",
        "Stage": "segment",
        "Description": "Merged detection volume threshold",
    },
    {
        "Parameter": "seg_merged_min_volume",
        "Value": "5000",
        "Stage": "segment",
        "Description": "Minimum volume for merge check",
    },
    {
        "Parameter": "seg_merged_max_volume",
        "Value": "100000",
        "Stage": "segment",
        "Description": "Maximum volume for merge check",
    },
    {
        "Parameter": "seg_merged_reseg_method",
        "Value": "watershed",
        "Stage": "segment",
        "Description": "Re-segmentation method: watershed, cellpose",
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
    {"Parameter": "seg_workers", "Value": "4", "Stage": "segment", "Description": "Parallel workers for segmentation"},
    {"Parameter": "seg_io_max_workers", "Value": "4", "Stage": "segment", "Description": "I/O worker threads"},
    {"Parameter": "seg_write_async", "Value": "True", "Stage": "segment", "Description": "Async mask writing"},
    {
        "Parameter": "seg_save_individual_slices",
        "Value": "False",
        "Stage": "segment",
        "Description": "Save individual 2D slices",
    },
    {"Parameter": "seg_save_3d_masks", "Value": "True", "Stage": "segment", "Description": "Save 3D mask volumes"},
    {
        "Parameter": "seg_use_gpu_filtering",
        "Value": "True",
        "Stage": "segment",
        "Description": "Use GPU for mask filtering",
    },
    {
        "Parameter": "seg_resize_method",
        "Value": "nearest",
        "Stage": "segment",
        "Description": "Mask resize method: nearest, linear",
    },
    {"Parameter": "seg_skip_if_exists", "Value": "False", "Stage": "segment", "Description": "Skip if output exists"},
    {"Parameter": "seg_verbose_logging", "Value": "False", "Stage": "segment", "Description": "Verbose logging"},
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
    {
        "Parameter": "feat_gpu_metrics",
        "Value": "gpu_volume,int_mean",
        "Stage": "features",
        "Description": "GPU metrics to compute (legacy)",
    },
    {"Parameter": "feat_channels", "Value": "0", "Stage": "features", "Description": "Channels to measure"},
    {"Parameter": "feat_all_timepoints", "Value": "true", "Stage": "features", "Description": "Process all timepoints"},
    {"Parameter": "feat_start_tp", "Value": "0", "Stage": "features", "Description": "Start timepoint"},
    {"Parameter": "feat_end_tp", "Value": "-1", "Stage": "features", "Description": "End timepoint (-1=all)"},
    {"Parameter": "feat_tp_step", "Value": "1", "Stage": "features", "Description": "Timepoint step interval"},
    {"Parameter": "feat_workers", "Value": "2", "Stage": "features", "Description": "CPU worker processes"},
    {"Parameter": "feat_gpu_slots", "Value": "2", "Stage": "features", "Description": "Concurrent GPU slots"},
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
    # Features - Compartment/Mask Settings
    {
        "Parameter": "feat_mask_type",
        "Value": "nuclei",
        "Stage": "features",
        "Description": "Mask compartment type: nuclei, cytoplasm, cell",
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
    # Tracking - Core Settings
    {
        "Parameter": "track_method",
        "Value": "hybrid",
        "Stage": "track",
        "Description": "Method: overlap, hungarian, hybrid",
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
        "Parameter": "track_max_gap_dist",
        "Value": "100.0",
        "Stage": "track",
        "Description": "Max gap closing distance (pixels)",
    },
    {
        "Parameter": "track_max_gap_dist_um",
        "Value": "50.0",
        "Stage": "track",
        "Description": "Max gap closing distance in micrometers (physical units)",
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
        "Parameter": "track_max_tracking_distance",
        "Value": "50.0",
        "Stage": "track",
        "Description": "Max tracking distance",
    },
    {
        "Parameter": "track_mitosis_detection",
        "Value": "True",
        "Stage": "track",
        "Description": "Enable mitosis detection",
    },
    {"Parameter": "track_gap_closing", "Value": "True", "Stage": "track", "Description": "Enable gap closing"},
    {"Parameter": "track_max_gap", "Value": "3", "Stage": "track", "Description": "Maximum gap length"},
    {"Parameter": "track_gap_frames", "Value": "2", "Stage": "track", "Description": "Max frames to skip when linking"},
    {"Parameter": "track_anisotropy", "Value": "True", "Stage": "track", "Description": "Enable anisotropy correction"},
    # Tracking - Cost Weights (live params used by orchestrator)
    {
        "Parameter": "track_size_weight",
        "Value": "0.0",
        "Stage": "track",
        "Description": "Weight for size similarity in cost function",
    },
    {
        "Parameter": "track_motion_weight",
        "Value": "0.0",
        "Stage": "track",
        "Description": "Weight for motion prediction in cost function",
    },
    {"Parameter": "track_global_window", "Value": "5", "Stage": "track", "Description": "Global tracking window size"},
    {
        "Parameter": "track_max_jump_factor",
        "Value": "1.8",
        "Stage": "track",
        "Description": "Max jump multiplier for search radius",
    },
    {
        "Parameter": "track_max_z_step",
        "Value": "10",
        "Stage": "track",
        "Description": "Max Z movement per frame (µm). Converted to voxels using voxel_z_um.",
    },
    {
        "Parameter": "track_dist_weight_in_cost",
        "Value": "0.03",
        "Stage": "track",
        "Description": "Distance weight in cost function",
    },
    {
        "Parameter": "track_min_overlap_fraction",
        "Value": "0.05",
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
    # Tracking - Track Filtering
    {"Parameter": "track_min_length", "Value": "3", "Stage": "track", "Description": "Minimum track length (frames)"},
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
        "Value": "0.2",
        "Stage": "track",
        "Description": "Max fraction of track that can be gaps",
    },
    {
        "Parameter": "track_remove_edge",
        "Value": "True",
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
        "Value": "True",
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
    # Tracking - I/O and Output
    {
        "Parameter": "track_save_visualization",
        "Value": "True",
        "Stage": "track",
        "Description": "Save tracking visualizations",
    },
    {"Parameter": "track_save_data", "Value": "True", "Stage": "track", "Description": "Save tracking data files"},
    {"Parameter": "track_save_csv", "Value": "True", "Stage": "track", "Description": "Save tracking CSV output"},
    {"Parameter": "track_verbose_logging", "Value": "False", "Stage": "track", "Description": "Verbose logging"},
    {"Parameter": "track_debug_mode", "Value": "False", "Stage": "track", "Description": "Debug mode"},
    {"Parameter": "track_async_io", "Value": "True", "Stage": "track", "Description": "Async I/O operations"},
    {"Parameter": "track_io_workers", "Value": "4", "Stage": "track", "Description": "I/O worker threads"},
    # Classification - Core Settings
    {
        "Parameter": "classify_type",
        "Value": "random_forest",
        "Stage": "classification",
        "Description": "Classifier type",
    },
    {
        "Parameter": "classify_n_estimators",
        "Value": "100",
        "Stage": "classification",
        "Description": "Number of estimators",
    },
    {
        "Parameter": "cls_model_type",
        "Value": "random_forest",
        "Stage": "classification",
        "Description": "Classifier model type",
    },
    {"Parameter": "cls_cv_folds", "Value": "5", "Stage": "classification", "Description": "Cross-validation folds"},
    {
        "Parameter": "cls_normalize",
        "Value": "standard",
        "Stage": "classification",
        "Description": "Feature normalization: standard, minmax, none",
    },
    {
        "Parameter": "cls_template_type",
        "Value": "default",
        "Stage": "classification",
        "Description": "Classification template type",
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
        "Parameter": "cls_min_confidence",
        "Value": "0.5",
        "Stage": "classification",
        "Description": "Minimum classification confidence",
    },
    # Visualization - Napari Viewer
    {"Parameter": "viz_colormap", "Value": "gray", "Stage": "visualization", "Description": "Image colormap"},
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
        "Parameter": "cls_annotation_image_source",
        "Value": "",
        "Stage": "classification",
        "Description": "Annotation image source",
    },
    {
        "Parameter": "cls_annotation_mask_source",
        "Value": "",
        "Stage": "classification",
        "Description": "Annotation mask source",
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
        "Parameter": "post_zarr_pyramid",
        "Value": "4",
        "Stage": "postprocess",
        "Description": "Pyramid levels for multi-scale viewing",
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
        "Parameter": "pipeline_run_postprocess",
        "Value": "False",
        "Stage": "pipeline",
        "Description": "Run postprocessing",
    },
    # Pipeline - Execution Control
    {
        "Parameter": "pipeline_dry_run",
        "Value": "False",
        "Stage": "pipeline",
        "Description": "Validate configuration without running",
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
        "Parameter": "pipeline_checkpoints",
        "Value": "True",
        "Stage": "pipeline",
        "Description": "Save state after each stage",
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
        "Description": "Chunking mode: auto, fixed, or nvme",
    },
    {"Parameter": "post_xy_chunk", "Value": "1024", "Stage": "postprocess", "Description": "XY chunk size for zarr"},
    {"Parameter": "post_z_chunk", "Value": "64", "Stage": "postprocess", "Description": "Z chunk size for zarr"},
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
        "Value": "2",
        "Stage": "postprocess",
        "Description": "Prefetch reader count",
    },
    {
        "Parameter": "post_zarr_format",
        "Value": "2",
        "Stage": "postprocess",
        "Description": "Zarr format version (2 or 3)",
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
    # Classification - extended params
    {
        "Parameter": "cls_model_file",
        "Value": "",
        "Stage": "classification",
        "Description": "Path to trained model file",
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
]


def load_params_csv(csv_path: Path) -> dict[str, str]:
    """Load parameters from CSV file."""
    params = {}
    if not csv_path.exists():
        return params
    try:
        df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])
        for _, row in df.iterrows():
            value = row.get("Value", "")
            if pd.isna(value):
                value = ""
            else:
                value = str(value).strip()
            param_name = str(row.get("Parameter", "")).strip()
            if param_name:
                params[param_name] = value
    except Exception as e:
        st.warning(f"Failed to load parameters: {e}")
    return params


def save_params_csv(csv_path: Path, params_rows: list[dict[str, str]], backup: bool = True) -> None:
    """Save parameters to CSV with optional timestamped backup."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(params_rows)
    # Ensure columns are in correct order
    for col in PARAMS_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[PARAMS_COLUMNS]
    df.to_csv(csv_path, index=False)

    # Create timestamped backup only on explicit user actions
    if backup:
        try:
            ts_name = f"{csv_path.stem}_{datetime.now():%Y%m%d_%H%M%S}{csv_path.suffix}"
            ts_path = csv_path.parent / ts_name
            df.to_csv(ts_path, index=False)
        except Exception as e:
            logger.warning(f"Failed to create timestamped backup: {e}")


def ensure_default_params(csv_path: Path) -> dict[str, str]:
    """Ensure parameter CSV exists with defaults, return params dict."""
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        save_params_csv(csv_path, DEFAULT_PARAMS)
    return load_params_csv(csv_path)


def migrate_params_csv(csv_path: Path) -> tuple[int, int, int]:
    """Migrate existing CSV: update stages from defaults, remove duplicates.

    Returns: (stages_updated, duplicates_removed, params_added)
    """
    if not csv_path.exists():
        return (0, 0, 0)

    # Build lookup from DEFAULT_PARAMS
    default_lookup = {p["Parameter"]: p for p in DEFAULT_PARAMS}

    # Known duplicates to remove (legacy names that have proper replacements)
    duplicates_to_remove = {
        "seg_nuclei_channel_index",  # Use nuclei_channel_index
        "seg_cyto_channel_index",  # Use cyto_channel_index
        "voxel_size_xy_um",  # Use voxel_xy_um
        "voxel_size_z_um",  # Use voxel_z_um
        "seg_flow_threshold",  # Use seg_nuclei_flow_threshold
        "seg_cellprob_threshold",  # Use seg_nuclei_cellprob_threshold
        "seg_min_size",  # Use seg_nuclei_min_size
        "seg_method",  # Use seg_nuclei_method / seg_cell_method
    }

    # Parameters that should default to True (skip_if_exists should be True by default)
    params_default_true = {
        "raw_skip_if_exists",
        "blackref_skip_if_exists",
        "zatt_skip_if_exists",
        "denoise_skip_if_exists",
    }

    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])

    stages_updated = 0
    duplicates_removed = 0
    params_added = 0

    # Remove duplicates
    original_len = len(df)
    df = df[~df["Parameter"].isin(duplicates_to_remove)]
    duplicates_removed = original_len - len(df)

    # Update skip_if_exists params to True if they were False (old default)
    values_updated = 0
    for idx, row in df.iterrows():
        param_name = row["Parameter"]
        if param_name in params_default_true:
            current_val = str(row.get("Value", "")).lower()
            if current_val in ("false", "0", "no", ""):
                df.at[idx, "Value"] = "True"
                values_updated += 1

    # Update stages from defaults
    for idx, row in df.iterrows():
        param_name = row["Parameter"]
        if param_name in default_lookup:
            correct_stage = default_lookup[param_name]["Stage"]
            if row.get("Stage") != correct_stage:
                df.at[idx, "Stage"] = correct_stage
                stages_updated += 1
        elif row.get("Stage") == "custom":
            # Infer stage from parameter prefix
            stage = _infer_stage_from_name(param_name)
            if stage != "custom":
                df.at[idx, "Stage"] = stage
                stages_updated += 1

    # Migrate legacy post_zarr_pyramid -> post_pyramid_enabled / post_pyramid_levels
    # before adding defaults so existing projects keep their pyramid behaviour on upgrade.
    existing_params_set = set(df["Parameter"])
    if "post_zarr_pyramid" in existing_params_set:
        legacy_row = df[df["Parameter"] == "post_zarr_pyramid"].iloc[0]
        legacy_val = str(legacy_row.get("Value", "0")).strip()
        try:
            legacy_levels = int(legacy_val)
        except (ValueError, TypeError):
            legacy_levels = 0
        if legacy_levels > 0 and "post_pyramid_enabled" not in existing_params_set:
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        [
                            {
                                "Parameter": "post_pyramid_enabled",
                                "Value": "True",
                                "Stage": "postprocess",
                                "Description": "Generate multi-resolution pyramid levels",
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        [
                            {
                                "Parameter": "post_pyramid_levels",
                                "Value": str(legacy_levels),
                                "Stage": "postprocess",
                                "Description": "Number of pyramid levels (0 = auto)",
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
            params_added += 2
        # Remove the legacy key so it doesn't conflict with defaults below
        df = df[df["Parameter"] != "post_zarr_pyramid"]
        existing_params_set = set(df["Parameter"])

    # Add missing parameters from defaults
    for default_param in DEFAULT_PARAMS:
        if default_param["Parameter"] not in existing_params_set:
            new_row = pd.DataFrame([default_param])
            df = pd.concat([df, new_row], ignore_index=True)
            params_added += 1

    # Sort by stage order, then alphabetically within stage
    stage_order = {
        "io": 0,
        "metadata": 1,
        "load_data": 2,
        "debug": 3,
        "preprocessing": 4,
        "denoise": 5,
        "segment": 6,
        "track": 7,
        "features": 8,
        "classification": 9,
        "visualization": 10,
        "postprocess": 11,
        "pipeline": 12,
        "state": 13,
        "general": 14,
        "custom": 15,
    }
    df["_stage_order"] = df["Stage"].map(lambda s: stage_order.get(s, 99))
    df = df.sort_values(["_stage_order", "Parameter"]).drop(columns=["_stage_order"])

    save_params_csv(csv_path, df.to_dict(orient="records"))
    return (stages_updated, duplicates_removed, params_added)


def _infer_stage_from_name(param_name: str) -> str:
    """Infer stage from parameter name prefix."""
    prefixes = {
        "seg_": "segment",
        "track_": "track",
        "feat_": "features",
        "cp_": "features",
        "zatt_": "preprocessing",
        "blackref_": "preprocessing",
        "denoise_": "denoise",
        "const_": "denoise",
        "cp3_": "denoise",
        "crop_": "load_data",
        "cls_": "classification",
        "classify_": "classification",
        "pipeline_": "pipeline",
        "ch": "io",  # ch0_name, ch1_name, etc.
        "voxel_": "metadata",
        "raw_": "preprocessing",
        "post_": "postprocess",
        "pp_": "postprocess",
        # Visualization prefixes
        "viz_": "visualization",
        "preview_": "visualization",
        "export_": "visualization",
        "fig_": "visualization",
        "figure_": "visualization",
        "proj_": "visualization",
        "zstack_": "visualization",
        "heatmap_": "visualization",
        "montage_": "visualization",
        "series_": "visualization",
        "count_": "visualization",
        "dist_": "visualization",
        "class_plot_": "visualization",
        "spatial_": "visualization",
    }
    for prefix, stage in prefixes.items():
        if param_name.startswith(prefix):
            return stage
    return "custom"


def get_param(params: dict[str, str], name: str, default: Any) -> Any:
    """Get parameter with type conversion."""
    if name not in params:
        return default
    val = params[name]
    if val == "":
        return default
    try:
        if isinstance(default, bool):
            return str(val).lower() in ("true", "1", "yes")
        if isinstance(default, int):
            return int(float(val))
        if isinstance(default, float):
            return float(val)
        return val
    except Exception:
        return default


def update_params_in_csv(
    csv_path: Path,
    updates: dict[str, str],
    remove_prefix: str = None,
    stage_hint: str = None,
    backup: bool = False,
) -> dict[str, str]:
    """Update specific parameters in CSV file."""
    if not csv_path.exists():
        # Create with defaults first
        ensure_default_params(csv_path)

    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[""])

    # Remove rows matching prefix pattern if specified
    if remove_prefix:
        pattern = re.compile(rf"^{re.escape(remove_prefix)}\d+_name$")
        df = df[~df["Parameter"].apply(lambda x: bool(pattern.match(str(x))))]

    # Update or add parameters
    for param_name, new_value in updates.items():
        mask = df["Parameter"] == param_name
        if mask.any():
            df.loc[mask, "Value"] = new_value
        else:
            new_row = pd.DataFrame(
                [
                    {
                        "Parameter": param_name,
                        "Value": new_value,
                        "Stage": stage_hint or "general",
                        "Description": f"Auto-updated: {param_name}",
                    }
                ]
            )
            df = pd.concat([df, new_row], ignore_index=True)

    # Reorder to match DEFAULT_PARAMS order for consistency
    default_order = {p["Parameter"]: i for i, p in enumerate(DEFAULT_PARAMS)}
    max_order = len(DEFAULT_PARAMS)
    df["_sort_order"] = df["Parameter"].apply(lambda x: default_order.get(x, max_order + hash(x) % 1000))
    df = df.sort_values("_sort_order").drop(columns=["_sort_order"])

    save_params_csv(csv_path, df.to_dict(orient="records"), backup=backup)
    return load_params_csv(csv_path)


def get_params_csv_path() -> Path:
    """Get the current params CSV path based on current project_root.

    WARNING: This reads project_root dynamically from session state.
    For save operations, prefer get_cached_params_csv_path() to avoid
    saving to wrong location if project_root changed.
    """
    project_root = Path(st.session_state.get("project_root", "project"))
    return project_root / "configs" / "processing_parameters.csv"


def get_cached_params_csv_path() -> Path:
    """Get the cached params CSV path from when params were initialized.

    Use this for save operations to ensure consistency even if project_root
    changes during the session.
    """
    if "params_csv_path" in st.session_state:
        return Path(st.session_state["params_csv_path"])
    # Fallback to dynamic path if not cached yet
    return get_params_csv_path()


def get_params_project_root() -> Path:
    """Get the project root that was active when params were initialized."""
    if "params_project_root" in st.session_state:
        return Path(st.session_state["params_project_root"])
    return Path(st.session_state.get("project_root", "project"))


def project_root_changed() -> bool:
    """Check if project_root has changed since params were initialized."""
    if "params_project_root" not in st.session_state:
        return False
    current = Path(st.session_state.get("project_root", "project"))
    cached = Path(st.session_state["params_project_root"])
    return current != cached


def init_params() -> dict[str, str]:
    """Initialize parameters from CSV or defaults."""
    csv_path = get_params_csv_path()
    project_root = Path(st.session_state.get("project_root", "project"))
    params = ensure_default_params(csv_path)

    st.session_state["params"] = params
    st.session_state["params_csv_path"] = csv_path
    st.session_state["params_project_root"] = str(project_root)
    st.session_state["_params_widget_reload_required"] = True
    return params


def ensure_project_dir_synced(
    project_root: str | Path,
    *,
    file_list_csv: str | Path | None = None,
) -> Path:
    """Ensure the project's processing_parameters.csv exists and reflects the
    current project_root (and optionally file_list_csv).

    Mirrors the "Create Project Dir" sidebar button so callers don't have to
    click it manually. Idempotent: safe to invoke on every project_root or
    file-list change. Returns the CSV path.
    """
    project_path = Path(project_root)
    configs_path = project_path / "configs"
    configs_path.mkdir(parents=True, exist_ok=True)
    csv_path = configs_path / "processing_parameters.csv"
    ensure_default_params(csv_path)
    updates: dict[str, str] = {"project_root": str(project_root)}
    if file_list_csv is not None:
        updates["file_list_csv"] = str(file_list_csv)
    update_params_in_csv(csv_path, updates, stage_hint="io")
    return csv_path


def get_params() -> dict[str, str]:
    """Get current parameters from session state."""
    if "params" not in st.session_state or project_root_changed():
        return init_params()
    return st.session_state["params"]


def reload_params_from_csv() -> dict[str, str]:
    """Force reload parameters from CSV file, updating session state."""
    csv_path = get_params_csv_path()
    project_root = Path(st.session_state.get("project_root", "project"))
    params = load_params_csv(csv_path)
    st.session_state["params"] = params
    st.session_state["params_csv_path"] = csv_path
    st.session_state["params_project_root"] = str(project_root)
    st.session_state["_params_widget_reload_required"] = True
    return params


def set_param(name: str, value: Any, save: bool = True) -> None:
    """Set a parameter value and optionally save to CSV."""
    params = get_params()
    str_value = str(value)
    params[name] = str_value
    st.session_state["params"] = params

    # Keep the top-level session_state mirror in sync for non-widget keys.
    # Widget collectors (collect_preprocess_widgets, etc.) read from
    # st.session_state[name] which is only hydrated once by the global sync.
    # Without this update, collectors read stale values and overwrite the
    # correct params dict value during batch_update_params.
    # Only update string-valued mirrors (set by sync_widget_state_from_params).
    # Skip bool/int/float keys which are widget-owned.
    # try/except catches string-keyed widgets (selectbox, text_input) that
    # Streamlit also stores as strings but still owns after rendering.
    if name in st.session_state and name != "params":
        existing = st.session_state[name]
        if isinstance(existing, str):
            try:
                st.session_state[name] = str_value
            except Exception:
                pass  # Widget owns this key in the current run

    if save:
        csv_path = get_cached_params_csv_path()
        update_params_in_csv(csv_path, {name: str_value})


def batch_update_params(updates: dict[str, Any], save: bool = True, backup: bool = False) -> dict[str, str]:
    """Update multiple parameters atomically.

    This function collects all widget values and saves them in a single CSV write,
    avoiding race conditions from per-widget saves. Use this before running any
    processing action to ensure all widget values are persisted.

    Args:
        updates: Dictionary mapping parameter names to values.
        save: If True, write to CSV file. If False, only update session_state.
        backup: If True, create a timestamped backup of the params CSV.

    Returns:
        Updated params dictionary.
    """
    params = get_params()

    # Convert all values to strings appropriately
    for key, value in updates.items():
        if isinstance(value, bool):
            params[key] = str(value).lower()
        elif isinstance(value, list):
            params[key] = ",".join(str(v) for v in value)
        elif value is None:
            params[key] = ""
        else:
            params[key] = str(value)

    st.session_state["params"] = params
    # Do not force a global CSV -> widget resync for ordinary batch writes.
    # Callers that intentionally loaded a different params file should use
    # init_params()/reload_params_from_csv()/load_params_csv_simple(), which do
    # request a full widget reload.

    if save:
        csv_path = get_cached_params_csv_path()
        # Single CSV write with all updates — reuse already-converted params values
        string_updates = {}
        for k, v in updates.items():
            if isinstance(v, bool):
                string_updates[k] = str(v).lower()
            elif isinstance(v, list):
                string_updates[k] = ",".join(str(item) for item in v)
            elif v is None:
                string_updates[k] = ""
            else:
                string_updates[k] = str(v)
        update_params_in_csv(csv_path, string_updates, backup=backup)

    return params


# Convenience wrappers for app.py sidebar
def load_params_csv_simple(csv_path: str | Path) -> dict[str, str]:
    """Load parameters from CSV and store in session state.

    Also runs migration to update old defaults (e.g., skip_if_exists -> True).
    """
    path = Path(csv_path)
    # Run migration to update old defaults before loading
    if path.exists():
        migrate_params_csv(path)
    params = load_params_csv(path)
    st.session_state["params"] = params
    st.session_state["params_csv_path"] = path
    st.session_state["_params_widget_reload_required"] = True
    return params


def save_params_csv_simple(csv_path: str | Path | None = None) -> None:
    """Save current params dict to CSV.

    The params dict is maintained by set_param() — every widget change calls
    set_param which updates the dict.  This function simply writes it to disk
    in DEFAULT_PARAMS order.  No session_state merge is needed because
    set_param already keeps the dict current.
    """
    if csv_path is None:
        csv_path = get_params_csv_path()
    else:
        csv_path = Path(csv_path)

    params = get_params()

    # Save in DEFAULT_PARAMS order ONLY - no custom params appended
    params_rows = []
    for param_def in DEFAULT_PARAMS:
        name = param_def["Parameter"]
        params_rows.append(
            {
                "Parameter": name,
                "Value": params.get(name, param_def.get("Value", "")),
                "Stage": param_def.get("Stage", "general"),
                "Description": param_def.get("Description", ""),
            }
        )

    # Preserve plugin_* parameter rows (written by plugin UI via set_param).
    # These must survive re-saves so CLI headless mode can read them.
    default_keys = {p["Parameter"] for p in DEFAULT_PARAMS}
    for key, value in sorted(params.items()):
        if key.startswith("plugin_") and key not in default_keys:
            params_rows.append(
                {
                    "Parameter": key,
                    "Value": value,
                    "Stage": "plugins",
                    "Description": "",
                }
            )

    st.session_state["params"] = params
    save_params_csv(csv_path, params_rows)
