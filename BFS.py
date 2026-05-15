#!/usr/bin/env python
"""
BFS 2.0: Refactored Streamlit Application

Complete 3D nuclei segmentation pipeline with all stages:
- Load Data (file selection, scene/timepoint selection)
- Denoise (Cellpose 3 subprocess in separate conda env)
- Segment (Cellpose 4 with full parameter support)
- Features (GPU measurements - extracted BEFORE tracking)
- Track (GPU-accelerated nucleus tracking - uses features for classification-assisted tracking)
- Visualize (Napari viewer)

Pipeline Order: Preprocess → Segment → Features → Track → Postprocess → Visualize

NOTE: Features are extracted BEFORE tracking to enable phenotype classification
(e.g., identifying mitotic cells) that can inform tracking decisions.

Sequential pipeline execution with progress tracking and error handling.
"""

import os
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

# Refactored BFS2 modules
from bfs2.preprocessing import denoise_cp3, parse_timepoint_range
from bfs2.visualization import discover_channels, discover_positions

# Optional imports
try:
    import importlib.util
    BIOIO_AVAILABLE = importlib.util.find_spec("bioio") is not None
except Exception:
    BIOIO_AVAILABLE = False

# ==================== PARAMETER MANAGEMENT ====================

PARAMS_COLUMNS = ["Parameter", "Value", "Stage", "Description"]


def load_params_csv(csv_path: Path) -> dict[str, str]:
    """Load parameters from CSV file."""
    params = {}
    if not csv_path.exists():
        return params
    # Use keep_default_na=False to prevent "None" string from being parsed as NaN
    df = pd.read_csv(csv_path, keep_default_na=False, na_values=[''])
    for _, row in df.iterrows():
        value = row["Value"]
        # Handle NaN/None values as empty strings
        if pd.isna(value):
            value = ""
        else:
            value = str(value).strip()
        params[str(row["Parameter"]).strip()] = value
    return params


def save_params_csv(csv_path: Path, params_rows: list[dict[str, str]]) -> None:
    """Save parameters to CSV with timestamped backup."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(params_rows, columns=PARAMS_COLUMNS)
    df.to_csv(csv_path, index=False)
    # Timestamped snapshot
    try:
        ts_name = f"{csv_path.stem}_{datetime.now():%Y%m%d_%H%M%S}{csv_path.suffix}"
        ts_path = csv_path.parent / ts_name
        df.to_csv(ts_path, index=False)
    except Exception:
        pass


def update_params_in_csv(csv_path: Path, updates: dict[str, str], remove_prefix: str = None) -> None:
    """Update specific parameters in CSV without rewriting entire file.

    Parameters
    ----------
    csv_path : Path
        Path to processing_parameters.csv
    updates : Dict[str, str]
        Dictionary of parameter names and new values to update/add
    remove_prefix : str, optional
        If provided, removes all parameters starting with this prefix before adding updates
        (useful for clearing old ch0_name, ch1_name, etc. when loading new dataset)
    """
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path)

    # Remove old parameters with prefix if specified
    if remove_prefix:
        import re
        # Only remove parameters matching ch0_name, ch1_name, ch2_name, etc.
        # NOT channels_to_process or other ch* parameters
        pattern = re.compile(rf'^{re.escape(remove_prefix)}\d+_name$')
        df = df[~df['Parameter'].apply(lambda x: bool(pattern.match(str(x))))]

    # Update or add new parameters
    for param_name, new_value in updates.items():
        mask = df['Parameter'] == param_name
        if mask.any():
            df.loc[mask, 'Value'] = new_value
        else:
            # Add new parameter if doesn't exist
            new_row = pd.DataFrame([{
                'Parameter': param_name,
                'Value': new_value,
                'Stage': 'io',
                'Description': f'Auto-detected: {param_name}'
            }])
            df = pd.concat([df, new_row], ignore_index=True)

    save_params_csv(csv_path, df.to_dict(orient='records'))


def get_param(params: dict[str, str], name: str, default: Any) -> Any:
    """Get parameter with type conversion."""
    if name not in params:
        return default
    val = params[name]
    try:
        if isinstance(default, bool):
            return str(val).lower() in ("true", "1", "yes")
        if isinstance(default, int):
            return int(val)
        if isinstance(default, float):
            return float(val)
        return val
    except Exception:
        return default


def default_params_rows() -> list[dict[str, str]]:
    """Create default parameter rows organized by processing execution order."""
    return [
        # ==================== 1. LOAD DATA ====================
        {"Parameter": "raw", "Value": "", "Stage": "io", "Description": "Path to raw image file or directory"},
        {"Parameter": "input_mode", "Value": "Single Path", "Stage": "io", "Description": "Input mode: 'Single Path' or 'CSV File of Paths'"},
        {"Parameter": "project_root", "Value": "", "Stage": "io", "Description": "Root folder for outputs (set from UI)"},
        {"Parameter": "scene", "Value": "", "Stage": "io", "Description": "Scene selection (name, index, range, or 'all')"},
        {"Parameter": "tp_range", "Value": "", "Stage": "io", "Description": "Timepoint range (e.g., '1-10' or '5')"},
        {"Parameter": "nuclei_channel_index", "Value": "0", "Stage": "io", "Description": "Nuclei channel index (e.g., 0 for DAPI)"},
        {"Parameter": "cyto_channel_index", "Value": "1", "Stage": "io", "Description": "Cytoplasm channel index (e.g., 1 for GFP)"},
        {"Parameter": "debug_mode", "Value": "False", "Stage": "general", "Description": "Enable verbose debug logging to console"},

        # Channel Metadata (extracted from raw source file - added dynamically)
        {"Parameter": "channel_count", "Value": "0", "Stage": "io", "Description": "Number of channels in raw data (auto-detected)"},
        # Note: ch0_name, ch1_name, ch2_name etc. are added dynamically in Load Data
        # Only creates rows for channels that exist (no empty placeholder rows)

        # ==================== CROP SETTINGS ====================
        {"Parameter": "crop_enabled", "Value": "False", "Stage": "load_data", "Description": "Enable test cropping for faster testing"},
        {"Parameter": "crop_percentage", "Value": "20", "Stage": "load_data", "Description": "Crop percentage (10-50%)"},
        {"Parameter": "crop_xy_only", "Value": "True", "Stage": "load_data", "Description": "Crop XY only (True) or all dimensions (False)"},
        {"Parameter": "crop_remove_zero_padding", "Value": "False", "Stage": "load_data", "Description": "Remove zero-padded border voxels before test cropping"},
        {"Parameter": "crop_z_min", "Value": "0", "Stage": "load_data", "Description": "Crop Z minimum"},
        {"Parameter": "crop_z_max", "Value": "0", "Stage": "load_data", "Description": "Crop Z maximum"},
        {"Parameter": "crop_y_min", "Value": "0", "Stage": "load_data", "Description": "Crop Y minimum"},
        {"Parameter": "crop_y_max", "Value": "0", "Stage": "load_data", "Description": "Crop Y maximum"},
        {"Parameter": "crop_x_min", "Value": "0", "Stage": "load_data", "Description": "Crop X minimum"},
        {"Parameter": "crop_x_max", "Value": "0", "Stage": "load_data", "Description": "Crop X maximum"},

        # ==================== 2. PREPROCESSING ====================
        {"Parameter": "save_raw", "Value": "False", "Stage": "preprocessing", "Description": "Save raw TIFFs during Raw Extraction (ND2/CZI → TIFF conversion only). Does NOT affect denoise."},

        # Black Reference Subtraction (15 params)
        {"Parameter": "blackref_enabled", "Value": "False", "Stage": "preprocessing", "Description": "Enable black reference / fixed offset correction"},
        {"Parameter": "blackref_mode", "Value": "image", "Stage": "preprocessing", "Description": "Correction mode: 'image' (BR subtraction) or 'offset' (fixed pixel offset)"},
        {"Parameter": "blackref_pixel_offset", "Value": "100", "Stage": "preprocessing", "Description": "Fixed pixel offset value (used when blackref_mode=offset)"},
        {"Parameter": "blackref_auto_detect", "Value": "True", "Stage": "preprocessing", "Description": "Auto-detect BR files with '_BR' suffix"},
        {"Parameter": "blackref_nd2_pattern", "Value": "*_BR*", "Stage": "preprocessing", "Description": "BR file glob pattern for auto-detection"},
        {"Parameter": "blackref_manual_ch0", "Value": "", "Stage": "preprocessing", "Description": "Manual BR path for channel C0 (if auto_detect=False)"},
        {"Parameter": "blackref_manual_ch1", "Value": "", "Stage": "preprocessing", "Description": "Manual BR path for channel C1 (if auto_detect=False)"},
        {"Parameter": "blackref_manual_ch2", "Value": "", "Stage": "preprocessing", "Description": "Manual BR path for channel C2 (if auto_detect=False)"},
        {"Parameter": "blackref_save_projections", "Value": "True", "Stage": "preprocessing", "Description": "Save median-projected BR images for QC"},
        {"Parameter": "blackref_glob", "Value": "**/*.tif*", "Stage": "preprocessing", "Description": "Glob pattern for raw TIFF files to process (use **/*.tif* for recursive subdirectory search)"},
        {"Parameter": "blackref_workers", "Value": "8", "Stage": "preprocessing", "Description": "Number of parallel workers for BR subtraction"},
        {"Parameter": "blackref_bigtiff", "Value": "True", "Stage": "preprocessing", "Description": "Use BigTIFF format for output files"},
        {"Parameter": "blackref_compression", "Value": "zlib", "Stage": "preprocessing", "Description": "Compression method: zlib|lzw|none"},
        {"Parameter": "blackref_compresslevel", "Value": "6", "Stage": "preprocessing", "Description": "Compression level (1-9 for zlib)"},

        # Z-Attenuation & Photobleaching Correction (21 params)
        {"Parameter": "zatt_enabled", "Value": "False", "Stage": "preprocessing", "Description": "Enable z-attenuation & photobleaching correction"},
        {"Parameter": "zatt_channels", "Value": "", "Stage": "preprocessing", "Description": "Comma-separated list of channel names to process (empty = all channels)"},
        {"Parameter": "zatt_use_gpu", "Value": "True", "Stage": "preprocessing", "Description": "Use GPU acceleration (CuPy)"},
        {"Parameter": "zatt_apply_gain", "Value": "True", "Stage": "preprocessing", "Description": "Apply gain corrections"},
        {"Parameter": "zatt_z_model", "Value": "exp", "Stage": "preprocessing", "Description": "Z-attenuation model: exp|ma|none"},
        {"Parameter": "zatt_z_fit_auto", "Value": "max_hi", "Stage": "preprocessing", "Description": "Z fit start detection: none|max_hi|max_stat"},
        {"Parameter": "zatt_z_boost_min_auto", "Value": "fit_start", "Stage": "preprocessing", "Description": "Z boost region: none|max_hi|max_stat|fit_start"},
        {"Parameter": "zatt_time_model", "Value": "auto", "Stage": "preprocessing", "Description": "Time model: auto|exp|ma|none (auto selects best fit)"},
        {"Parameter": "zatt_time_window", "Value": "7", "Stage": "preprocessing", "Description": "Moving average window for time smoothing"},
        {"Parameter": "zatt_time_edge_trim", "Value": "3", "Stage": "preprocessing", "Description": "Frames to trim from start/end for robust fitting"},
        {"Parameter": "zatt_time_auto_exp_margin", "Value": "0.98", "Stage": "preprocessing", "Description": "Auto-selection margin (0.98 = exp must be 2% better)"},
        {"Parameter": "zatt_max_gain", "Value": "10.0", "Stage": "preprocessing", "Description": "Maximum allowed gain factor"},
        {"Parameter": "zatt_boost_only_z", "Value": "True", "Stage": "preprocessing", "Description": "Only boost (never attenuate) along Z"},
        {"Parameter": "zatt_boost_only_t", "Value": "True", "Stage": "preprocessing", "Description": "Only boost (never attenuate) over time"},
        {"Parameter": "zatt_target_percentile", "Value": "60.0", "Stage": "preprocessing", "Description": "Target percentile for normalization"},
        {"Parameter": "zatt_workers", "Value": "2", "Stage": "preprocessing", "Description": "Number of parallel workers"},
        {"Parameter": "zatt_z_chunk", "Value": "32", "Stage": "preprocessing", "Description": "Z-chunk size for memory efficiency"},
        {"Parameter": "zatt_prepass_fast", "Value": "True", "Stage": "preprocessing", "Description": "Use fast prepass with spatial subsampling"},
        {"Parameter": "zatt_xy_stride", "Value": "16", "Stage": "preprocessing", "Description": "XY subsampling stride for prepass"},
        {"Parameter": "zatt_save_plots", "Value": "True", "Stage": "preprocessing", "Description": "Save diagnostic plots to QC_Diagnostics/Normalization_QC.pdf"},
        {"Parameter": "zatt_save_fits", "Value": "True", "Stage": "preprocessing", "Description": "Save time fit parameters to QC_Diagnostics/ CSVs"},
        {"Parameter": "zatt_save_z_fits", "Value": "True", "Stage": "preprocessing", "Description": "Save Z fit parameters to QC_Diagnostics/ CSVs"},

        # Cellpose 3 Denoising
        {"Parameter": "denoise_enabled", "Value": "True", "Stage": "denoise", "Description": "Run CP3 denoising"},
        {"Parameter": "denoise_input_source", "Value": "Auto (use preprocessing chain)", "Stage": "denoise", "Description": "Auto (use preprocessing chain)|Raw (no preprocessing)|Fixed Offset Corrected|Attenuation Corrected|Fixed Offset + Attenuation Corrected"},
        {"Parameter": "denoise_skip_if_exists", "Value": "False", "Stage": "denoise", "Description": "Skip denoising if output already exists"},
        {"Parameter": "denoise_method", "Value": "Dynamic Rescaling", "Stage": "denoise", "Description": "Dynamic Rescaling|Constant Rescaling"},
        {"Parameter": "denoise_norm", "Value": "percentile", "Stage": "denoise", "Description": "Normalization: none|minmax|percentile"},
        {"Parameter": "denoise_p_low", "Value": "1.0", "Stage": "denoise", "Description": "Lower percentile"},
        {"Parameter": "denoise_p_high", "Value": "99.0", "Stage": "denoise", "Description": "Upper percentile"},
        {"Parameter": "denoise_max_workers", "Value": "4", "Stage": "denoise", "Description": "Max parallel workers"},
        {"Parameter": "denoise_file_workers", "Value": "2", "Stage": "denoise", "Description": "File I/O workers"},
        {"Parameter": "denoise_channels", "Value": "0", "Stage": "denoise", "Description": "Channels to denoise (0 or 0,1 or all)"},
        {"Parameter": "denoise_black_offset", "Value": "100", "Stage": "denoise", "Description": "Camera pixel offset (100 for 1x1 binning without BR; AUTO-SET TO 0 when BR enabled)"},
        {"Parameter": "denoise_eval_mode", "Value": "slice", "Stage": "denoise", "Description": "Evaluation mode: slice|3d"},
        {"Parameter": "const_raw_max", "Value": "2000", "Stage": "denoise", "Description": "Raw max (constant mode)"},
        {"Parameter": "const_p99", "Value": "8000", "Stage": "denoise", "Description": "99th percentile (constant mode)"},
        {"Parameter": "const_out_min", "Value": "0", "Stage": "denoise", "Description": "Output min (constant mode)"},
        {"Parameter": "const_out_max", "Value": "65535", "Stage": "denoise", "Description": "Output max (constant mode)"},
        {"Parameter": "cp3_python", "Value": "", "Stage": "denoise", "Description": "CP3 Python executable path"},
        {"Parameter": "cp3_env_name", "Value": "cellpose3", "Stage": "denoise", "Description": "CP3 Conda environment name"},
        {"Parameter": "denoise_batch_workers", "Value": "1", "Stage": "denoise", "Description": "Number of files to process in parallel (batch mode only)"},

        # Raw Extraction
        {"Parameter": "raw_workers", "Value": "8", "Stage": "preprocessing", "Description": "Number of parallel workers for raw extraction"},
        {"Parameter": "raw_skip_if_exists", "Value": "False", "Stage": "preprocessing", "Description": "Skip raw extraction if output already exists"},

        # Skip-If-Exists Controls
        {"Parameter": "blackref_skip_if_exists", "Value": "False", "Stage": "preprocessing", "Description": "Skip black reference if output already exists"},
        {"Parameter": "zatt_skip_if_exists", "Value": "False", "Stage": "preprocessing", "Description": "Skip z-attenuation if output already exists"},

        # ==================== 3. SEGMENT ====================
        # Input Selection (NEW: dropdown-based preprocessing selection for ablation testing)
        {"Parameter": "seg_input_source", "Value": "Raw Denoised", "Stage": "segment", "Description": "Input source: Raw (no preprocessing)|Raw Denoised|Black Ref Subtracted|Black Ref Subtracted Denoised|Black Ref + Attenuation Corrected|Black Ref + Attenuation + Denoised"},
        # Segment - Core Settings
        {"Parameter": "seg_model_nuc", "Value": "", "Stage": "segment", "Description": "Cellpose nuclei model path"},
        {"Parameter": "seg_model_cyto", "Value": "", "Stage": "segment", "Description": "Cellpose cytoplasm model path"},
        {"Parameter": "seg_workers", "Value": "6", "Stage": "segment", "Description": "Max workers"},
        {"Parameter": "seg_downsample", "Value": "2", "Stage": "segment", "Description": "Downsample factor"},
        {"Parameter": "seg_method", "Value": "2d_stitched", "Stage": "segment", "Description": "2d_stitched|3d_flows|both"},
        {"Parameter": "seg_batch_size", "Value": "32", "Stage": "segment", "Description": "Cellpose batch size"},
        # Segment - Input Channel Configuration
        {"Parameter": "seg_multichannel_input", "Value": "True", "Stage": "segment", "Description": "Enable multichannel input"},
        {"Parameter": "seg_input_channel_handling", "Value": "select", "Stage": "segment", "Description": "Input channel handling: select|composite"},
        {"Parameter": "seg_input_channel_axis", "Value": "1", "Stage": "segment", "Description": "Input channel axis (0=Z, 1=C, 2=T)"},
        {"Parameter": "seg_input_channel_index", "Value": "1", "Stage": "segment", "Description": "Input channel index for selection mode"},
        {"Parameter": "seg_composite_channel_axis", "Value": "1", "Stage": "segment", "Description": "Composite channel axis"},
        {"Parameter": "seg_roi_source", "Value": "channel", "Stage": "segment", "Description": "ROI source: channel|composite"},
        {"Parameter": "seg_roi_source_channel_index", "Value": "1", "Stage": "segment", "Description": "ROI source channel index"},
        {"Parameter": "seg_cyto_channel_index", "Value": "0", "Stage": "segment", "Description": "Cytoplasm channel index"},
        {"Parameter": "seg_nuclei_channel_index", "Value": "1", "Stage": "segment", "Description": "Nuclei channel index"},
        # Segment - Cellpose Parameters
        {"Parameter": "seg_flow_threshold", "Value": "0.4", "Stage": "segment", "Description": "Flow error threshold"},
        {"Parameter": "seg_cellprob_threshold", "Value": "0.0", "Stage": "segment", "Description": "Cell probability threshold"},
        {"Parameter": "seg_flow3d_smooth", "Value": "2.0", "Stage": "segment", "Description": "3D flow smoothing factor"},
        {"Parameter": "seg_min_size", "Value": "1000", "Stage": "segment", "Description": "Minimum object size (voxels)"},
        {"Parameter": "anisotropy_ratio", "Value": "", "Stage": "segment", "Description": "Z/XY anisotropy ratio - REQUIRED: extracted from raw file metadata in Load Data"},
        # Segment - Segmentation Modes
        {"Parameter": "seg_run_nuclei", "Value": "True", "Stage": "segment", "Description": "Run nuclei segmentation"},
        {"Parameter": "seg_run_cyto", "Value": "True", "Stage": "segment", "Description": "Run cytoplasm segmentation"},
        {"Parameter": "seg_filter_cyto_by_nuclei", "Value": "True", "Stage": "segment", "Description": "Filter cytoplasm by nuclei masks"},
        # Segment - Main Features
        {"Parameter": "seg_roi_enable", "Value": "True", "Stage": "segment", "Description": "Enable ROI detection"},
        {"Parameter": "seg_gpu_roi", "Value": "True", "Stage": "segment", "Description": "GPU ROI detection"},
        {"Parameter": "seg_enable_merged", "Value": "True", "Stage": "segment", "Description": "Enable merged nuclei detection"},
        {"Parameter": "seg_obj_filtering", "Value": "True", "Stage": "segment", "Description": "Object filtering"},
        # ROI Detection Parameters
        {"Parameter": "seg_roi_timeout", "Value": "15", "Stage": "segment", "Description": "ROI detection timeout (seconds)"},
        {"Parameter": "seg_roi_min_size", "Value": "5000", "Stage": "segment", "Description": "ROI minimum size (voxels)"},
        {"Parameter": "seg_roi_threshold_method", "Value": "robust", "Stage": "segment", "Description": "robust|otsu|percentile|manual"},
        {"Parameter": "seg_roi_percentile_value", "Value": "95.0", "Stage": "segment", "Description": "ROI percentile threshold value"},
        {"Parameter": "seg_roi_padding", "Value": "1,10,10", "Stage": "segment", "Description": "ROI padding (z,y,x)"},
        {"Parameter": "seg_roi_skip_first", "Value": "True", "Stage": "segment", "Description": "Skip first Z slice in ROI detection"},
        {"Parameter": "seg_roi_top_z_include_margin", "Value": "2", "Stage": "segment", "Description": "Top Z include margin"},
        {"Parameter": "seg_save_roi_visualization", "Value": "True", "Stage": "segment", "Description": "Save ROI visualization"},
        {"Parameter": "seg_save_roi_binary_mask", "Value": "True", "Stage": "segment", "Description": "Save ROI binary mask"},
        {"Parameter": "seg_roi_viz_every_n", "Value": "1", "Stage": "segment", "Description": "Visualize ROI every N timepoints"},
        {"Parameter": "seg_skip_roi_if_slow", "Value": "False", "Stage": "segment", "Description": "Skip ROI if detection is slow"},
        # Multi-ROI Configuration
        {"Parameter": "seg_multi_roi_enable", "Value": "True", "Stage": "segment", "Description": "Enable multi-ROI (multi-colony)"},
        {"Parameter": "seg_multi_roi_max_components", "Value": "6", "Stage": "segment", "Description": "Max ROI components"},
        {"Parameter": "seg_multi_roi_min_gap_vox", "Value": "0", "Stage": "segment", "Description": "Min gap between ROIs (voxels)"},
        {"Parameter": "seg_multi_roi_open_radius", "Value": "1", "Stage": "segment", "Description": "ROI morphological open radius"},
        # ROI Temporal Smoothing
        {"Parameter": "seg_roi_temporal_smoothing", "Value": "True", "Stage": "segment", "Description": "Enable ROI temporal smoothing"},
        {"Parameter": "seg_roi_smoothing_window", "Value": "5", "Stage": "segment", "Description": "ROI temporal smoothing window"},
        # 2D Stitched Preprocessing
        {"Parameter": "seg_stitch_stretch_method", "Value": "Percentile Stretch", "Stage": "segment", "Description": "Contrast stretch method (2D)"},
        {"Parameter": "seg_stitch_enable_percentile_stretch", "Value": "True", "Stage": "segment", "Description": "Enable percentile stretch (2D)"},
        {"Parameter": "seg_stitch_percentile_low", "Value": "1.0", "Stage": "segment", "Description": "Percentile low (2D)"},
        {"Parameter": "seg_stitch_percentile_high", "Value": "90.0", "Stage": "segment", "Description": "Percentile high (2D)"},
        {"Parameter": "seg_stitch_noise_floor_enable", "Value": "False", "Stage": "segment", "Description": "Enable auto noise floor (2D)"},
        {"Parameter": "seg_stitch_noise_floor_scale", "Value": "2.0", "Stage": "segment", "Description": "Noise floor scale (2D)"},
        {"Parameter": "seg_stitch_noise_floor_min", "Value": "0", "Stage": "segment", "Description": "Noise floor minimum (2D)"},
        {"Parameter": "seg_stitch_minmax_auto", "Value": "True", "Stage": "segment", "Description": "Use automatic min/max (2D)"},
        {"Parameter": "seg_stitch_minmax_min", "Value": "0", "Stage": "segment", "Description": "Fixed min value (2D)"},
        {"Parameter": "seg_stitch_minmax_max", "Value": "65535", "Stage": "segment", "Description": "Fixed max value (2D)"},
        {"Parameter": "seg_stitch_norm3d", "Value": "True", "Stage": "segment", "Description": "3D normalization (2D)"},
        {"Parameter": "seg_stitch_invert", "Value": "False", "Stage": "segment", "Description": "Invert image (2D)"},
        {"Parameter": "seg_stitch_smooth_radius", "Value": "0", "Stage": "segment", "Description": "Smooth radius (2D)"},
        {"Parameter": "seg_stitch_sharpen_radius", "Value": "0", "Stage": "segment", "Description": "Sharpen radius (2D)"},
        {"Parameter": "seg_stitch_tile_norm_blocksize", "Value": "0", "Stage": "segment", "Description": "Tile norm blocksize (2D)"},
        {"Parameter": "seg_stitch_tile_norm_smooth3d", "Value": "0", "Stage": "segment", "Description": "Tile norm smooth 3D (2D)"},
        # 3D Flows Preprocessing
        {"Parameter": "seg_flow_stretch_method", "Value": "Percentile Stretch", "Stage": "segment", "Description": "Contrast stretch method (3D)"},
        {"Parameter": "seg_flow_enable_percentile_stretch", "Value": "True", "Stage": "segment", "Description": "Enable percentile stretch (3D)"},
        {"Parameter": "seg_flow_percentile_low", "Value": "1.0", "Stage": "segment", "Description": "Percentile low (3D)"},
        {"Parameter": "seg_flow_percentile_high", "Value": "90.0", "Stage": "segment", "Description": "Percentile high (3D)"},
        {"Parameter": "seg_flow_noise_floor_enable", "Value": "False", "Stage": "segment", "Description": "Enable auto noise floor (3D)"},
        {"Parameter": "seg_flow_noise_floor_scale", "Value": "2.0", "Stage": "segment", "Description": "Noise floor scale (3D)"},
        {"Parameter": "seg_flow_noise_floor_min", "Value": "0", "Stage": "segment", "Description": "Noise floor minimum (3D)"},
        {"Parameter": "seg_flow_minmax_auto", "Value": "True", "Stage": "segment", "Description": "Use automatic min/max (3D)"},
        {"Parameter": "seg_flow_minmax_min", "Value": "0", "Stage": "segment", "Description": "Fixed min value (3D)"},
        {"Parameter": "seg_flow_minmax_max", "Value": "65535", "Stage": "segment", "Description": "Fixed max value (3D)"},
        {"Parameter": "seg_flow_norm3d", "Value": "True", "Stage": "segment", "Description": "3D normalization (3D)"},
        {"Parameter": "seg_flow_invert", "Value": "False", "Stage": "segment", "Description": "Invert image (3D)"},
        {"Parameter": "seg_flow_smooth_radius", "Value": "0", "Stage": "segment", "Description": "Smooth radius (3D)"},
        {"Parameter": "seg_flow_sharpen_radius", "Value": "0", "Stage": "segment", "Description": "Sharpen radius (3D)"},
        {"Parameter": "seg_flow_tile_norm_blocksize", "Value": "0", "Stage": "segment", "Description": "Tile norm blocksize (3D)"},
        {"Parameter": "seg_flow_tile_norm_smooth3d", "Value": "0", "Stage": "segment", "Description": "Tile norm smooth 3D (3D)"},
        # Merged Nuclei Detection
        {"Parameter": "seg_merged_volume_threshold", "Value": "2.0", "Stage": "segment", "Description": "Merged volume threshold"},
        {"Parameter": "seg_merged_z_peak_threshold", "Value": "2", "Stage": "segment", "Description": "Merged Z peak threshold"},
        {"Parameter": "seg_merged_score_threshold", "Value": "0.4", "Stage": "segment", "Description": "Merged score threshold"},
        {"Parameter": "seg_merged_smoothing_sigma", "Value": "1.0", "Stage": "segment", "Description": "Merged smoothing sigma"},
        {"Parameter": "seg_merged_peak_height_ratio", "Value": "0.15", "Stage": "segment", "Description": "Merged peak height ratio"},
        {"Parameter": "seg_merged_peak_prominence_ratio", "Value": "0.1", "Stage": "segment", "Description": "Merged peak prominence ratio"},
        {"Parameter": "seg_merged_peak_distance", "Value": "4", "Stage": "segment", "Description": "Merged peak min distance"},
        {"Parameter": "seg_merged_padding", "Value": "1,1,1", "Stage": "segment", "Description": "Merged padding (z,y,x)"},
        {"Parameter": "seg_merged_min_overlap_ratio", "Value": "0.5", "Stage": "segment", "Description": "Merged min overlap ratio"},
        {"Parameter": "seg_save_merged_analysis", "Value": "True", "Stage": "segment", "Description": "Save merged analysis results"},
        {"Parameter": "seg_save_merged_crops", "Value": "True", "Stage": "segment", "Description": "Save merged nuclei crops"},
        {"Parameter": "seg_reseg_batch_size", "Value": "16", "Stage": "segment", "Description": "Re-segmentation batch size"},
        # Merged Nuclei Crop Preprocessing
        {"Parameter": "seg_enable_crop_preprocessing", "Value": "True", "Stage": "segment", "Description": "Enable crop preprocessing"},
        {"Parameter": "seg_crop_normalize", "Value": "True", "Stage": "segment", "Description": "Crop normalization"},
        {"Parameter": "seg_crop_norm3d", "Value": "True", "Stage": "segment", "Description": "Crop 3D normalization"},
        {"Parameter": "seg_crop_invert", "Value": "False", "Stage": "segment", "Description": "Crop invert"},
        {"Parameter": "seg_crop_percentile_low", "Value": "1.0", "Stage": "segment", "Description": "Crop percentile low"},
        {"Parameter": "seg_crop_percentile_high", "Value": "90.0", "Stage": "segment", "Description": "Crop percentile high"},
        {"Parameter": "seg_crop_sharpen_radius", "Value": "0", "Stage": "segment", "Description": "Crop sharpen radius"},
        {"Parameter": "seg_crop_smooth_radius", "Value": "0", "Stage": "segment", "Description": "Crop smooth radius"},
        {"Parameter": "seg_crop_tile_norm_blocksize", "Value": "0", "Stage": "segment", "Description": "Crop tile norm blocksize"},
        {"Parameter": "seg_crop_tile_norm_smooth3d", "Value": "0", "Stage": "segment", "Description": "Crop tile norm smooth 3D"},
        # Object Filtering
        {"Parameter": "seg_min_z_slices", "Value": "4", "Stage": "segment", "Description": "Minimum Z slices per object"},
        {"Parameter": "seg_min_object_volume", "Value": "5000", "Stage": "segment", "Description": "Minimum object volume"},
        {"Parameter": "seg_use_gpu_filtering", "Value": "True", "Stage": "segment", "Description": "Use GPU for object filtering"},
        # Performance Optimization
        {"Parameter": "seg_resize_method", "Value": "nearest", "Stage": "segment", "Description": "nearest|bilinear|bicubic"},
        {"Parameter": "seg_save_individual_slices", "Value": "False", "Stage": "segment", "Description": "Save individual Z slices"},
        {"Parameter": "seg_save_3d_masks", "Value": "True", "Stage": "segment", "Description": "Save 3D segmentation masks"},
        {"Parameter": "seg_write_async", "Value": "True", "Stage": "segment", "Description": "Asynchronous I/O writing"},
        {"Parameter": "seg_io_max_workers", "Value": "2", "Stage": "segment", "Description": "Max I/O worker threads"},
        # Debug Configuration
        {"Parameter": "seg_verbose_logging", "Value": "True", "Stage": "segment", "Description": "Enable verbose logging"},
        {"Parameter": "seg_debug_mode", "Value": "False", "Stage": "segment", "Description": "Enable debug mode"},
        {"Parameter": "seg_save_preprocess_crops", "Value": "False", "Stage": "segment", "Description": "Save preprocessed crops for debugging"},
        {"Parameter": "seg_save_preprocess_seg_crops", "Value": "False", "Stage": "segment", "Description": "Save segmentation masks at preprocessed crop resolution"},

        # ==================== 4. FEATURES ====================
        # GPU Metrics & Calibration
        {"Parameter": "feat_gpu_metrics", "Value": "gpu_volume,int_mean", "Stage": "features", "Description": "GPU metrics: gpu_volume,int_mean,int_std,etc."},
        {"Parameter": "voxel_xy_um", "Value": "", "Stage": "features", "Description": "XY voxel size (um) - REQUIRED: extracted from raw file metadata in Load Data"},
        {"Parameter": "voxel_z_um", "Value": "", "Stage": "features", "Description": "Z voxel size (um) - REQUIRED: extracted from raw file metadata in Load Data"},
        # Input Selection
        {"Parameter": "feat_channels", "Value": "0", "Stage": "features", "Description": "Channels to measure (0 or 0,1)"},
        {"Parameter": "feat_mask_pattern", "Value": "*_tracked.tif", "Stage": "features", "Description": "Mask file pattern"},
        # Timepoint Range
        {"Parameter": "feat_t_start", "Value": "0", "Stage": "features", "Description": "Start timepoint (0-based index)"},
        {"Parameter": "feat_t_stop", "Value": "auto", "Stage": "features", "Description": "Stop timepoint (auto=all)"},
        # Performance & Parallelism
        {"Parameter": "feat_workers", "Value": "2", "Stage": "features", "Description": "CPU worker processes"},
        {"Parameter": "feat_gpu_slots", "Value": "2", "Stage": "features", "Description": "Concurrent GPU slots"},
        {"Parameter": "feat_prefetch", "Value": "16", "Stage": "features", "Description": "Prefetch queue size"},
        {"Parameter": "feat_channels_threads", "Value": "1", "Stage": "features", "Description": "Threads per channel"},
        # GPU Configuration
        {"Parameter": "feat_gpu_mode", "Value": "auto", "Stage": "features", "Description": "GPU mode: auto|0,1,2|none"},
        {"Parameter": "feat_require_gpu", "Value": "True", "Stage": "features", "Description": "Require GPU availability"},
        # Normalization
        {"Parameter": "feat_norm", "Value": "none", "Stage": "features", "Description": "Normalization: none|minmax|percentile"},
        # Input Source & Compartments
        {"Parameter": "feat_input_source", "Value": "Auto (use latest preprocessing)", "Stage": "features", "Description": "Preprocessing input source folder"},
        {"Parameter": "feat_compartments", "Value": "nuclei", "Stage": "features", "Description": "Compartments to measure: nuclei|nuclei_seg|whole_cell|whole_cell_seg|cytoplasm (comma-separated)"},
        {"Parameter": "feat_mask_pattern_nuclei", "Value": "*_tracked.tif", "Stage": "features", "Description": "Mask file pattern for tracked nuclei"},
        {"Parameter": "feat_mask_pattern_nuclei_seg", "Value": "*_cp_masks.tif", "Stage": "features", "Description": "Mask file pattern for nuclei segmentation masks"},
        {"Parameter": "feat_mask_pattern_cyto", "Value": "*_cyto.tif", "Stage": "features", "Description": "Mask file pattern for tracked cytoplasm"},
        {"Parameter": "feat_mask_pattern_cyto_seg", "Value": "*_cyto.tif", "Stage": "features", "Description": "Mask file pattern for cytoplasm segmentation masks"},
        # Output
        {"Parameter": "feat_out_csv_name", "Value": "features.csv", "Stage": "features", "Description": "Output CSV filename"},
        # CellProfiler Measurements
        {"Parameter": "cp_enable_intensity", "Value": "False", "Stage": "features", "Description": "CP: Intensity measurements"},
        {"Parameter": "cp_enable_sizeshape", "Value": "False", "Stage": "features", "Description": "CP: Size & shape measurements"},
        {"Parameter": "cp_enable_texture", "Value": "False", "Stage": "features", "Description": "CP: Texture (Haralick) measurements"},
        {"Parameter": "cp_enable_granularity", "Value": "False", "Stage": "features", "Description": "CP: Granularity measurements"},
        {"Parameter": "cp_enable_radial_distribution", "Value": "False", "Stage": "features", "Description": "CP: Radial distribution"},
        {"Parameter": "cp_enable_radial_zernikes", "Value": "False", "Stage": "features", "Description": "CP: Radial Zernike moments"},
        {"Parameter": "cp_enable_zernike", "Value": "False", "Stage": "features", "Description": "CP: Zernike shape features"},
        {"Parameter": "cp_enable_ferret", "Value": "False", "Stage": "features", "Description": "CP: Feret diameter"},
        {"Parameter": "cp_enable_pearson", "Value": "False", "Stage": "features", "Description": "CP: Pearson correlation"},
        {"Parameter": "cp_enable_manders", "Value": "False", "Stage": "features", "Description": "CP: Manders coefficients"},
        {"Parameter": "cp_enable_costes", "Value": "False", "Stage": "features", "Description": "CP: Costes correlation"},
        {"Parameter": "cp_enable_rwc", "Value": "False", "Stage": "features", "Description": "CP: Rank weighted colocalization"},
        {"Parameter": "cp_enable_overlap", "Value": "False", "Stage": "features", "Description": "CP: Object overlap"},
        {"Parameter": "cp_enable_neighbors", "Value": "False", "Stage": "features", "Description": "CP: Object neighbors"},
        {"Parameter": "cp_use_gpu", "Value": "True", "Stage": "features", "Description": "CP: Use GPU acceleration for cp_measure (requires CuPy)"},

        # ==================== 5. TRACK ====================
        # Basic Tracking
        {"Parameter": "track_method", "Value": "hybrid", "Stage": "track", "Description": "overlap|hungarian|hybrid"},
        {"Parameter": "track_search_radius", "Value": "auto", "Stage": "track", "Description": "Search radius (auto or pixels)"},
        {"Parameter": "track_max_tracking_distance", "Value": "50.0", "Stage": "track", "Description": "Maximum distance for tracking (pixels)"},
        {"Parameter": "track_cost_weights", "Value": "0.7,0.2,0.1", "Stage": "track", "Description": "Cost weights [distance,area,shape]"},
        {"Parameter": "track_mitosis_detection", "Value": "True", "Stage": "track", "Description": "Enable mitosis detection"},
        {"Parameter": "track_gap_closing", "Value": "True", "Stage": "track", "Description": "Enable gap closing"},
        {"Parameter": "track_max_gap", "Value": "3", "Stage": "track", "Description": "Maximum gap length to close"},
        {"Parameter": "track_min_track_length", "Value": "2", "Stage": "track", "Description": "Minimum track length to keep"},
        # Output/Visualization
        {"Parameter": "track_save_visualization", "Value": "True", "Stage": "track", "Description": "Save tracking visualization"},
        {"Parameter": "track_save_data", "Value": "True", "Stage": "track", "Description": "Save tracking data (JSON/Pickle)"},
        {"Parameter": "track_save_csv", "Value": "True", "Stage": "track", "Description": "Save tracking CSV for analysis"},
        # Processing
        {"Parameter": "track_max_workers", "Value": "4", "Stage": "track", "Description": "Concurrent worker threads"},
        {"Parameter": "track_verbose_logging", "Value": "True", "Stage": "track", "Description": "Enable verbose logging"},
        {"Parameter": "track_debug_mode", "Value": "False", "Stage": "track", "Description": "Enable debug output"},
        # I/O and Solver
        {"Parameter": "track_async_io", "Value": "True", "Stage": "track", "Description": "Overlap I/O with compute"},
        {"Parameter": "track_io_workers", "Value": "2", "Stage": "track", "Description": "Threads for async I/O"},
        {"Parameter": "track_solver_time_limit", "Value": "0.1", "Stage": "track", "Description": "CP-SAT solver time limit (seconds)"},
        {"Parameter": "track_global_window", "Value": "0", "Stage": "track", "Description": "K-frame global window (0=disabled)"},
        # Plausibility and Distance Gating
        {"Parameter": "track_max_jump_factor", "Value": "1.8", "Stage": "track", "Description": "Max 3D jump factor × avg diameter"},
        {"Parameter": "track_max_z_step", "Value": "None", "Stage": "track", "Description": "Max Z step per frame (None=disabled)"},
        # Note: track uses anisotropy_ratio from segment step (single source of truth)
        {"Parameter": "track_dist_weight_in_cost", "Value": "0.02", "Stage": "track", "Description": "Distance weight in cost (1-IoU+w*d/R)"},
        {"Parameter": "track_min_overlap_fraction", "Value": "0.20", "Stage": "track", "Description": "Min overlap fraction for match"},
        # Outlier Splitter
        {"Parameter": "track_split_on_outlier_step", "Value": "False", "Stage": "track", "Description": "Split tracks on outlier steps"},
        {"Parameter": "track_outlier_k_sigma", "Value": "4.0", "Stage": "track", "Description": "K-sigma threshold for outliers"},
        # Post-Filter
        {"Parameter": "track_post_filter", "Value": "False", "Stage": "track", "Description": "Enable post-filtering"},
        {"Parameter": "track_post_filter_batch_size", "Value": "1000", "Stage": "track", "Description": "Post-filter batch size"},
        {"Parameter": "track_post_filter_min_track_len", "Value": "3", "Stage": "track", "Description": "Post-filter min track length"},
        {"Parameter": "track_post_filter_early_tp", "Value": "10", "Stage": "track", "Description": "Post-filter early timepoint threshold"},
        {"Parameter": "track_post_filter_max_dpf", "Value": "30.0", "Stage": "track", "Description": "Post-filter max displacement per frame"},
        {"Parameter": "track_post_filter_max_total", "Value": "150.0", "Stage": "track", "Description": "Post-filter max total displacement"},
        {"Parameter": "track_post_filter_max_area_cv", "Value": "0.5", "Stage": "track", "Description": "Post-filter max area CV"},
        {"Parameter": "track_post_filter_max_disp_cv", "Value": "2.5", "Stage": "track", "Description": "Post-filter max displacement CV"},
        # Cytoplasm Relabeling
        {"Parameter": "track_relabel_cyto", "Value": "False", "Stage": "track", "Description": "Relabel cytoplasm masks with tracked nuclei IDs"},
        {"Parameter": "track_nuc_cell_enforcement", "Value": "shave", "Stage": "track", "Description": "Enforce nuclei-cell boundaries: none|shave|expand"},

        # ==================== 6. PIPELINE STAGES ====================
        # NOTE: Features runs BEFORE Track to enable classification-assisted tracking
        {"Parameter": "pipeline_run_preprocess", "Value": "True", "Stage": "pipeline", "Description": "Run preprocessing chain (Black Ref → Attenuation → Denoise)"},
        {"Parameter": "pipeline_run_segment", "Value": "True", "Stage": "pipeline", "Description": "Run segmentation"},
        {"Parameter": "pipeline_run_features", "Value": "True", "Stage": "pipeline", "Description": "Run feature extraction (before tracking)"},
        {"Parameter": "pipeline_run_classify", "Value": "False", "Stage": "pipeline", "Description": "Run classification (apply trained model to all cells, before tracking)"},
        {"Parameter": "pipeline_run_track", "Value": "True", "Stage": "pipeline", "Description": "Run tracking (after classification, can use phenotype predictions)"},
        {"Parameter": "pipeline_run_postprocess", "Value": "False", "Stage": "pipeline", "Description": "Run postprocessing (OME-Zarr conversion)"},
        {"Parameter": "pipeline_postprocess_convert", "Value": "True", "Stage": "pipeline", "Description": "Postprocess: Convert to OME-Zarr"},
        {"Parameter": "pipeline_postprocess_network_copy", "Value": "False", "Stage": "pipeline", "Description": "Postprocess: Copy to network"},
        {"Parameter": "pipeline_postprocess_manifest", "Value": "False", "Stage": "pipeline", "Description": "Postprocess: Generate manifest"},
        {"Parameter": "pipeline_run_visualize", "Value": "False", "Stage": "pipeline", "Description": "Run visualization"},
    ]


def ensure_default_params(csv_path: Path) -> dict[str, str]:
    """Ensure default parameters exist and load them."""
    if not csv_path.exists():
        save_params_csv(csv_path, default_params_rows())
    return load_params_csv(csv_path)


def update_params_csv(csv_path: Path, updates: dict[str, str], stage_hint: str | None = None) -> dict[str, str]:
    """Update parameters in CSV."""
    if csv_path.exists():
        # Use keep_default_na=False to prevent empty strings from being parsed as NaN
        df = pd.read_csv(csv_path, keep_default_na=False, na_values=[''])
    else:
        df = pd.DataFrame(columns=PARAMS_COLUMNS)

    present = set(df["Parameter"]) if "Parameter" in df else set()
    rows = []

    for _, row in df.iterrows():
        p = str(row["Parameter"]).strip()
        if p in updates:
            # Use the update value directly instead of modifying the row
            value = str(updates[p])
        else:
            # Handle NaN/None values as empty strings to prevent "nan" in output
            value = row["Value"]
            if pd.isna(value):
                value = ""
            else:
                value = str(value).strip()
        rows.append({
            "Parameter": p,
            "Value": value,
            "Stage": row.get("Stage", stage_hint or ""),
            "Description": row.get("Description", "")
        })

    for p, v in updates.items():
        if p not in present:
            rows.append({
                "Parameter": p,
                "Value": str(v),
                "Stage": stage_hint or "",
                "Description": ""
            })

    save_params_csv(csv_path, rows)
    return load_params_csv(csv_path)


# ==================== METADATA HELPERS ====================

@st.cache_resource(ttl=600, show_spinner=False)
def get_cached_bioimage(raw_path: str, scene: str = ""):
    """
    Get cached BioImage object for a file path and scene.
    Uses cache_resource since BioImage objects are not picklable but can be reused.
    This saves ~1 second per preview by reusing the S3 connection.

    Args:
        raw_path: File path (local or URL)
        scene: Scene identifier (index or name) to invalidate cache when scene changes
    """
    if not BIOIO_AVAILABLE:
        return None

    try:
        from bioio import BioImage

        # If raw_path is a directory, check if it's zarr or resolve to first ND2/CZI file
        actual_path = raw_path
        if safe_is_dir(raw_path):
            # First check if this is a zarr directory
            if is_zarr_directory(raw_path):
                # Check if this is an OME-Zarr resolution level - if so, use parent
                actual_path = get_zarr_parent_if_resolution_level(raw_path)
                print(f"Zarr directory detected: {os.path.basename(actual_path)}")
            else:
                # Not zarr, look for ND2/CZI files
                nd2_files = safe_glob(raw_path, "*.nd2")
                czi_files = safe_glob(raw_path, "*.czi")

                if nd2_files:
                    actual_path = nd2_files[0]
                    print(f"Directory detected. Using first ND2 file: {os.path.basename(actual_path)}")
                elif czi_files:
                    actual_path = czi_files[0]
                    print(f"Directory detected. Using first CZI file: {os.path.basename(actual_path)}")
                else:
                    print("✗ Directory contains no ND2/CZI/Zarr files")
                    return None

        print(f"⚡ Creating new BioImage object for: {actual_path[:60]}... (scene: {scene})")
        bio = BioImage(actual_path)

        # Set scene if provided (skip if "all" or empty)
        if scene and scene != "all":
            try:
                scene_idx = int(scene)
                print(f"  Setting scene to: {scene_idx}")
                bio.set_scene(scene_idx)
            except (ValueError, TypeError) as e:
                print(f"  ⚠️  Could not set scene '{scene}': {e}")
        elif scene == "all":
            print("  Scene set to 'all' - using default scene behavior")

        print("✓ BioImage cached and ready to reuse")
        return bio
    except Exception as e:
        print(f"✗ Failed to create BioImage: {e}")
        return None

@st.cache_data(ttl=600, show_spinner=False)
def get_cached_preview_slice(raw_path: str, timepoint: int, channel: int, z_slice: int, scene: str = "", _cache_version: int = 3):
    """
    Cache computed preview slices for instant repeated viewing.

    Args:
        raw_path: File path
        timepoint: Timepoint index
        channel: Channel index
        z_slice: Z slice index (-1 for max projection)
        scene: Scene identifier
        _cache_version: Internal version to invalidate cache (v2: rechunking optimization)

    Returns:
        2D numpy array or None
    """
    try:
        import time
        t_start = time.perf_counter()

        bio = get_cached_bioimage(raw_path, scene)
        if bio is None:
            return None
        t_bioimage = time.perf_counter()

        print(f"🔄 Computing slice: T={timepoint}, C={channel}, Z={z_slice if z_slice >= 0 else 'max'}, Scene={scene}")

        # Debug: Check current scene
        try:
            current_scene = bio.current_scene
            print(f"   BioImage current_scene: {current_scene}")
        except Exception:
            print("   BioImage current_scene: <not available>")

        # Get lazy dask array
        lazy_vol = bio.get_image_dask_data("ZYX", T=timepoint, C=channel)
        t_lazy = time.perf_counter()

        # Debug: Show lazy array info
        print(f"   Lazy array: shape={lazy_vol.shape}, chunks={lazy_vol.chunksize}, dtype={lazy_vol.dtype}")

        # Compute the requested slice
        if z_slice == -1:
            # Max projection - rechunk to read entire Z-stack in one network request
            lazy_vol.shape[0]
            time.perf_counter()

            # Try parallel reading with threading
            print("   Computing max projection with parallel I/O (4 threads)...")
            print(f"   Chunks: {lazy_vol.chunksize}, Shape: {lazy_vol.shape}")

            # Compute max projection with threaded scheduler for parallel I/O
            t_compute_start = time.perf_counter()
            result = lazy_vol.max(axis=0).compute(scheduler='threads', num_workers=4)
            t_compute = time.perf_counter()
            print(f"   ⏱️  Max projection compute: {(t_compute - t_compute_start)*1000:.1f}ms")
        else:
            # Single slice - original chunking is fine (1, 2048, 2048)
            t_compute_start = time.perf_counter()
            result = lazy_vol[z_slice].compute()
            t_compute = time.perf_counter()
            print(f"   ⏱️  Single slice compute: {(t_compute - t_compute_start)*1000:.1f}ms")

        t_total = time.perf_counter()
        print(f"✓ Slice cached: shape {result.shape}, dtype {result.dtype}")
        print(f"   Timing breakdown: BioImage={((t_bioimage-t_start)*1000):.1f}ms, Lazy={((t_lazy-t_bioimage)*1000):.1f}ms, Compute={((t_compute-t_compute_start)*1000):.1f}ms, Total={((t_total-t_start)*1000):.1f}ms")
        return result
    except Exception as e:
        print(f"✗ Failed to get cached preview slice: {e}")
        return None

@st.cache_data(ttl=300, show_spinner=False)
def get_bio_metadata(raw_path: str) -> dict[str, Any]:
    """Get bioio metadata with caching."""
    try:
        if not raw_path or not BIOIO_AVAILABLE:
            return {}

        # Check if file exists (only for local paths, not URLs)
        if not is_url_path(raw_path) and not safe_path_exists(raw_path):
            return {}

        # Use the extract_metadata function for comprehensive metadata extraction
        from bfs2.io import extract_metadata
        meta_obj = extract_metadata(raw_path)

        print(f"DEBUG get_bio_metadata: meta_obj.channel_names = {meta_obj.channel_names}")
        print(f"DEBUG get_bio_metadata: meta_obj.n_channels = {meta_obj.n_channels}")

        # Convert to dict with pixel sizes
        # Extract num_z from shape and dims
        num_z = 1
        num_channels = meta_obj.n_channels
        num_timepoints = meta_obj.n_timepoints
        if 'Z' in meta_obj.dims:
            z_idx = meta_obj.dims.index('Z')
            num_z = meta_obj.shape[z_idx]

        # Convert channel_names to a plain list to ensure consistency
        channel_names_list = list(meta_obj.channel_names) if meta_obj.channel_names else []

        result = {
            "file_type": meta_obj.file_type,
            "scenes": meta_obj.scene_names,
            "n_scenes": meta_obj.n_scenes,
            "channels": channel_names_list,
            "num_channels": num_channels,
            "num_timepoints": num_timepoints,
            "num_z": num_z,
            "shape": meta_obj.shape,
            "dims": meta_obj.dims,
            "voxel_size_x_um": meta_obj.voxel_size_x_um,
            "voxel_size_y_um": meta_obj.voxel_size_y_um,
            "voxel_size_z_um": meta_obj.voxel_size_z_um,
            "anisotropy_ratio": round(meta_obj.voxel_size_z_um / meta_obj.voxel_size_x_um, 3),
        }

        print(f"DEBUG get_bio_metadata: Returning dict with channels = {result['channels']}")
        return result
    except Exception as e:
        import traceback
        print(f"ERROR in get_bio_metadata: {e}")
        print(traceback.format_exc())
        return {}




# ==================== BATCH PROCESSING HELPERS ====================

def is_url_path(path: str) -> bool:
    """Check if a path is a URL (HTTP/HTTPS/S3)."""
    path_lower = str(path).lower()
    return path_lower.startswith(('http://', 'https://', 's3://'))


def is_unc_path(path: str) -> bool:
    """
    Detect UNC paths (Windows network shares).

    UNC paths start with \\\\ (e.g., \\\\server\\share\\path)

    Args:
        path: Path string to check

    Returns:
        True if path is a UNC path, False otherwise
    """
    path_str = str(path)
    return path_str.startswith(r'\\') or path_str.startswith('//')


def safe_path_exists(path: str) -> bool:
    """
    Check if path exists - works with UNC paths in Python 3.13.

    Python 3.13 has a regression where pathlib.Path().exists() returns False
    for UNC network paths even when they're accessible. Use os.path.exists()
    for UNC paths as a workaround.

    Args:
        path: Path to check (local or UNC)

    Returns:
        True if path exists, False otherwise
    """
    if is_unc_path(path):
        return os.path.exists(path)  # os.path works, pathlib doesn't
    return Path(path).exists()


def safe_is_dir(path: str) -> bool:
    """
    Check if path is a directory - works with UNC paths in Python 3.13.

    Python 3.13 has a regression where pathlib.Path().is_dir() returns False
    for UNC network paths even when they're accessible directories.

    Args:
        path: Path to check (local or UNC)

    Returns:
        True if path is a directory, False otherwise
    """
    if is_unc_path(path):
        return os.path.isdir(path)
    return Path(path).is_dir()


def safe_is_file(path: str) -> bool:
    """
    Check if path is a file - works with UNC paths in Python 3.13.

    Python 3.13 has a regression where pathlib.Path().is_file() returns False
    for UNC network paths even when they're accessible files.

    Args:
        path: Path to check (local or UNC)

    Returns:
        True if path is a file, False otherwise
    """
    if is_unc_path(path):
        return os.path.isfile(path)
    return Path(path).is_file()


def is_zarr_directory(path: str) -> bool:
    """
    Check if a directory is a zarr dataset by looking for .zarray files.

    Zarr datasets are directories containing .zarray metadata files.
    This function searches for .zarray files anywhere in the directory tree,
    enabling flexible detection of zarr datasets regardless of directory naming.

    Args:
        path: Path to check (local or UNC)

    Returns:
        True if directory contains .zarray files (is a zarr dataset), False otherwise
    """
    if not safe_path_exists(path) or not safe_is_dir(path):
        return False

    # Search for .zarray files in the directory tree
    try:
        if is_unc_path(path):
            # Use os.walk for UNC paths
            for _root, _dirs, files in os.walk(path):
                if '.zarray' in files:
                    return True
        else:
            # Use pathlib for local paths
            zarr_files = list(Path(path).rglob('.zarray'))
            if zarr_files:
                return True
    except Exception:
        # If we can't read the directory, it's not a valid zarr
        return False

    return False


def get_zarr_parent_if_resolution_level(path: str) -> str:
    """
    Check if path is an OME-Zarr resolution level (e.g., '0/', '1/') and return parent if so.

    OME-Zarr multiscale pyramids have resolution levels as subdirectories:
    data.zarr/          <- Parent OME-Zarr (has .zattrs with multiscales metadata)
        0/              <- Resolution level (has .zarray)
        1/              <- Resolution level

    BioImage needs the parent directory, not the resolution level.

    Args:
        path: Path to check

    Returns:
        Parent directory if path is a resolution level, otherwise original path
    """
    if not safe_path_exists(path) or not safe_is_dir(path):
        return path

    try:
        # Check if this directory is a numeric resolution level (0, 1, 2, etc.)
        dir_name = os.path.basename(path.rstrip('/\\'))

        # OME-Zarr resolution levels are typically named '0', '1', '2', etc.
        if dir_name.isdigit():
            parent_path = os.path.dirname(path)

            # Check if parent has .zattrs or .zgroup (OME-Zarr indicators)
            # and if current dir has .zarray (resolution level indicator)
            if is_unc_path(path):
                parent_has_zattrs = os.path.exists(os.path.join(parent_path, '.zattrs'))
                parent_has_zgroup = os.path.exists(os.path.join(parent_path, '.zgroup'))
                current_has_zarray = os.path.exists(os.path.join(path, '.zarray'))
            else:
                parent_has_zattrs = (Path(parent_path) / '.zattrs').exists()
                parent_has_zgroup = (Path(parent_path) / '.zgroup').exists()
                current_has_zarray = (Path(path) / '.zarray').exists()

            # If parent has OME-Zarr metadata and current has .zarray, this is a resolution level
            if (parent_has_zattrs or parent_has_zgroup) and current_has_zarray:
                print(f"Detected OME-Zarr resolution level '{dir_name}'. Using parent: {parent_path}")
                return parent_path
    except Exception as e:
        print(f"Warning: Could not check for OME-Zarr parent: {e}")

    return path


def safe_glob(directory: str, pattern: str, recursive: bool = False) -> list:
    """
    Glob that works with UNC paths in Python 3.13.

    Python 3.13 has issues with Path.glob() on UNC paths. Use os.walk
    as a fallback for UNC paths.

    Args:
        directory: Directory to search
        pattern: Pattern to match (e.g., "*.nd2")
        recursive: If True, search recursively

    Returns:
        List of matching file paths as strings
    """
    import fnmatch

    if is_unc_path(directory):
        # Use os.walk for UNC paths
        matches = []
        if recursive:
            for root, dirs, files in os.walk(directory):
                for filename in files:
                    if fnmatch.fnmatch(filename, pattern):
                        matches.append(os.path.join(root, filename))
                # Also check directories for zarr
                for dirname in dirs:
                    if fnmatch.fnmatch(dirname, pattern):
                        matches.append(os.path.join(root, dirname))
        else:
            # Non-recursive: just list the directory
            try:
                for item in os.listdir(directory):
                    if fnmatch.fnmatch(item, pattern):
                        full_path = os.path.join(directory, item)
                        matches.append(full_path)
            except Exception:
                pass
        return matches
    else:
        # Use pathlib for local paths
        dir_path = Path(directory)
        if recursive:
            return [str(p) for p in dir_path.rglob(pattern)]
        else:
            return [str(p) for p in dir_path.glob(pattern)]


def safe_basename(path: str) -> str:
    """
    Get filename from path - works with UNC paths in Python 3.13.

    Python 3.13 has issues with Path().name on UNC paths.

    Args:
        path: File path (local or UNC)

    Returns:
        Filename (last component of path)
    """
    if is_unc_path(path):
        return os.path.basename(path)
    return Path(path).name


def sanitize_output_dirname(filepath: str) -> str:
    """
    Generate a sanitized directory name from a source file path.

    Examples:
        '3500006256_19_raw_converted.ome.zarr' -> '3500006256_19_raw_converted'
        '/path/to/file.nd2' -> 'file'
        'https://s3.amazonaws.com/.../file.ome.zarr' -> 'file'

    Args:
        filepath: Source file path or URL

    Returns:
        Sanitized directory name (filename without extensions)
    """
    # Extract filename from path or URL
    path_obj = Path(filepath)
    filename = path_obj.name

    # Remove all extensions (handles .ome.zarr, .ome.tiff, etc.)
    while '.' in filename:
        filename, _ = filename.rsplit('.', 1)

    # Sanitize for filesystem (replace special chars with underscores)
    import re
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', filename)

    return sanitized


def scan_segment_directories(project_root: Path) -> list[tuple[str, str]]:
    """
    Scan project_root for existing segmentation output directories.

    Returns list of (human_readable_name, directory_name) tuples.
    Only includes directories that actually exist.

    Directory pattern: {preproc_name}_{seg_method}
    Examples: "Raw_Denoised_2d_stitched", "FixedOffsetCorrected_AttenuationCorrected_3d_flows"

    Args:
        project_root: Project root directory path

    Returns:
        List of (display_name, directory_name) tuples for existing segment directories
    """
    segment_dirs = []

    # Define preprocessing options (from segmentation tab)
    preproc_options = {
        "Raw": "Raw (no preprocessing)",
        "Raw_Denoised": "Raw Denoised",
        "FixedOffsetCorrected": "Fixed Offset Corrected",
        "FixedOffsetCorrected_Denoised": "Fixed Offset Corrected Denoised",
        "FixedOffsetCorrected_AttenuationCorrected": "Fixed Offset + Attenuation Corrected",
        "FixedOffsetCorrected_AttenuationCorrected_Denoised": "Fixed Offset + Attenuation + Denoised",
        "BROffsetCorrected": "Black Ref Subtracted",
        "BROffsetCorrected_Denoised": "Black Ref Subtracted Denoised",
        "BROffsetCorrected_AttenuationCorrected": "Black Ref + Attenuation Corrected",
        "BROffsetCorrected_AttenuationCorrected_Denoised": "Black Ref + Attenuation + Denoised",
    }

    # Add cropped versions
    preproc_options_with_crop = {}
    for folder_name, display_name in preproc_options.items():
        preproc_options_with_crop[folder_name] = display_name
        preproc_options_with_crop[f"{folder_name}_Crop"] = f"{display_name} (Cropped)"

    # Segmentation methods
    seg_methods = ["2d_stitched", "3d_flows", "both"]

    # Scan for existing directories
    if not project_root.exists():
        return segment_dirs

    for preproc_name, preproc_display in preproc_options_with_crop.items():
        for seg_method in seg_methods:
            dir_name = f"{preproc_name}_{seg_method}"
            dir_path = project_root / dir_name

            if dir_path.exists() and dir_path.is_dir():
                # Create human-readable display name
                display_name = f"{preproc_display} → {seg_method}"
                segment_dirs.append((display_name, dir_name))

            # Also check for tracked versions
            tracked_dir_name = f"{preproc_name}_{seg_method}_tracked"
            tracked_dir_path = project_root / tracked_dir_name

            if tracked_dir_path.exists() and tracked_dir_path.is_dir():
                # Create human-readable display name for tracked version
                display_name = f"{preproc_display} → {seg_method} (tracked)"
                segment_dirs.append((display_name, tracked_dir_name))

    # Sort by display name for better UI
    segment_dirs.sort(key=lambda x: x[0])

    return segment_dirs


def scan_preprocessing_directories(project_root: Path) -> list[tuple[str, str]]:
    """
    Scan project_root for existing preprocessing output directories.

    Returns list of (human_readable_name, directory_name) tuples.
    Only includes directories that actually exist.

    Used for feature extraction input source selection.

    Args:
        project_root: Project root directory path

    Returns:
        List of (display_name, directory_name) tuples for existing preprocessing directories
    """
    preproc_dirs = []

    # Define preprocessing options
    preproc_options = {
        "Raw": "Raw (no preprocessing)",
        "Raw_Denoised": "Raw Denoised",
        "FixedOffsetCorrected": "Fixed Offset Corrected",
        "FixedOffsetCorrected_Denoised": "Fixed Offset Corrected Denoised",
        "FixedOffsetCorrected_AttenuationCorrected": "Fixed Offset + Attenuation Corrected",
        "FixedOffsetCorrected_AttenuationCorrected_Denoised": "Fixed Offset + Attenuation + Denoised",
        "BROffsetCorrected": "Black Ref Subtracted",
        "BROffsetCorrected_Denoised": "Black Ref Subtracted Denoised",
        "BROffsetCorrected_AttenuationCorrected": "Black Ref + Attenuation Corrected",
        "BROffsetCorrected_AttenuationCorrected_Denoised": "Black Ref + Attenuation + Denoised",
    }

    # Add cropped versions
    preproc_options_with_crop = {}
    for folder_name, display_name in preproc_options.items():
        preproc_options_with_crop[folder_name] = display_name
        preproc_options_with_crop[f"{folder_name}_Crop"] = f"{display_name} (Cropped)"

    # Scan for existing directories
    if not project_root.exists():
        return preproc_dirs

    for folder_name, display_name in preproc_options_with_crop.items():
        dir_path = project_root / folder_name

        if dir_path.exists() and dir_path.is_dir():
            # Check if it has actual content (TIFF files)
            has_content = any(dir_path.rglob("*.tif")) or any(dir_path.rglob("*.tiff"))
            if has_content:
                preproc_dirs.append((display_name, folder_name))

    # Sort by display name for better UI
    preproc_dirs.sort(key=lambda x: x[0])

    return preproc_dirs


def scan_directory_for_files(directory_path: str, params: dict = None) -> pd.DataFrame:
    """
    Scan a directory for supported image files and create a DataFrame.

    Args:
        directory_path: Path to directory to scan
        params: Optional dict of global parameters to auto-populate columns

    Returns:
        DataFrame with file paths, validation info, and auto-populated parameters
    """
    supported_extensions = [
        '.nd2', '.czi', '.ome.zarr', '.ome.tiff', '.ome.tif',
        '.tif', '.tiff', '.zarr'
    ]

    Path(directory_path)
    if not safe_path_exists(directory_path) or not safe_is_dir(directory_path):
        raise ValueError(f"Directory does not exist: {directory_path}")

    # First check if the directory itself is a zarr dataset
    # If so, return it as a single entry rather than scanning inside it
    # This handles the case where user provides a direct path to a zarr directory
    # (e.g., /data/zarr_timelapse/0/ which contains .zarray files)
    # IMPORTANT: TIFF folders won't have .zarray files, so they'll skip this and scan normally
    if is_zarr_directory(directory_path):
        # Check if this is an OME-Zarr resolution level (e.g., '0/') - if so, use parent
        zarr_path = get_zarr_parent_if_resolution_level(directory_path)

        # The input path itself is a zarr directory - return it as single dataset
        result_df = pd.DataFrame()
        result_df['path'] = [zarr_path]
        result_df['valid'] = True

        # Add default processing parameters (same logic as normal scan)
        if params:
            # Parse timepoint range
            tp_range_str = params.get('tp_range', '')
            if tp_range_str and tp_range_str.strip():
                from bfs2.preprocessing.denoise import parse_timepoint_range
                try:
                    tp_range = parse_timepoint_range(tp_range_str)
                    if tp_range:
                        result_df['tp_start'] = str(tp_range[0])
                        result_df['tp_end'] = str(tp_range[1])
                    else:
                        result_df['tp_start'] = ''
                        result_df['tp_end'] = ''
                except Exception:
                    # Invalid format, leave empty
                    result_df['tp_start'] = ''
                    result_df['tp_end'] = ''
            else:
                result_df['tp_start'] = ''
                result_df['tp_end'] = ''

            # Auto-populate channels
            channels = params.get('channels_to_process', '')
            result_df['channels'] = channels if channels and channels.strip() else ''

            # Auto-populate scenes
            scene_sel = params.get('scene', '')
            result_df['scenes'] = scene_sel if scene_sel and scene_sel.strip() else 'all'
        else:
            # No params provided, use empty defaults
            result_df['tp_start'] = ''
            result_df['tp_end'] = ''
            result_df['channels'] = ''
            result_df['scenes'] = 'all'

        return result_df

    # NOT a zarr directory - proceed with normal scanning inside the directory
    # (This preserves existing TIFF folder, ND2, CZI scanning behavior)
    # Find all supported files
    file_paths = []
    for ext in supported_extensions:
        # Use rglob for recursive search of common extensions, glob for special ones
        if ext in ['.ome.zarr', '.zarr']:
            # For zarr, look for directories with this suffix
            file_paths.extend(safe_glob(directory_path, f"*{ext}", recursive=False))
        else:
            # For regular files, search recursively
            file_paths.extend(safe_glob(directory_path, f"*{ext}", recursive=True))

    # Also scan for zarr directories (without .zarr extension in name)
    # Check all subdirectories to see if they contain .zarray files
    try:
        if is_unc_path(directory_path):
            # Use os.walk for UNC paths - only check immediate subdirectories
            subdirs = []
            for item in os.listdir(directory_path):
                item_path = os.path.join(directory_path, item)
                if os.path.isdir(item_path):
                    subdirs.append(item_path)
        else:
            # Use pathlib for local paths - only check immediate subdirectories
            subdirs = [str(p) for p in Path(directory_path).iterdir() if p.is_dir()]

        # Check each subdirectory to see if it's a zarr dataset
        for subdir in subdirs:
            # Skip directories already found by extension matching
            if not any(subdir.endswith(ext) for ext in ['.zarr', '.ome.zarr']):
                if is_zarr_directory(subdir):
                    file_paths.append(subdir)
    except Exception as e:
        # If directory listing fails, continue with what we found
        print(f"Warning: Could not scan for zarr directories: {e}")

    if not file_paths:
        raise ValueError(f"No supported files found in {directory_path}\nSupported formats: {', '.join(supported_extensions)}")

    # Sort paths for consistent ordering
    file_paths.sort()

    # Group timepoint TIFF files by base name
    # For folders with time-series TIFFs (e.g., H2B_T00000.tiff, H2B_T00001.tiff),
    # group them into a single dataset pointing to their parent directory
    grouped_paths = []
    tiff_groups = {}  # base_name -> (directory, [files])

    for filepath in file_paths:
        file_path_obj = Path(filepath)
        file_ext = file_path_obj.suffix.lower()

        # Check if this is a timepoint TIFF file
        if file_ext in ['.tif', '.tiff']:
            # Use the extract_timepoint_base_name logic
            import re
            stem = file_path_obj.stem
            timepoint_match = re.search(r'_[Tt]([Pp]|ime)?(\d+)$', stem)

            if timepoint_match:
                # This is a timepoint TIFF - extract base name
                base_name = re.sub(r'_[Tt]([Pp]|ime)?(\d+)$', '', stem)
                parent_dir = str(file_path_obj.parent)
                group_key = f"{parent_dir}|{base_name}"

                if group_key not in tiff_groups:
                    tiff_groups[group_key] = (parent_dir, base_name, [])
                tiff_groups[group_key][2].append(filepath)
            else:
                # Not a timepoint TIFF - add as individual file
                grouped_paths.append(filepath)
        else:
            # Non-TIFF file (ND2, CZI, etc.) - add as individual file
            grouped_paths.append(filepath)

    # Add grouped TIFF directories as single entries (pointing to parent directory)
    for _group_key, (parent_dir, _base_name, file_list) in tiff_groups.items():
        if len(file_list) > 1:
            # Multiple timepoint files - add directory as single entry
            grouped_paths.append(parent_dir)
        else:
            # Single file - add as individual
            grouped_paths.extend(file_list)

    # Remove duplicates while preserving order
    seen = set()
    unique_paths = []
    for path in grouped_paths:
        if path not in seen:
            seen.add(path)
            unique_paths.append(path)

    # Create DataFrame
    result_df = pd.DataFrame()
    result_df['path'] = unique_paths
    result_df['valid'] = True  # All found files are considered valid

    # Add default processing parameters (can be edited by user)
    # Auto-populate from global parameters if provided
    if params:
        # Parse timepoint range
        tp_range_str = params.get('tp_range', '')
        if tp_range_str and tp_range_str.strip():
            from bfs2.preprocessing.denoise import parse_timepoint_range
            try:
                tp_range = parse_timepoint_range(tp_range_str)
                if tp_range:
                    result_df['tp_start'] = str(tp_range[0])
                    result_df['tp_end'] = str(tp_range[1])
                else:
                    result_df['tp_start'] = ''
                    result_df['tp_end'] = ''
            except Exception:
                # Invalid format, leave empty
                result_df['tp_start'] = ''
                result_df['tp_end'] = ''
        else:
            result_df['tp_start'] = ''
            result_df['tp_end'] = ''

        # Auto-populate channels
        channels = params.get('channels_to_process', '')
        result_df['channels'] = channels if channels and channels.strip() else ''

        # Auto-populate scenes
        scene_sel = params.get('scene', '')
        result_df['scenes'] = scene_sel if scene_sel and scene_sel.strip() else 'all'
    else:
        # No params provided, use empty defaults
        result_df['tp_start'] = ''
        result_df['tp_end'] = ''
        result_df['channels'] = ''
        result_df['scenes'] = 'all'

    return result_df


def parse_csv_file_paths(csv_file) -> pd.DataFrame:
    """
    Parse uploaded CSV file and extract file paths.

    Expects CSV with 'File Path' column header.
    Optionally reads 'Scenes' column for per-file scene selection.

    Args:
        csv_file: Streamlit uploaded file object

    Returns:
        DataFrame with file paths, validation info, and scenes
    """
    try:
        df = pd.read_csv(csv_file)

        # Check for 'File Path' column
        if 'File Path' not in df.columns:
            raise ValueError("CSV must contain a 'File Path' column")

        # Create a clean dataframe with just the paths we need
        result_df = pd.DataFrame()
        result_df['path'] = df['File Path'].astype(str).str.strip()

        # Add validation column
        result_df['valid'] = result_df['path'].apply(
            lambda p: is_url_path(p) or safe_path_exists(p)
        )

        # Read Scenes column if present (for per-file scene selection)
        if 'Scenes' in df.columns:
            result_df['scenes'] = df['Scenes'].astype(str).str.strip()
        else:
            result_df['scenes'] = 'all'  # Default for backward compatibility

        # Read processing parameter columns if present (for per-file configuration)
        # Support both capitalized (as saved) and lowercase column names
        if 'Timepoint Start' in df.columns:
            result_df['tp_start'] = df['Timepoint Start'].astype(str).str.strip()
        elif 'tp_start' in df.columns:
            result_df['tp_start'] = df['tp_start'].astype(str).str.strip()
        else:
            result_df['tp_start'] = ''  # Empty = use global setting

        if 'Timepoint End' in df.columns:
            result_df['tp_end'] = df['Timepoint End'].astype(str).str.strip()
        elif 'tp_end' in df.columns:
            result_df['tp_end'] = df['tp_end'].astype(str).str.strip()
        else:
            result_df['tp_end'] = ''  # Empty = use global setting

        if 'Channels' in df.columns:
            result_df['channels'] = df['Channels'].astype(str).str.strip()
        elif 'channels' in df.columns:
            result_df['channels'] = df['channels'].astype(str).str.strip()
        else:
            result_df['channels'] = ''  # Empty = use global setting

        # Read crop columns if present
        crop_cols = [
            'crop_z_min', 'crop_z_max',
            'crop_y_min', 'crop_y_max',
            'crop_x_min', 'crop_x_max',
            'crop_use_specific_timepoint', 'crop_timepoint'
        ]
        for col in crop_cols:
            # Check for both exact name and Title Case version (e.g. Crop Z Min)
            title_col = col.replace('_', ' ').title()
            if title_col in df.columns:
                result_df[col] = df[title_col].astype(str).str.strip()
            elif col in df.columns:
                result_df[col] = df[col].astype(str).str.strip()
            else:
                result_df[col] = ''

        # Read crop columns if present
        crop_cols = [
            'crop_z_min', 'crop_z_max',
            'crop_y_min', 'crop_y_max',
            'crop_x_min', 'crop_x_max',
            'crop_use_specific_timepoint', 'crop_timepoint'
        ]
        for col in crop_cols:
            # Check for both exact name and Title Case version (e.g. Crop Z Min)
            title_col = col.replace('_', ' ').title()
            if title_col in df.columns:
                result_df[col] = df[title_col].astype(str).str.strip()
            elif col in df.columns:
                result_df[col] = df[col].astype(str).str.strip()
            else:
                result_df[col] = ''

        # Read 'selected' column if present (for checkbox selection persistence)
        if 'selected' in df.columns:
            # Handle boolean, string, or int values
            result_df['selected'] = df['selected'].apply(
                lambda x: str(x).lower() in ['true', '1', 'yes'] if pd.notna(x) else True
            )
        elif 'Selected' in df.columns:
            result_df['selected'] = df['Selected'].apply(
                lambda x: str(x).lower() in ['true', '1', 'yes'] if pd.notna(x) else True
            )
        else:
            # Default to selected=valid (select all valid paths)
            result_df['selected'] = result_df['valid']

        return result_df

    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {e}") from e


def save_dataset_csv(df: pd.DataFrame, csv_path: str) -> None:
    """
    Save dataset DataFrame to CSV with proper column names for re-import.

    The internal DataFrame uses lowercase column names (path, selected, etc.)
    but the CSV format uses capitalized names (File Path, Selected, etc.)
    for compatibility with parse_csv_file_paths().

    Parameters
    ----------
    df : pd.DataFrame
        Dataset DataFrame with columns like 'path', 'selected', 'scenes', etc.
    csv_path : str
        Path to save the CSV file
    """
    # Create a copy to avoid modifying original
    save_df = df.copy()

    # Define column name mappings (internal -> CSV format)
    column_renames = {
        'path': 'File Path',
        'selected': 'selected',  # Keep lowercase for boolean handling
        'valid': 'valid',
        'scenes': 'Scenes',
        'tp_start': 'Timepoint Start',
        'tp_end': 'Timepoint End',
        'channels': 'Channels',
        'crop_z_min': 'Crop Z Min',
        'crop_z_max': 'Crop Z Max',
        'crop_y_min': 'Crop Y Min',
        'crop_y_max': 'Crop Y Max',
        'crop_x_min': 'Crop X Min',
        'crop_x_max': 'Crop X Max',
        'crop_use_specific_timepoint': 'Crop Use Specific Timepoint',
        'crop_timepoint': 'Crop Timepoint',
    }

    # Rename columns that exist in the dataframe
    rename_map = {k: v for k, v in column_renames.items() if k in save_df.columns}
    save_df = save_df.rename(columns=rename_map)

    # Remove 'status' column if present (it's computed, not saved)
    if 'status' in save_df.columns:
        save_df = save_df.drop(columns=['status'])

    save_df.to_csv(csv_path, index=False)


def get_dataset_csv_data(df: pd.DataFrame) -> bytes:
    """
    Get dataset DataFrame as CSV bytes with proper column names for download.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset DataFrame with columns like 'path', 'selected', 'scenes', etc.

    Returns
    -------
    bytes
        UTF-8 encoded CSV data
    """
    import io
    buffer = io.StringIO()

    # Create a copy to avoid modifying original
    save_df = df.copy()

    # Define column name mappings (internal -> CSV format)
    column_renames = {
        'path': 'File Path',
        'selected': 'selected',
        'valid': 'valid',
        'scenes': 'Scenes',
        'tp_start': 'Timepoint Start',
        'tp_end': 'Timepoint End',
        'channels': 'Channels',
        'crop_z_min': 'Crop Z Min',
        'crop_z_max': 'Crop Z Max',
        'crop_y_min': 'Crop Y Min',
        'crop_y_max': 'Crop Y Max',
        'crop_x_min': 'Crop X Min',
        'crop_x_max': 'Crop X Max',
        'crop_use_specific_timepoint': 'Crop Use Specific Timepoint',
        'crop_timepoint': 'Crop Timepoint',
    }

    # Rename columns that exist in the dataframe
    rename_map = {k: v for k, v in column_renames.items() if k in save_df.columns}
    save_df = save_df.rename(columns=rename_map)

    # Remove 'status' column if present (it's computed, not saved)
    if 'status' in save_df.columns:
        save_df = save_df.drop(columns=['status'])

    save_df.to_csv(buffer, index=False)
    return buffer.getvalue().encode('utf-8')


def load_volume_for_preview(file_path: str, timepoint: int = 0, channel: int = 0):
    """
    Load a volume from a file for preview purposes using lazy dask loading.

    Args:
        file_path: Path to the image file (local or URL)
        timepoint: Timepoint index to load
        channel: Channel index to load

    Returns:
        numpy array with shape (Z, Y, X) or None if loading fails
    """
    try:
        import tifffile

        # Try BioImage first for better format support
        if BIOIO_AVAILABLE:
            try:
                # Use cached BioImage to save initialization time
                bio = get_cached_bioimage(file_path)
                if bio is None:
                    return None
                print(f"BioImage dims order: {bio.dims.order}, shape: {bio.shape}")

                # Use get_image_dask_data to get lazy dask array for specific T and C
                # This returns an out-of-memory dask array without loading anything
                print(f"Getting lazy dask array for T={timepoint}, C={channel}...")
                lazy_vol = bio.get_image_dask_data("ZYX", T=timepoint, C=channel)
                print(f"Lazy dask array shape: {lazy_vol.shape}, computing...")

                # Compute only this specific slice into memory
                vol = lazy_vol.compute()
                print(f"Computed volume shape: {vol.shape}, dtype: {vol.dtype}")
                return vol

            except Exception as e:
                print(f"BioImage load failed, trying tifffile: {e}")
                import traceback
                traceback.print_exc()

        # Fallback to tifffile for TIFF files
        if file_path.lower().endswith(('.tif', '.tiff')):
            vol = tifffile.imread(file_path)

            # Handle different TIFF formats
            if vol.ndim == 5:  # (T, C, Z, Y, X) or (T, Z, C, Y, X)
                if vol.shape[1] < vol.shape[2]:  # Likely (T, C, Z, Y, X)
                    vol = vol[timepoint, channel]
                else:  # Likely (T, Z, C, Y, X)
                    vol = vol[timepoint, :, channel]
            elif vol.ndim == 4:  # (T, Z, Y, X) or (Z, C, Y, X)
                if vol.shape[0] > 100:  # Likely timepoints in first dim
                    vol = vol[timepoint]
                elif vol.shape[1] < 10:  # Likely channels in second dim
                    vol = vol[:, channel]
            elif vol.ndim == 3:  # Already (Z, Y, X)
                pass

            return vol

    except Exception as e:
        print(f"Failed to load volume: {e}")
        import traceback
        traceback.print_exc()
        return None


def get_mid_slice_from_roi(volume: np.ndarray, params: dict[str, str] = None) -> tuple[np.ndarray, tuple[int, ...]]:
    """
    Use GPU ROI detection to find bounding box and extract mid-volume slice.

    Args:
        volume: 3D volume (Z, Y, X)
        params: Processing parameters (optional)

    Returns:
        Tuple of (mid_slice as 2D array, roi_coords as (z_min, z_max, y_min, y_max, x_min, x_max))
    """
    try:
        from bfs2.segmentation.roi_detection import detect_roi_gpu

        # Detect ROI using GPU (use default parameters)
        roi = detect_roi_gpu(volume)

        if roi is None:
            # Fallback to center slice if ROI detection fails
            mid_z = volume.shape[0] // 2
            return volume[mid_z], (0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2])

        z_min, z_max, y_min, y_max, x_min, x_max = roi

        # Calculate middle Z slice within ROI
        mid_z = (z_min + z_max) // 2

        # Extract slice and crop to ROI bounds in XY
        mid_slice = volume[mid_z, y_min:y_max, x_min:x_max]

        return mid_slice, roi

    except Exception as e:
        print(f"ROI detection failed, using center slice: {e}")
        import traceback
        traceback.print_exc()

        # Fallback to center slice
        mid_z = volume.shape[0] // 2
        return volume[mid_z], (0, volume.shape[0], 0, volume.shape[1], 0, volume.shape[2])


def normalize_for_display(img: np.ndarray, percentile_low: float = 1, percentile_high: float = 99) -> np.ndarray:
    """
    Normalize image for display using percentile scaling.

    Args:
        img: 2D image array
        percentile_low: Lower percentile for scaling
        percentile_high: Upper percentile for scaling

    Returns:
        Normalized image scaled to 0-255 uint8
    """
    if img.size == 0:
        return img

    p_low = np.percentile(img, percentile_low)
    p_high = np.percentile(img, percentile_high)

    if p_high > p_low:
        img_norm = np.clip((img - p_low) / (p_high - p_low), 0, 1)
    else:
        img_norm = np.zeros_like(img, dtype=np.float32)

    return (img_norm * 255).astype(np.uint8)


# ==================== PIPELINE STAGE RUNNERS ====================

def run_black_reference(raw: str, project_root: Path, params: dict[str, str]) -> str:
    """Run black reference subtraction or fixed pixel offset correction.

    Parameters
    ----------
    raw : str
        Input path (ND2/CZI/TIF/OME-ZARR file or directory of TIFFs)
    project_root : Path
        Project root directory
    params : Dict[str, str]
        Parameters dictionary

    Returns
    -------
    str
        Output directory path (BROffsetCorrected/ or FixedOffsetCorrected/ + crop suffix)
    """
    from bfs2.preprocessing.black_reference import run_black_reference_subtraction, run_pixel_offset_subtraction
    from bfs2.preprocessing.crop import get_crop_suffix
    from bfs2.preprocessing.raw_extraction import extract_scenes_to_tiff

    # Get mode
    blackref_mode = get_param(params, "blackref_mode", "image")

    # Append crop suffix if enabled
    suffix = get_crop_suffix(params)

    # Determine output folder name based on mode
    if blackref_mode == "offset":
        base_folder = "FixedOffsetCorrected"
    else:  # image mode
        base_folder = "BROffsetCorrected"

    out_dir = project_root / f"{base_folder}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Detect URLs and handle appropriately
    is_url = str(raw).lower().startswith(('http://', 'https://', 's3://'))

    if is_url:
        # Keep URLs as strings for BioImage
        raw_str = str(raw)
        # Extract filename from URL for display
        raw_display_name = str(raw).rstrip('/').split('/')[-1]
        # URLs are always raw format (OME-ZARR)
        is_raw_format = True
        file_suffix = '.zarr'
    else:
        # Local file/directory - convert to Path
        raw_path = Path(raw)
        raw_str = str(raw_path)
        raw_display_name = raw_path.name
        file_suffix = raw_path.suffix.lower()
        # Check if input is raw format (ND2/CZI/OME-ZARR) or TIFF directory
        # For black reference correction: Individual TIFF files should NOT be treated as "raw format"
        # because they should go through direct TIFF-to-TIFF processing to avoid adding _S0_C0_T#### suffixes
        is_raw_format = (
            file_suffix in ['.nd2', '.czi', '.zarr']
            # Note: Removed individual .tif/.tiff files from is_raw_format detection
            # so they go through run_pixel_offset_subtraction() instead of extract_scenes_to_tiff()
        )

    if is_raw_format:
        # Extract from raw format using new extraction module
        scenes = get_param(params, "scene", "all")

        if blackref_mode == "offset":
            # Fixed Pixel Offset mode
            offset_value = int(get_param(params, "blackref_pixel_offset", 100))
            st.info(f"📁 Fixed Pixel Offset Correction: {raw_display_name}")
            st.info(f"  Offset value: {offset_value}")

            extract_scenes_to_tiff(
                raw_path=raw_str,
                output_dir=out_dir,
                params=params,
                scenes=scenes,
                apply_offset=offset_value,
                br_image=None
            )
        else:
            # Black Reference Image mode
            st.info(f"📁 Black Reference Image Subtraction: {raw_display_name}")
            st.warning("⚠ Black Reference Image mode with raw ND2/CZI extraction not fully implemented yet.")
            st.info("Falling back to Fixed Pixel Offset mode for raw extraction.")

            # TODO: Implement BR image loading and subtraction
            # For now, fall back to offset mode
            offset_value = int(get_param(params, "blackref_pixel_offset", 100))

            extract_scenes_to_tiff(
                raw_path=raw_str,
                output_dir=out_dir,
                params=params,
                scenes=scenes,
                apply_offset=offset_value,
                br_image=None
            )
    else:
        # Input is TIFF file or TIFF directory - use direct TIFF-to-TIFF processing
        if blackref_mode == "offset":
            offset_value = int(get_param(params, "blackref_pixel_offset", 100))
            st.info(f"️ Fixed Pixel Offset Correction: {raw_display_name}")
            st.info(f"  Offset value: {offset_value}")

            # Determine input path: if single file, use parent directory
            if raw_path.is_file():
                # Single TIFF file - process parent directory containing all timepoint files
                input_path = str(raw_path.parent)
            else:
                # Directory of TIFFs
                input_path = raw

            run_pixel_offset_subtraction(
                in_path=input_path,
                out_path=str(out_dir),
                offset_value=offset_value,
                glob=get_param(params, "blackref_glob", "**/*.tif*"),
                workers=int(get_param(params, "blackref_workers", 8)),
                skip_if_exists=get_param(params, "blackref_skip_if_exists", False),
                bigtiff=get_param(params, "blackref_bigtiff", True),
                compression=get_param(params, "blackref_compression", "zlib"),
                compress_level=int(get_param(params, "blackref_compresslevel", 6))
            )
        else:
            # Black Reference Image Subtraction Mode
            blackref_auto_detect = get_param(params, "blackref_auto_detect", True)
            if isinstance(blackref_auto_detect, str):
                blackref_auto_detect = blackref_auto_detect.lower() == "true"

            st.info(f" Black Reference Image Subtraction: {raw_display_name}")

            # Determine input path: if single file, use parent directory
            if raw_path.is_file():
                # Single TIFF file - process parent directory containing all timepoint files
                input_path = str(raw_path.parent)
            else:
                # Directory of TIFFs
                input_path = raw

            if blackref_auto_detect:
                st.info(" Auto-detecting BR files (ND2/CZI/TIF with '_BR' suffix)...")
                run_black_reference_subtraction(
                    in_path=input_path,
                    out_path=str(out_dir),
                    br_auto_detect=True,
                    br_pattern=get_param(params, "blackref_nd2_pattern", "*_BR*"),
                    glob=get_param(params, "blackref_glob", "**/*.tif*"),
                    workers=int(get_param(params, "blackref_workers", 8)),
                    save_br_projections=get_param(params, "blackref_save_projections", True),
                    skip_if_exists=get_param(params, "blackref_skip_if_exists", False),
                    bigtiff=get_param(params, "blackref_bigtiff", True),
                    compression=get_param(params, "blackref_compression", "zlib"),
                    compress_level=int(get_param(params, "blackref_compresslevel", 6))
                )
            else:
                # Manual mode with per-channel paths
                manual_paths = {}
                for i in range(3):
                    path_param = get_param(params, f"blackref_manual_ch{i}", "")
                    if path_param:
                        manual_paths[f"C{i}"] = path_param

                if not manual_paths:
                    raise ValueError("Manual BR mode requires at least one channel path")

                st.info(f" Using manual BR paths: {list(manual_paths.keys())}")
                run_black_reference_subtraction(
                    in_path=input_path,
                    out_path=str(out_dir),
                    br_auto_detect=False,
                    br_manual_paths=manual_paths,
                    glob=get_param(params, "blackref_glob", "**/*.tif*"),
                    workers=int(get_param(params, "blackref_workers", 8)),
                    save_br_projections=get_param(params, "blackref_save_projections", True),
                    skip_if_exists=get_param(params, "blackref_skip_if_exists", False),
                    bigtiff=get_param(params, "blackref_bigtiff", True),
                    compression=get_param(params, "blackref_compression", "zlib"),
                    compress_level=int(get_param(params, "blackref_compresslevel", 6))
                )

    st.success(f"✓ {base_folder} complete: {out_dir}")
    return str(out_dir)


def run_raw_extraction(raw: str, project_root: Path, params: dict[str, str]) -> str:
    """Extract raw ND2/CZI/TIF/OME-ZARR to single-channel TIFF Z-stacks.

    Parameters
    ----------
    raw : str
        Input path to ND2/CZI/TIF/OME-ZARR file
    project_root : Path
        Project root directory
    params : Dict[str, str]
        Parameters dictionary

    Returns
    -------
    str
        Output directory path (Raw/ + crop suffix)
    """
    from bfs2.preprocessing.crop import get_crop_suffix
    from bfs2.preprocessing.raw_extraction import extract_scenes_to_tiff

    suffix = get_crop_suffix(params)
    out_dir = project_root / f"Raw{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenes = get_param(params, "scene", "all")

    st.info(f"📁 Extracting raw images to: {out_dir}")

    extract_scenes_to_tiff(
        raw_path=raw,
        output_dir=out_dir,
        params=params,
        scenes=scenes,
        apply_offset=None,  # No correction for raw extraction
        br_image=None
    )

    st.success(f"✓ Raw extraction complete: {out_dir}")
    return str(out_dir)


def run_z_attenuation(input_dir: str, project_root: Path, params: dict[str, str]) -> str:
    """Run z-attenuation and photobleaching correction.

    Parameters
    ----------
    input_dir : str
        Input directory (from prior preprocessing step - BROffsetCorrected/ or FixedOffsetCorrected/)
    project_root : Path
        Project root directory
    params : Dict[str, str]
        Parameters dictionary

    Returns
    -------
    str
        Output directory path (*_AttenuationCorrected/ + crop suffix)
    """
    from bfs2.preprocessing.crop import get_crop_suffix
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction

    # Determine base folder based on input (BR or offset mode)
    blackref_mode = get_param(params, "blackref_mode", "image")
    suffix = get_crop_suffix(params)

    if blackref_mode == "offset":
        base_folder = "FixedOffsetCorrected_AttenuationCorrected"
    else:
        base_folder = "BROffsetCorrected_AttenuationCorrected"

    # Extract scene subfolder name from input directory (e.g., "3500006256_19_raw_converted_S0")
    input_path = Path(input_dir)
    scene_subfolder = input_path.name

    # Build output directory WITH scene subfolder (matching black_reference.py pattern)
    out_base = project_root / f"{base_folder}{suffix}"
    out_dir = out_base / scene_subfolder  # Include scene subfolder
    out_dir.mkdir(parents=True, exist_ok=True)

    st.info(f" Z-Attenuation Correction: {Path(input_dir).name}")
    st.info(f"ℹ Output: {out_dir}")
    st.info("ℹ Diagnostics will be saved to QC_Diagnostics/ subfolder")

    # Parse channel selection
    zatt_channels_str = get_param(params, "zatt_channels", "")
    channels_list = [ch.strip() for ch in zatt_channels_str.split(",") if ch.strip()] if zatt_channels_str else None

    run_z_attenuation_correction(
        input_dir=input_dir,
        output_dir=str(out_dir),
        pattern="*_T*.tif",
        use_gpu=get_param(params, "zatt_use_gpu", True),
        apply_gain=get_param(params, "zatt_apply_gain", True),
        z_model=get_param(params, "zatt_z_model", "exp"),
        z_fit_auto=get_param(params, "zatt_z_fit_auto", "max_hi"),
        z_boost_min_auto=get_param(params, "zatt_z_boost_min_auto", "fit_start"),
        time_model=get_param(params, "zatt_time_model", "auto"),
        time_window=int(get_param(params, "zatt_time_window", 7)),
        time_edge_trim=int(get_param(params, "zatt_time_edge_trim", 3)),
        time_auto_exp_margin=float(get_param(params, "zatt_time_auto_exp_margin", 0.98)),
        max_gain=float(get_param(params, "zatt_max_gain", 10.0)),
        boost_only_z=get_param(params, "zatt_boost_only_z", True),
        boost_only_t=get_param(params, "zatt_boost_only_t", True),
        target_percentile=float(get_param(params, "zatt_target_percentile", 60.0)),
        workers=int(get_param(params, "zatt_workers", 2)),
        z_chunk=int(get_param(params, "zatt_z_chunk", 32)),
        prepass_fast=get_param(params, "zatt_prepass_fast", True),
        xy_stride=int(get_param(params, "zatt_xy_stride", 16)),
        save_plots=get_param(params, "zatt_save_plots", True),
        save_fits=get_param(params, "zatt_save_fits", True),
        save_z_fits=get_param(params, "zatt_save_z_fits", True),
        skip_if_exists=get_param(params, "zatt_skip_if_exists", False),
        channels_to_process=channels_list,
        params_dict=params
    )

    st.success(f" Z-attenuation correction complete: {out_dir}")
    return str(out_dir)


def process_raw_extraction_batch(
    dataset_paths: 'pd.DataFrame',
    project_root: Path,
    params: dict[str, str],
    progress_callback=None,
    output_callback=None
) -> int:
    """Extract raw images for batch of files.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with file paths and selections
    project_root : Path
        Project root directory
    params : Dict[str, str]
        Processing parameters
    progress_callback : callable, optional
        Progress callback(current, total, filename)
    output_callback : callable, optional
        Output callback(message)

    Returns
    -------
    int
        Number of files successfully processed
    """
    selected_files = dataset_paths[(dataset_paths['valid']) & (dataset_paths['selected'])]
    total = len(selected_files)
    success_count = 0

    if output_callback:
        output_callback(f"[Raw Extraction] Starting batch extraction of {total} file(s)")

    for idx, (_, row) in enumerate(selected_files.iterrows(), start=1):
        filepath = row['path']

        if progress_callback:
            progress_callback(idx, total, filepath)

        if output_callback:
            output_callback(f"\n[{idx}/{total}] Extracting: {Path(filepath).name}")

        try:
            run_raw_extraction(filepath, project_root, params)
            success_count += 1
            if output_callback:
                output_callback("  ✓ Success")
        except Exception as e:
            if output_callback:
                output_callback(f"  ✗ Error: {e}")

    return success_count


def process_black_reference_batch(
    dataset_paths: 'pd.DataFrame',
    project_root: Path,
    params: dict[str, str],
    progress_callback=None,
    output_callback=None
) -> int:
    """Run black reference correction for batch of files.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with file paths and selections
    project_root : Path
        Project root directory
    params : Dict[str, str]
        Processing parameters
    progress_callback : callable, optional
        Progress callback(current, total, filename)
    output_callback : callable, optional
        Output callback(message)

    Returns
    -------
    int
        Number of files successfully processed
    """
    selected_files = dataset_paths[(dataset_paths['valid']) & (dataset_paths['selected'])]
    total = len(selected_files)
    success_count = 0

    blackref_mode = get_param(params, "blackref_mode", "image")
    mode_name = "Fixed Pixel Offset" if blackref_mode == "offset" else "Black Reference Image"

    if output_callback:
        output_callback(f"[{mode_name}] Starting batch processing of {total} file(s)")

    for idx, (_, row) in enumerate(selected_files.iterrows(), start=1):
        filepath = row['path']

        if progress_callback:
            progress_callback(idx, total, filepath)

        if output_callback:
            output_callback(f"\n[{idx}/{total}] Processing: {Path(filepath).name}")

        try:
            run_black_reference(filepath, project_root, params)
            success_count += 1
            if output_callback:
                output_callback("  ✓ Success")
        except Exception as e:
            if output_callback:
                output_callback(f"  ✗ Error: {e}")

    return success_count


def process_z_attenuation_batch(
    dataset_paths: 'pd.DataFrame',
    project_root: Path,
    params: dict[str, str],
    input_base_folder: str,
    progress_callback=None,
    output_callback=None
) -> int:
    """Run z-attenuation correction for batch of files.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with file paths and selections
    project_root : Path
        Project root directory
    params : Dict[str, str]
        Processing parameters
    input_base_folder : str
        Input folder name (e.g., "FixedOffsetCorrected", "BROffsetCorrected", "Raw")
    progress_callback : callable, optional
        Progress callback(current, total, filename)
    output_callback : callable, optional
        Output callback(message)

    Returns
    -------
    int
        Number of files successfully processed
    """
    from bfs2.preprocessing.crop import get_crop_suffix

    selected_files = dataset_paths[(dataset_paths['valid']) & (dataset_paths['selected'])]
    total = len(selected_files)
    success_count = 0

    if output_callback:
        output_callback(f"[Z-Attenuation] Starting batch processing of {total} file(s)")
        output_callback(f"[DEBUG] All params keys: {list(params.keys())}")
        output_callback(f"[DEBUG] zatt_skip_if_exists in params: {params.get('zatt_skip_if_exists', 'NOT FOUND')}")

    suffix = get_crop_suffix(params)

    for idx, (_, row) in enumerate(selected_files.iterrows(), start=1):
        filepath = row['path']

        # Extract filename stem (handle both URLs and local paths)
        is_url = str(filepath).lower().startswith(('http://', 'https://', 's3://'))
        if is_url:
            filename_stem = str(filepath).rstrip('/').split('/')[-1].replace('.ome.zarr', '')
        else:
            filename_stem = Path(filepath).stem

        if progress_callback:
            progress_callback(idx, total, filepath)

        if output_callback:
            output_callback(f"\n[{idx}/{total}] Processing: {filename_stem}")

        try:
            # Import scene detection helper
            from bfs2.preprocessing.z_attenuation import detect_scene_subfolders

            # Base input directory
            input_base = project_root / f"{input_base_folder}{suffix}"

            # Detect scene subfolders (e.g., filename_S0, filename_S1)
            scene_subfolders = detect_scene_subfolders(input_base, filename_stem)

            if scene_subfolders:
                # Process each scene independently
                if output_callback:
                    output_callback(f"  Detected {len(scene_subfolders)} scene subfolder(s): {scene_subfolders}")

                # Check skip-if-exists setting
                skip_if_exists_param = params.get("zatt_skip_if_exists", "False")
                skip_if_exists = str(skip_if_exists_param).lower() in ("true", "1", "yes")

                if output_callback:
                    output_callback(f"  [DEBUG] zatt_skip_if_exists param: '{skip_if_exists_param}' -> {skip_if_exists}")

                for scene_subfolder in scene_subfolders:
                    scene_input_dir = input_base / scene_subfolder

                    if not scene_input_dir.exists():
                        raise FileNotFoundError(f"Input directory not found: {scene_input_dir}")

                    # Check if output already exists (batch-level check)
                    if skip_if_exists:
                        output_suffix = get_crop_suffix(params)
                        output_scene_dir = project_root / f"{input_base_folder}_AttenuationCorrected{output_suffix}" / scene_subfolder

                        if output_callback:
                            output_callback(f"  [DEBUG] Checking output: {output_scene_dir}")
                            output_callback(f"  [DEBUG] Output exists: {output_scene_dir.exists()}")

                        if output_scene_dir.exists():
                            tiff_files = list(output_scene_dir.glob("*.tif")) + list(output_scene_dir.glob("*.tiff"))
                            if output_callback:
                                output_callback(f"  [DEBUG] Found {len(tiff_files)} TIFF files in output")

                            if len(tiff_files) > 0:
                                if output_callback:
                                    output_callback(f"  ⏭️ Skipping scene (output exists): {scene_subfolder}")
                                continue  # Skip this scene
                    else:
                        if output_callback:
                            output_callback(f"  [DEBUG] Skip check disabled, will process scene: {scene_subfolder}")

                    if output_callback:
                        output_callback(f"  Processing scene: {scene_subfolder}")

                    # Run z-attenuation on this scene directory
                    try:
                        output_dir = run_z_attenuation(str(scene_input_dir), project_root, params)

                        if output_callback:
                            output_callback(f"    ✓ Success → {Path(output_dir).name}")
                    except Exception as e:
                        import traceback
                        error_details = traceback.format_exc()
                        if output_callback:
                            output_callback(f"    ✗ Z-attenuation failed for scene {scene_subfolder}")
                            output_callback(f"    Error: {str(e)}")
                            output_callback(f"    Full traceback:\n{error_details}")
                        raise

                success_count += 1
            else:
                # Fallback: no scene subfolders detected
                if output_callback:
                    output_callback("  No scene subfolders detected, using direct path")

                input_dir = input_base / filename_stem

                if not input_dir.exists():
                    raise FileNotFoundError(f"Input directory not found: {input_dir}")

                # Check if output already exists (batch-level check)
                skip_if_exists_param = params.get("zatt_skip_if_exists", "False")
                skip_if_exists = str(skip_if_exists_param).lower() in ("true", "1", "yes")

                if output_callback:
                    output_callback(f"  [DEBUG] zatt_skip_if_exists param: '{skip_if_exists_param}' -> {skip_if_exists}")

                if skip_if_exists:
                    output_suffix = get_crop_suffix(params)
                    output_dir_check = project_root / f"{input_base_folder}_AttenuationCorrected{output_suffix}" / filename_stem

                    if output_callback:
                        output_callback(f"  [DEBUG] Checking output: {output_dir_check}")
                        output_callback(f"  [DEBUG] Output exists: {output_dir_check.exists()}")

                    if output_dir_check.exists():
                        tiff_files = list(output_dir_check.glob("*.tif")) + list(output_dir_check.glob("*.tiff"))
                        if output_callback:
                            output_callback(f"  [DEBUG] Found {len(tiff_files)} TIFF files in output")

                        if len(tiff_files) > 0:
                            if output_callback:
                                output_callback(f"  ⏭️ Skipping (output exists): {filename_stem}")
                            success_count += 1
                            continue
                else:
                    if output_callback:
                        output_callback("  [DEBUG] Skip check disabled, will process")

                # Run z-attenuation on this directory
                output_dir = run_z_attenuation(str(input_dir), project_root, params)
                success_count += 1

                if output_callback:
                    output_callback(f"  ✓ Success → {Path(output_dir).name}")

        except Exception as e:
            if output_callback:
                output_callback(f"  ✗ Error: {e}")

    return success_count


def find_local_tiff_dir(
    filepath: str,
    project_root: Path,
    folder_name: str,
    params: dict[str, str]
) -> Path | None:
    """Find local TIFF directory for a given raw file.

    Parameters
    ----------
    filepath : str
        Original raw file path (can be S3 URL or local path)
    project_root : Path
        Project root directory
    folder_name : str
        Folder name to search in (e.g., "Raw", "FixedOffsetCorrected")
    params : Dict[str, str]
        Parameters dictionary (for crop suffix)

    Returns
    -------
    Optional[Path]
        Path to local TIFF directory if exists, None otherwise
    """
    from bfs2.preprocessing.crop import get_crop_suffix

    # Extract filename stem from path/URL
    is_url = str(filepath).lower().startswith(('http://', 'https://', 's3://'))

    if is_url:
        # Extract filename from URL
        filename_stem = str(filepath).rstrip('/').split('/')[-1].replace('.ome.zarr', '')
    else:
        # Local file or directory
        filepath_obj = Path(filepath)

        # If filepath is a directory (folder of TIFFs), extract base name from TIFF files inside
        if filepath_obj.is_dir():
            # Look for TIFF files with timepoint pattern
            import re
            tiff_files = list(filepath_obj.glob("*.tif")) + list(filepath_obj.glob("*.tiff"))
            if tiff_files:
                # Extract base name from first timepoint TIFF
                first_tiff = tiff_files[0]
                stem = first_tiff.stem
                # Remove timepoint suffix if present
                base_name = re.sub(r'_[Tt]([Pp]|ime)?(\d+)$', '', stem)
                filename_stem = base_name if base_name else stem
            else:
                # No TIFFs found, use directory name (strip common extensions)
                filename_stem = filepath_obj.name
                # Strip common extensions from zarr/ome directories
                for ext in ['.ome.zarr', '.zarr', '.ome.tiff', '.ome.tif']:
                    if filename_stem.lower().endswith(ext):
                        filename_stem = filename_stem[:-len(ext)]
                        break
        else:
            # Regular file
            filename_stem = filepath_obj.stem

    # Check if local TIFF directory exists
    suffix = get_crop_suffix(params)
    base_dir = project_root / f"{folder_name}{suffix}"

    # Debug logging
    print(f"[find_local_tiff_dir] filepath: {filepath}", flush=True)
    print(f"[find_local_tiff_dir] filename_stem: '{filename_stem}'", flush=True)
    print(f"[find_local_tiff_dir] folder_name: '{folder_name}', suffix: '{suffix}'", flush=True)
    print(f"[find_local_tiff_dir] base_dir: {base_dir}", flush=True)
    print(f"[find_local_tiff_dir] base_dir.exists(): {base_dir.exists()}", flush=True)

    if not base_dir.exists():
        print("[find_local_tiff_dir] FAILED: base_dir does not exist", flush=True)
        return None

    # raw_extraction.py creates scene subdirectories: {filename_stem}_S{scene_idx}
    # Search for scene folders matching this pattern (case-insensitive for compatibility)
    search_pattern = f"{filename_stem}_S*"
    print(f"[find_local_tiff_dir] Searching for: {base_dir / search_pattern}", flush=True)
    scene_folders = list(base_dir.glob(search_pattern))
    print(f"[find_local_tiff_dir] Found scene_folders: {[f.name for f in scene_folders]}", flush=True)

    # Also try case-insensitive search if no exact match found
    if not scene_folders:
        # Search all _S* folders and check case-insensitively
        all_scene_folders = list(base_dir.glob("*_S*"))
        print(f"[find_local_tiff_dir] All *_S* folders: {[f.name for f in all_scene_folders]}", flush=True)
        for folder in all_scene_folders:
            if folder.stem.lower().startswith(filename_stem.lower() + "_s"):
                scene_folders.append(folder)
        print(f"[find_local_tiff_dir] After case-insensitive: {[f.name for f in scene_folders]}", flush=True)

    if scene_folders:
        # Return first scene folder that contains TIFF files
        for scene_dir in sorted(scene_folders):
            if scene_dir.is_dir():
                tiff_files = list(scene_dir.glob("*.tif")) + list(scene_dir.glob("*.tiff"))
                print(f"[find_local_tiff_dir] {scene_dir.name} has {len(tiff_files)} TIFFs", flush=True)
                if tiff_files:
                    print(f"[find_local_tiff_dir] SUCCESS: Returning {scene_dir}", flush=True)
                    return scene_dir

    # Fallback: Check if TIFFs exist directly in a folder named {filename_stem} (old structure)
    tiff_dir = base_dir / filename_stem
    if tiff_dir.exists() and tiff_dir.is_dir():
        tiff_files = list(tiff_dir.glob("*.tif")) + list(tiff_dir.glob("*.tiff"))
        if tiff_files:
            print(f"[find_local_tiff_dir] SUCCESS (fallback): Returning {tiff_dir}", flush=True)
            return tiff_dir

    print("[find_local_tiff_dir] FAILED: No matching TIFF directory found", flush=True)
    return None


def run_denoise_cp3(
    raw: str,
    out_root: Path,
    params: dict[str, str],
    scene_sel: str = "",
    output_folder_name: str = "Raw_Denoised"
) -> str:
    """Run CP3 denoising in external conda environment via subprocess.

    Uses refactored preprocessing module for command building and execution.

    Parameters
    ----------
    raw : str
        Input directory path
    out_root : Path
        Project root directory
    params : Dict[str, str]
        Parameters dictionary
    scene_sel : str, optional
        Scene selection
    output_folder_name : str, optional
        Output folder name (e.g., "Raw_Denoised", "BROffsetCorrected_Denoised"), by default "Raw_Denoised"

    Returns
    -------
    str
        Output directory path
    """
    cp3_python = get_param(params, "cp3_python", "")
    cp3_env_name = get_param(params, "cp3_env_name", "cellpose3")

    # Determine output directory based on output_folder_name
    output_dir = out_root / output_folder_name

    # Parse scene index if provided
    scene_idx = None
    if scene_sel:
        try:
            scene_idx = int(scene_sel) - 1 if scene_sel.isdigit() else None
        except Exception:
            pass

    # Display subprocess launch info
    st.info(f"Launching CP3 denoise subprocess for: {Path(raw).name}...")
    st.caption(f"Output: {output_dir}")
    log_container = st.empty()

    # Output callback for live streaming to UI
    output_buffer = []
    def stream_output(line: str):
        output_buffer.append(line)
        if len(output_buffer) > 20:
            output_buffer.pop(0)
        log_container.code("\n".join(output_buffer[-10:]))

    try:
        # Use refactored preprocessing module
        exit_code, denoise_dir = denoise_cp3(
            raw_path=raw,
            output_dir=output_dir,
            params=params,
            scene_idx=scene_idx,
            cp3_python=cp3_python if cp3_python else None,
            cp3_env_name=cp3_env_name,
            output_callback=stream_output,
        )

        if exit_code != 0:
            st.error(f"CP3 denoise failed with exit code {exit_code}")
        else:
            st.success(f"Denoise complete: {denoise_dir}")

        return str(denoise_dir)

    except FileNotFoundError as e:
        st.error(f"CP3 runner script not found: {e}")
        return str(output_dir)
    except ValueError as e:
        st.error(f"Invalid denoising parameters: {e}")
        return str(output_dir)
    except Exception as e:
        st.error(f"CP3 denoise subprocess error: {e}")
        return str(output_dir)


def run_batch_preprocessing(
    dataset_paths: pd.DataFrame,
    project_root: Path,
    params: dict[str, str],
    progress_callback: Callable | None = None,
    output_callback: Callable | None = None,
    use_streamlit: bool = True
) -> dict[str, str]:
    """Run preprocessing chain (BR → Atten → Denoise) for multiple files from CSV.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with columns: path, selected, scenes, tp_start, tp_end, channels, status
    project_root : Path
        Project root directory
    params : Dict[str, str]
        Parameters dictionary
    progress_callback : Optional[Callable], optional
        Callback function(current, total, filename) for progress updates
    output_callback : Optional[Callable], optional
        Callback function(message) for status messages
    use_streamlit : bool, optional
        Whether to use Streamlit UI elements (st.info, st.error, etc.), by default True

    Returns
    -------
    Dict[str, str]
        Mapping of input paths to final output directories
    """
    from bfs2.preprocessing.crop import get_output_folder_name_with_crop

    # Get preprocessing flags
    blackref_enabled = get_param(params, "blackref_enabled", False)
    zatt_enabled = get_param(params, "zatt_enabled", False)
    denoise_enabled = get_param(params, "denoise_enabled", False)

    # Validate: attenuation requires BR first
    if zatt_enabled and not blackref_enabled:
        error_msg = "Attenuation correction requires Black Reference Subtraction to be enabled first."
        if use_streamlit:
            st.error(error_msg)
        else:
            print(f"ERROR: {error_msg}")
        raise ValueError(error_msg)

    # Filter to selected files only
    selected_files = dataset_paths[dataset_paths['selected']].copy()
    total_files = len(selected_files)

    if total_files == 0:
        msg = "No files selected for preprocessing"
        if use_streamlit:
            st.warning(msg)
        else:
            print(f"WARNING: {msg}")
        return {}

    output_mapping = {}

    for idx, row in enumerate(selected_files.itertuples(), 1):
        raw_path = row.path
        file_display = Path(raw_path).name if not is_url_path(raw_path) else raw_path.split('/')[-1]

        if progress_callback:
            progress_callback(idx, total_files, raw_path)

        if output_callback:
            output_callback(f"Processing {idx}/{total_files}: {file_display}")
        elif not use_streamlit:
            print(f"Processing {idx}/{total_files}: {file_display}")

        try:
            current_dir = raw_path  # Start with raw

            # Stage 1a: Black Reference (if enabled)
            if blackref_enabled:
                if output_callback:
                    output_callback(f"  - Black Reference: {file_display}")
                elif not use_streamlit:
                    print(f"  - Black Reference: {file_display}")

                # Temporarily override st functions if not using streamlit
                if not use_streamlit:
                    original_st = globals().get('st')

                    class DummySt:
                        @staticmethod
                        def info(msg): print(f"INFO: {msg}")
                        @staticmethod
                        def error(msg): print(f"ERROR: {msg}")
                        @staticmethod
                        def warning(msg): print(f"WARNING: {msg}")
                        @staticmethod
                        def success(msg): print(f"SUCCESS: {msg}")
                        @staticmethod
                        def caption(msg): print(f"  {msg}")

                    globals()['st'] = DummySt()

                current_dir = run_black_reference(current_dir, project_root, params)

                # Restore st if needed
                if not use_streamlit and original_st:
                    globals()['st'] = original_st

            # Stage 1b: Z-Attenuation (if enabled)
            if zatt_enabled:
                if output_callback:
                    output_callback(f"  - Z-Attenuation: {file_display}")
                elif not use_streamlit:
                    print(f"  - Z-Attenuation: {file_display}")

                if not use_streamlit:
                    original_st = globals().get('st')
                    globals()['st'] = DummySt()

                current_dir = run_z_attenuation(current_dir, project_root, params)

                if not use_streamlit and original_st:
                    globals()['st'] = original_st

            # Stage 1c: Denoise (if enabled)
            if denoise_enabled:
                if output_callback:
                    output_callback(f"  - Denoise: {file_display}")
                elif not use_streamlit:
                    print(f"  - Denoise: {file_display}")

                # Determine base folder name based on preprocessing chain
                if blackref_enabled and zatt_enabled:
                    base_folder_name = "BROffsetCorrected_AttenuationCorrected_Denoised"
                elif blackref_enabled:
                    base_folder_name = "BROffsetCorrected_Denoised"
                else:
                    base_folder_name = "Raw_Denoised"

                # Add crop suffix if enabled
                output_folder_name = get_output_folder_name_with_crop(base_folder_name, params)

                if not use_streamlit:
                    original_st = globals().get('st')
                    globals()['st'] = DummySt()

                # Get scene from row if available
                scene = getattr(row, 'scenes', '')

                current_dir = run_denoise_cp3(
                    current_dir,
                    project_root,
                    params,
                    scene,
                    output_folder_name=output_folder_name
                )

                if not use_streamlit and original_st:
                    globals()['st'] = original_st

            output_mapping[raw_path] = current_dir

            if output_callback:
                output_callback(f"  ✓ Complete: {current_dir}")
            elif not use_streamlit:
                print(f"  ✓ Complete: {current_dir}")

        except Exception as e:
            error_msg = f"Failed to process {file_display}: {e}"
            if use_streamlit:
                st.error(error_msg)
            elif output_callback:
                output_callback(f"  ✗ {error_msg}")
            else:
                print(f"ERROR: {error_msg}")
            # Continue with other files
            continue

    return output_mapping


def run_pipeline_headless(
    params: dict[str, str],
    project_root: Path,
    dataset_paths: pd.DataFrame | None = None,
    raw_path: str | None = None,
    progress_callback: Callable | None = None,
    output_callback: Callable | None = None,
    log_file: Path | None = None
) -> dict[str, Any]:
    """Run pipeline stages based on parameters (headless execution).

    This function can be called from both GUI and CLI modes.

    Parameters
    ----------
    params : Dict[str, str]
        Parameters dictionary
    project_root : Path
        Project root directory
    dataset_paths : Optional[pd.DataFrame], optional
        DataFrame with CSV batch data (for batch mode)
    raw_path : Optional[str], optional
        Single raw file path (for single-file mode)
    progress_callback : Optional[Callable], optional
        Callback function(stage, total_stages, message) for progress updates
    output_callback : Optional[Callable], optional
        Callback function(message) for status messages
    log_file : Optional[Path], optional
        Path to log file for CLI mode

    Returns
    -------
    Dict[str, Any]
        Dictionary with keys:
        - 'success': bool
        - 'outputs': dict with stage outputs (denoise_output, seg_output, etc.)
        - 'errors': list of error messages
        - 'batch_logger': batch logger object if applicable
    """
    from bfs2.preprocessing.crop import get_output_folder_name_with_crop

    # Determine input mode
    if dataset_paths is not None and len(dataset_paths) > 0:
        input_mode = "CSV File of Paths"
    elif raw_path:
        input_mode = "Single Path"
    else:
        return {
            'success': False,
            'outputs': {},
            'errors': ['No input provided (neither dataset_paths nor raw_path)'],
            'batch_logger': None
        }

    # Get stage flags from parameters
    run_preprocess = get_param(params, "pipeline_run_preprocess", True)
    run_segment = get_param(params, "pipeline_run_segment", True)
    run_track = get_param(params, "pipeline_run_track", True)
    run_features = get_param(params, "pipeline_run_features", True)
    run_classify = get_param(params, "pipeline_run_classify", False)
    run_postprocess = get_param(params, "pipeline_run_postprocess", False)
    run_visualize = get_param(params, "pipeline_run_visualize", False)

    # Postprocess sub-options
    pp_convert = get_param(params, "pipeline_postprocess_convert", True)
    pp_network_copy = get_param(params, "pipeline_postprocess_network_copy", False)
    pp_manifest = get_param(params, "pipeline_postprocess_manifest", False)

    # Build stages list
    # Pipeline order: Preprocess → Segment → Features → Classify → Track → Postprocess
    # This order enables classification-assisted tracking:
    # - Features are extracted from segmentation masks (before tracking)
    # - Classification predicts phenotypes (e.g., mitotic cells) from features
    # - Tracking can use classification output to handle cell divisions and phenotype changes
    stages_to_run = []
    if run_preprocess:
        stages_to_run.append("preprocess")
    if run_segment:
        stages_to_run.append("segment")
    if run_features:
        stages_to_run.append("features")
    if run_classify:
        stages_to_run.append("classify")
    if run_track:
        stages_to_run.append("track")
    if run_postprocess:
        stages_to_run.append("postprocess")
    if run_visualize:
        stages_to_run.append("visualize")

    total_stages = len(stages_to_run)
    if total_stages == 0:
        return {
            'success': False,
            'outputs': {},
            'errors': ['No pipeline stages selected'],
            'batch_logger': None
        }

    current_stage = 0
    errors = []

    # Stage outputs
    denoise_output = None
    seg_output = None
    track_output = None
    feat_output = None
    classify_output = None
    postprocess_output = None
    batch_logger = None

    try:
        # Stage 1: Preprocessing (Black Ref → Attenuation → Denoise)
        if "preprocess" in stages_to_run:
            if output_callback:
                output_callback(f"Stage {current_stage + 1}/{total_stages}: Preprocessing...")
            if progress_callback:
                progress_callback(current_stage, total_stages, "Preprocessing")

            # Check preprocessing flags
            blackref_enabled = get_param(params, "blackref_enabled", False)
            zatt_enabled = get_param(params, "zatt_enabled", False)
            denoise_enabled = get_param(params, "denoise_enabled", False)

            # Validate: attenuation requires BR first
            if zatt_enabled and not blackref_enabled:
                error_msg = "Attenuation correction requires Black Reference Subtraction to be enabled first."
                errors.append(error_msg)
                if output_callback:
                    output_callback(f"ERROR: {error_msg}")
                return {
                    'success': False,
                    'outputs': {},
                    'errors': errors,
                    'batch_logger': None
                }

            if input_mode == "CSV File of Paths":
                # Use batch preprocessing
                if output_callback:
                    output_callback("Running batch preprocessing...")

                try:
                    output_mapping = run_batch_preprocessing(
                        dataset_paths=dataset_paths,
                        project_root=project_root,
                        params=params,
                        progress_callback=lambda curr, tot, fname: progress_callback(current_stage, total_stages, f"Preprocessing {curr}/{tot}: {Path(fname).name}") if progress_callback else None,
                        output_callback=output_callback,
                        use_streamlit=False
                    )
                    # Use first output as denoise_output for downstream stages
                    if output_mapping:
                        denoise_output = list(output_mapping.values())[0]
                except Exception as e:
                    error_msg = f"Batch preprocessing failed: {e}"
                    errors.append(error_msg)
                    if output_callback:
                        output_callback(f"ERROR: {error_msg}")
            else:
                # Single path mode - chain preprocessing steps
                current_dir = raw_path
                scene = get_param(params, "scene", "")

                # Stage 1a: Black Reference (if enabled)
                if blackref_enabled:
                    if output_callback:
                        output_callback("  - Black Reference...")
                    current_dir = run_black_reference(current_dir, project_root, params)

                # Stage 1b: Z-Attenuation (if enabled)
                if zatt_enabled:
                    if output_callback:
                        output_callback("  - Z-Attenuation...")
                    current_dir = run_z_attenuation(current_dir, project_root, params)

                # Stage 1c: Denoise (if enabled)
                if denoise_enabled:
                    if output_callback:
                        output_callback("  - Denoise...")

                    # Determine base folder name based on preprocessing chain
                    if blackref_enabled and zatt_enabled:
                        base_folder_name = "BROffsetCorrected_AttenuationCorrected_Denoised"
                    elif blackref_enabled:
                        base_folder_name = "BROffsetCorrected_Denoised"
                    else:
                        base_folder_name = "Raw_Denoised"

                    output_folder_name = get_output_folder_name_with_crop(base_folder_name, params)

                    current_dir = run_denoise_cp3(
                        current_dir,
                        project_root,
                        params,
                        scene,
                        output_folder_name=output_folder_name
                    )

                denoise_output = current_dir

            current_stage += 1
            if progress_callback:
                progress_callback(current_stage, total_stages, "Preprocessing complete")

        # Stage 2: Segment
        if "segment" in stages_to_run:
            if output_callback:
                output_callback(f"Stage {current_stage + 1}/{total_stages}: Segmenting...")
            if progress_callback:
                progress_callback(current_stage, total_stages, "Segmenting")

            if input_mode == "CSV File of Paths":
                from bfs2.segmentation.orchestrator import segment_batch_from_csv

                nuclei_ch = int(get_param(params, "nuclei_channel_index", "0"))
                cyto_ch = int(get_param(params, "cyto_channel_index", "1"))

                def seg_progress_callback(current, total, filename):
                    if progress_callback:
                        progress_callback(current_stage, total_stages, f"Segmenting {current}/{total}: {Path(filename).name}")

                batch_logger = segment_batch_from_csv(
                    dataset_paths=dataset_paths,
                    output_base_dir=project_root / "segment",
                    params=params,
                    nuclei_channel=nuclei_ch,
                    cyto_channel=cyto_ch,
                    progress_callback=seg_progress_callback,
                    output_callback=output_callback,
                )
                seg_output = str(project_root / "segment")
            else:
                # Single path mode
                if denoise_output:
                    seg_input = denoise_output
                else:
                    seg_input = raw_path

                seg_output = run_segmentation(seg_input, project_root, params)

            current_stage += 1
            if progress_callback:
                progress_callback(current_stage, total_stages, "Segmentation complete")

        # Stage 3: Features (BEFORE Track to enable classification-assisted tracking)
        if "features" in stages_to_run:
            if output_callback:
                output_callback(f"Stage {current_stage + 1}/{total_stages}: Extracting Features...")
            if progress_callback:
                progress_callback(current_stage, total_stages, "Extracting Features")

            if input_mode == "CSV File of Paths":
                from bfs2.features.batch_features import features_batch_from_csv

                def feat_progress_callback(current, total, filename):
                    if progress_callback:
                        progress_callback(current_stage, total_stages, f"Features {current}/{total}: {Path(filename).name}")

                batch_logger = features_batch_from_csv(
                    dataset_paths=dataset_paths,
                    output_base_dir=project_root / "FEATURES",
                    params=params,
                    features_function=run_features,
                    progress_callback=feat_progress_callback,
                    output_callback=output_callback,
                )
                feat_output = str(project_root / "FEATURES")
            else:
                # Single path mode - use segmentation output for features
                if not seg_output:
                    seg_output = str(project_root / "SEG")
                feat_output = run_features(raw_path, seg_output, project_root, params)

            current_stage += 1
            if progress_callback:
                progress_callback(current_stage, total_stages, "Feature extraction complete")

        # Stage 4: Classification (BEFORE Track to enable classification-assisted tracking)
        # Phenotype predictions (e.g., mitotic cells) can inform tracking decisions
        if "classify" in stages_to_run:
            if output_callback:
                output_callback(f"Stage {current_stage + 1}/{total_stages}: Classification...")
            if progress_callback:
                progress_callback(current_stage, total_stages, "Classification")

            try:
                from bfs2.classification import BatchClassifier, ClassifierTrainer
                from bfs2.classification.feature_loader import FeatureLoader

                # Get classification parameters
                model_name = get_param(params, "cls_model_path", "")
                min_confidence = float(get_param(params, "cls_min_confidence", 0.5))

                # Find model file
                models_dir = project_root / "classifier_models"
                if model_name and (models_dir / model_name).exists():
                    model_path = models_dir / model_name
                elif model_name and Path(model_name).exists():
                    model_path = Path(model_name)
                else:
                    # Try to find the most recent model
                    model_files = list(models_dir.glob("*.pkl")) if models_dir.exists() else []
                    if model_files:
                        model_path = sorted(model_files, key=lambda x: x.stat().st_mtime, reverse=True)[0]
                        if output_callback:
                            output_callback(f"Using most recent model: {model_path.name}")
                    else:
                        raise FileNotFoundError("No classifier model found. Train a classifier first.")

                # Find feature files
                features_dir = project_root / "FEATURES"
                if not features_dir.exists():
                    raise FileNotFoundError("FEATURES directory not found. Run feature extraction first.")

                all_feature_files = list(features_dir.glob("*.csv"))
                if not all_feature_files:
                    raise FileNotFoundError("No feature CSV files found in FEATURES directory.")

                if output_callback:
                    output_callback(f"Loading {len(all_feature_files)} feature file(s)...")

                # Load features
                if len(all_feature_files) == 1:
                    loader = FeatureLoader.from_csv(all_feature_files[0])
                else:
                    loader = FeatureLoader.from_multiple_csv(
                        all_feature_files,
                        position_column="scene_id"
                    )

                if output_callback:
                    output_callback(f"Loaded {len(loader.data)} cells, applying classifier...")

                # Load model and predict
                trainer = ClassifierTrainer.load(model_path)
                batch = BatchClassifier(trainer)
                predictions = batch.predict(loader, min_confidence=min_confidence)

                # Save predictions
                predictions_dir = project_root / "classifier_predictions" / model_path.stem
                predictions_dir.mkdir(parents=True, exist_ok=True)
                predictions_path = predictions_dir / "predictions.csv"
                predictions.to_csv(predictions_path, index=False)

                classify_output = str(predictions_path)
                if output_callback:
                    output_callback(f"Classification complete: {len(predictions)} predictions saved to {predictions_path}")

            except Exception as e:
                error_msg = f"Classification failed: {e}"
                errors.append(error_msg)
                if output_callback:
                    output_callback(f"ERROR: {error_msg}")

            current_stage += 1
            if progress_callback:
                progress_callback(current_stage, total_stages, "Classification complete")

        # Stage 5: Track (AFTER Classification - can use phenotype predictions for tracking decisions)
        if "track" in stages_to_run:
            if output_callback:
                output_callback(f"Stage {current_stage + 1}/{total_stages}: Tracking...")
            if progress_callback:
                progress_callback(current_stage, total_stages, "Tracking")

            if input_mode == "CSV File of Paths":
                from bfs2.tracking.batch_tracking import track_batch_from_csv

                def track_progress_callback(current, total, filename):
                    if progress_callback:
                        progress_callback(current_stage, total_stages, f"Tracking {current}/{total}: {Path(filename).name}")

                track_input_source = params.get("track_input_source", "segment")
                track_output_name = f"{track_input_source}_tracked"

                batch_logger = track_batch_from_csv(
                    dataset_paths=dataset_paths,
                    output_base_dir=project_root / track_output_name,
                    params=params,
                    track_function=run_tracking,
                    max_workers=int(params.get("track_max_workers", 1)),
                    progress_callback=track_progress_callback,
                    output_callback=output_callback,
                )
                track_output = str(project_root / track_output_name)
            else:
                # Single path mode
                if not seg_output:
                    seg_output = str(project_root / "SEG")
                track_output = run_tracking(seg_output, project_root, params)

            current_stage += 1
            if progress_callback:
                progress_callback(current_stage, total_stages, "Tracking complete")

        # Stage 6: Postprocess (OME-Zarr conversion, network copy, manifest)
        if "postprocess" in stages_to_run:
            if output_callback:
                output_callback(f"Stage {current_stage + 1}/{total_stages}: Postprocessing...")
            if progress_callback:
                progress_callback(current_stage, total_stages, "Postprocessing")

            from bfs2.postprocessing import convert_folder, copy_to_network, generate_manifest, scan_zarr_outputs

            # Determine which directories to convert based on what was processed
            # Priority: denoised raw data (if preprocessing ran), then masks
            zarr_output_base = project_root / "ZarrOut"
            zarr_output_base.mkdir(parents=True, exist_ok=True)

            # Get voxel size parameters
            voxel_xy = float(get_param(params, "voxel_xy_um", 0.0)) or None
            voxel_z = float(get_param(params, "voxel_z_um", 0.0)) or None

            converted_dirs = []

            # Step 1: Convert to OME-Zarr (if enabled)
            if pp_convert:
                if output_callback:
                    output_callback("  Step 1: Converting to OME-Zarr...")

                # Convert raw/denoised data if available
                if denoise_output:
                    denoised_dir = Path(denoise_output) / "Denoised"
                    if denoised_dir.exists():
                        raw_zarr_out = zarr_output_base / "Raw"
                        if output_callback:
                            output_callback(f"    Converting denoised data: {denoised_dir}")
                        convert_folder(
                            input_dir=str(denoised_dir),
                            output_dir=str(raw_zarr_out),
                            voxel_xy_um=voxel_xy,
                            voxel_z_um=voxel_z,
                            overwrite=True
                        )
                        converted_dirs.append(("Raw", str(raw_zarr_out)))
                elif raw_path:
                    # Convert original raw data
                    raw_zarr_out = zarr_output_base / "Raw"
                    if output_callback:
                        output_callback(f"    Converting raw data: {raw_path}")
                    convert_folder(
                        input_dir=str(Path(raw_path).parent if Path(raw_path).is_file() else raw_path),
                        output_dir=str(raw_zarr_out),
                        voxel_xy_um=voxel_xy,
                        voxel_z_um=voxel_z,
                        overwrite=True
                    )
                    converted_dirs.append(("Raw", str(raw_zarr_out)))

                # Convert masks if available (tracked takes priority over segmented)
                mask_dir = track_output if track_output else seg_output
                if mask_dir and Path(mask_dir).exists():
                    masks_zarr_out = zarr_output_base / "Masks"
                    if output_callback:
                        output_callback(f"    Converting masks: {mask_dir}")
                    convert_folder(
                        input_dir=str(mask_dir),
                        output_dir=str(masks_zarr_out),
                        voxel_xy_um=voxel_xy,
                        voxel_z_um=voxel_z,
                        overwrite=True
                    )
                    converted_dirs.append(("Masks", str(masks_zarr_out)))

            # Step 2: Copy to network (if enabled)
            network_path = get_param(params, "pp_network_path", "")
            if pp_network_copy and network_path and converted_dirs:
                if output_callback:
                    output_callback("  Step 2: Copying to network...")

                for folder_name, source_dir in converted_dirs:
                    dest_dir = Path(network_path) / folder_name
                    if output_callback:
                        output_callback(f"    Copying {folder_name} to {dest_dir}")
                    try:
                        copy_workers = int(get_param(params, "pp_copy_workers", 8))
                        result = copy_to_network(
                            source_dir=source_dir,
                            network_path=str(dest_dir),
                            overwrite=True,
                            n_workers=copy_workers,
                            output_callback=output_callback,
                        )
                        if result["status"] == "completed":
                            if output_callback:
                                output_callback(f"    Copied {result['success']}/{result['total']} files")
                    except Exception as e:
                        if output_callback:
                            output_callback(f"    ERROR copying {folder_name}: {e}")
            elif pp_network_copy and not network_path:
                if output_callback:
                    output_callback("  Step 2: Skipping network copy (no network path configured)")

            # Step 3: Generate manifest (if enabled)
            manifest_output_base = get_param(params, "pp_manifest_output_path", "")
            if pp_manifest and manifest_output_base and converted_dirs:
                if output_callback:
                    output_callback("  Step 3: Generating manifests...")

                manifest_name = get_param(params, "pp_manifest_name", project_root.name)
                manifest_format = "yaml"  # Default to yaml for pipeline

                pixel_metadata = {
                    "voxel_xy_um": voxel_xy,
                    "voxel_z_um": voxel_z,
                }

                for folder_name, dir_path in converted_dirs:
                    try:
                        items = scan_zarr_outputs(dir_path, recursive=True)
                        if items:
                            network_base = f"{network_path}/{folder_name}" if network_path else None
                            output_file = Path(manifest_output_base) / f"{manifest_name}_{folder_name}"

                            manifest_path = generate_manifest(
                                zarr_items=items,
                                output_path=str(output_file),
                                format=manifest_format,
                                network_base_path=network_base,
                                manifest_name=f"{manifest_name}_{folder_name}",
                                workflow_name="BFS2 Pipeline",
                                pixel_metadata=pixel_metadata,
                                add_timestamp=True,
                            )
                            if output_callback:
                                output_callback(f"    Generated: {manifest_path}")
                    except Exception as e:
                        if output_callback:
                            output_callback(f"    ERROR generating manifest for {folder_name}: {e}")
            elif pp_manifest and not manifest_output_base:
                if output_callback:
                    output_callback("  Step 3: Skipping manifest generation (no output path configured)")

            postprocess_output = str(zarr_output_base) if converted_dirs else None

            current_stage += 1
            if progress_callback:
                progress_callback(current_stage, total_stages, "Postprocessing complete")

        # Stage 6: Visualize
        if "visualize" in stages_to_run:
            if output_callback:
                output_callback(f"Stage {current_stage + 1}/{total_stages}: Launching Viewer...")
            if progress_callback:
                progress_callback(current_stage, total_stages, "Launching Viewer")

            raw_dir = str(Path(denoise_output) / "Denoised") if denoise_output else raw_path
            mask_dir = track_output if track_output else seg_output
            if mask_dir:
                launch_napari_viewer(raw_dir, mask_dir)

            current_stage += 1
            if progress_callback:
                progress_callback(current_stage, total_stages, "Visualization complete")

        # Pipeline complete
        if output_callback:
            output_callback("Pipeline complete!")

        return {
            'success': True,
            'outputs': {
                'denoise_output': denoise_output,
                'seg_output': seg_output,
                'track_output': track_output,
                'feat_output': feat_output,
                'classify_output': classify_output,
                'postprocess_output': postprocess_output
            },
            'errors': errors,
            'batch_logger': batch_logger
        }

    except Exception as e:
        error_msg = f"Pipeline failed at stage {current_stage + 1}/{total_stages}: {e}"
        errors.append(error_msg)
        if output_callback:
            output_callback(f"ERROR: {error_msg}")

        import traceback
        tb = traceback.format_exc()
        if log_file:
            with open(log_file, 'a') as f:
                f.write(f"\n{error_msg}\n{tb}\n")

        return {
            'success': False,
            'outputs': {
                'denoise_output': denoise_output,
                'seg_output': seg_output,
                'track_output': track_output,
                'feat_output': feat_output,
                'classify_output': classify_output,
                'postprocess_output': postprocess_output
            },
            'errors': errors,
            'batch_logger': batch_logger
        }


def run_segmentation(input_dir: str, out_root: Path, params: dict[str, str]) -> str:
    """Run Cellpose 4 segmentation using standalone script with all 76+ parameters."""
    seg_dir = out_root / "SEG"
    seg_dir.mkdir(parents=True, exist_ok=True)

    seg_script = Path(__file__).parent / "scripts" / "segment_nuclei.py"
    if not seg_script.exists():
        st.error(f"Segmentation script not found: {seg_script}")
        return str(seg_dir)

    model_path = st.session_state.get("seg_model_nuc", get_param(params, "seg_model_nuc", ""))
    if not model_path or not Path(model_path).exists():
        st.error("Valid segmentation model path required")
        return str(seg_dir)

    # Build command with core parameters
    cmd = [
        sys.executable,
        str(seg_script),
        input_dir,
        str(seg_dir),
        "--model", model_path,
        "--max_workers", str(get_param(params, "seg_workers", 1)),
        "--downsample_factor", str(get_param(params, "seg_downsample", 2)),
        "--segmentation_method", get_param(params, "seg_method", "2d_stitched"),
    ]

    # Timepoint range
    tp_range = parse_timepoint_range(get_param(params, "tp_range", ""))
    if tp_range:
        cmd.extend(["--start_timepoint", str(tp_range[0]), "--end_timepoint", str(tp_range[1])])

    # Input format handling
    if get_param(params, "seg_multichannel_input", True):
        cmd.extend(["--multichannel_input", "True"])
    cmd.extend(["--input_channel_handling", get_param(params, "seg_input_channel_handling", "select")])
    cmd.extend(["--input_channel_axis", str(get_param(params, "seg_input_channel_axis", 1))])
    cmd.extend(["--input_channel_index", str(get_param(params, "seg_input_channel_index", 1))])
    cmd.extend(["--composite_channel_axis", str(get_param(params, "seg_composite_channel_axis", 1))])
    cmd.extend(["--roi_source", get_param(params, "seg_roi_source", "channel")])
    cmd.extend(["--roi_source_channel_index", str(get_param(params, "seg_roi_source_channel_index", 1))])
    cmd.extend(["--cyto_channel_index", str(get_param(params, "seg_cyto_channel_index", 0))])
    cmd.extend(["--nuclei_channel_index", str(get_param(params, "seg_nuclei_channel_index", 1))])

    # ROI detection
    if get_param(params, "seg_roi_enable", True):
        cmd.append("--use_roi_detection")
        if get_param(params, "seg_gpu_roi", True):
            cmd.append("--gpu_roi_detection")
        cmd.extend(["--roi_timeout", str(get_param(params, "seg_roi_timeout", 15))])
        cmd.extend(["--roi_min_size", str(get_param(params, "seg_roi_min_size", 5000))])
        cmd.extend(["--roi_threshold_method", get_param(params, "seg_roi_threshold_method", "robust")])
        cmd.extend(["--roi_percentile_value", str(get_param(params, "seg_roi_percentile_value", 95.0))])
        cmd.extend(["--roi_padding", get_param(params, "seg_roi_padding", "1,10,10")])
        if get_param(params, "seg_roi_skip_first", True):
            cmd.append("--roi_skip_first_slice")
        cmd.extend(["--roi_top_z_include_margin", str(get_param(params, "seg_roi_top_z_include_margin", 2))])
        if get_param(params, "seg_save_roi_visualization", True):
            cmd.append("--save_roi_visualization")
        if get_param(params, "seg_save_roi_binary_mask", True):
            cmd.append("--save_roi_binary_mask")
        cmd.extend(["--roi_viz_every_n", str(get_param(params, "seg_roi_viz_every_n", 1))])
        if get_param(params, "seg_skip_roi_if_slow", False):
            cmd.append("--skip_roi_if_slow")

    # Multi-ROI configuration
    if get_param(params, "seg_multi_roi_enable", True):
        cmd.append("--multi_roi_enable")
        cmd.extend(["--multi_roi_max_components", str(get_param(params, "seg_multi_roi_max_components", 6))])
        cmd.extend(["--multi_roi_min_gap_vox", str(get_param(params, "seg_multi_roi_min_gap_vox", 0))])
        cmd.extend(["--multi_roi_open_radius", str(get_param(params, "seg_multi_roi_open_radius", 1))])

    # ROI temporal smoothing
    if get_param(params, "seg_roi_temporal_smoothing", True):
        cmd.append("--roi_temporal_smoothing")
        cmd.extend(["--roi_smoothing_window", str(get_param(params, "seg_roi_smoothing_window", 5))])

    # 2D stitched preprocessing
    stretch_method_stitch = get_param(params, "seg_stitch_stretch_method", "Percentile Stretch")
    cmd.extend(["--stitch_stretch_method", "percentile" if stretch_method_stitch == "Percentile Stretch" else "minmax"])

    if stretch_method_stitch == "Percentile Stretch":
        if get_param(params, "seg_stitch_enable_percentile_stretch", True):
            cmd.append("--stitch_enable_percentile_stretch")
        cmd.extend(["--stitch_percentile_low", str(get_param(params, "seg_stitch_percentile_low", 1.0))])
        cmd.extend(["--stitch_percentile_high", str(get_param(params, "seg_stitch_percentile_high", 90.0))])
        if get_param(params, "seg_stitch_noise_floor_enable", False):
            cmd.append("--stitch_noise_floor_enable")
            cmd.extend(["--stitch_noise_floor_scale", str(get_param(params, "seg_stitch_noise_floor_scale", 2.0))])
            cmd.extend(["--stitch_noise_floor_min", str(get_param(params, "seg_stitch_noise_floor_min", 0))])
    else:
        if get_param(params, "seg_stitch_minmax_auto", True):
            cmd.append("--stitch_minmax_auto")
        cmd.extend(["--stitch_minmax_min", str(get_param(params, "seg_stitch_minmax_min", 0))])
        cmd.extend(["--stitch_minmax_max", str(get_param(params, "seg_stitch_minmax_max", 65535))])

    if get_param(params, "seg_stitch_norm3d", True):
        cmd.append("--stitch_norm3d")
    if get_param(params, "seg_stitch_invert", False):
        cmd.append("--stitch_invert")
    cmd.extend(["--stitch_smooth_radius", str(get_param(params, "seg_stitch_smooth_radius", 0))])
    cmd.extend(["--stitch_sharpen_radius", str(get_param(params, "seg_stitch_sharpen_radius", 0))])
    cmd.extend(["--stitch_tile_norm_blocksize", str(get_param(params, "seg_stitch_tile_norm_blocksize", 0))])
    cmd.extend(["--stitch_tile_norm_smooth3d", str(get_param(params, "seg_stitch_tile_norm_smooth3d", 0))])

    # 3D flows preprocessing
    stretch_method_flow = get_param(params, "seg_flow_stretch_method", "Percentile Stretch")
    cmd.extend(["--flow_stretch_method", "percentile" if stretch_method_flow == "Percentile Stretch" else "minmax"])

    if stretch_method_flow == "Percentile Stretch":
        if get_param(params, "seg_flow_enable_percentile_stretch", True):
            cmd.append("--flow_enable_percentile_stretch")
        cmd.extend(["--flow_percentile_low", str(get_param(params, "seg_flow_percentile_low", 1.0))])
        cmd.extend(["--flow_percentile_high", str(get_param(params, "seg_flow_percentile_high", 90.0))])
        if get_param(params, "seg_flow_noise_floor_enable", False):
            cmd.append("--flow_noise_floor_enable")
            cmd.extend(["--flow_noise_floor_scale", str(get_param(params, "seg_flow_noise_floor_scale", 2.0))])
            cmd.extend(["--flow_noise_floor_min", str(get_param(params, "seg_flow_noise_floor_min", 0))])
    else:
        if get_param(params, "seg_flow_minmax_auto", True):
            cmd.append("--flow_minmax_auto")
        cmd.extend(["--flow_minmax_min", str(get_param(params, "seg_flow_minmax_min", 0))])
        cmd.extend(["--flow_minmax_max", str(get_param(params, "seg_flow_minmax_max", 65535))])

    if get_param(params, "seg_flow_norm3d", True):
        cmd.append("--flow_norm3d")
    if get_param(params, "seg_flow_invert", False):
        cmd.append("--flow_invert")
    cmd.extend(["--flow_smooth_radius", str(get_param(params, "seg_flow_smooth_radius", 0))])
    cmd.extend(["--flow_sharpen_radius", str(get_param(params, "seg_flow_sharpen_radius", 0))])
    cmd.extend(["--flow_tile_norm_blocksize", str(get_param(params, "seg_flow_tile_norm_blocksize", 0))])
    cmd.extend(["--flow_tile_norm_smooth3d", str(get_param(params, "seg_flow_tile_norm_smooth3d", 0))])

    # Merged nuclei detection
    if get_param(params, "seg_enable_merged", False):
        cmd.append("--enable_merged_detection")
        cmd.extend(["--merged_volume_threshold", str(get_param(params, "seg_merged_volume_threshold", 2.0))])
        cmd.extend(["--merged_z_peak_threshold", str(get_param(params, "seg_merged_z_peak_threshold", 2))])
        cmd.extend(["--merged_score_threshold", str(get_param(params, "seg_merged_score_threshold", 0.4))])
        cmd.extend(["--merged_smoothing_sigma", str(get_param(params, "seg_merged_smoothing_sigma", 1.0))])
        cmd.extend(["--merged_peak_height_ratio", str(get_param(params, "seg_merged_peak_height_ratio", 0.15))])
        cmd.extend(["--merged_peak_prominence_ratio", str(get_param(params, "seg_merged_peak_prominence_ratio", 0.1))])
        cmd.extend(["--merged_peak_distance", str(get_param(params, "seg_merged_peak_distance", 4))])
        cmd.extend(["--merged_padding", get_param(params, "seg_merged_padding", "1,1,1")])
        cmd.extend(["--merged_min_overlap_ratio", str(get_param(params, "seg_merged_min_overlap_ratio", 0.5))])
        if get_param(params, "seg_save_merged_analysis", True):
            cmd.append("--save_merged_analysis")
        if get_param(params, "seg_save_merged_crops", True):
            cmd.append("--save_merged_crops")
        cmd.extend(["--reseg_batch_size", str(get_param(params, "seg_reseg_batch_size", 16))])

    # Merged nuclei crop preprocessing
    if get_param(params, "seg_enable_crop_preprocessing", True):
        cmd.append("--enable_crop_preprocessing")
        if get_param(params, "seg_crop_normalize", True):
            cmd.append("--crop_normalize")
        if get_param(params, "seg_crop_norm3d", True):
            cmd.append("--crop_norm3d")
        if get_param(params, "seg_crop_invert", False):
            cmd.append("--crop_invert")
        cmd.extend(["--crop_percentile_low", str(get_param(params, "seg_crop_percentile_low", 1.0))])
        cmd.extend(["--crop_percentile_high", str(get_param(params, "seg_crop_percentile_high", 90.0))])
        cmd.extend(["--crop_sharpen_radius", str(get_param(params, "seg_crop_sharpen_radius", 0))])
        cmd.extend(["--crop_smooth_radius", str(get_param(params, "seg_crop_smooth_radius", 0))])
        cmd.extend(["--crop_tile_norm_blocksize", str(get_param(params, "seg_crop_tile_norm_blocksize", 0))])
        cmd.extend(["--crop_tile_norm_smooth3d", str(get_param(params, "seg_crop_tile_norm_smooth3d", 0))])

    # Object filtering
    if get_param(params, "seg_obj_filtering", True):
        cmd.append("--enable_object_filtering")
        cmd.extend(["--min_z_slices", str(get_param(params, "seg_min_z_slices", 4))])
        cmd.extend(["--min_object_volume", str(get_param(params, "seg_min_object_volume", 5000))])
        if get_param(params, "seg_use_gpu_filtering", True):
            cmd.append("--use_gpu_filtering")

    # Performance optimization
    cmd.extend(["--resize_method", get_param(params, "seg_resize_method", "nearest")])
    if get_param(params, "seg_save_individual_slices", False):
        cmd.append("--save_individual_slices")
    if get_param(params, "seg_save_3d_masks", True):
        cmd.append("--save_3d_masks")
    if get_param(params, "seg_write_async", True):
        cmd.append("--write_async")
    cmd.extend(["--io_max_workers", str(get_param(params, "seg_io_max_workers", 2))])

    # Debug configuration
    if get_param(params, "seg_verbose_logging", True):
        cmd.append("--verbose_logging")
    if get_param(params, "seg_debug_mode", False):
        cmd.append("--debug_mode")

    # Execute with live output
    st.info(f"Running segmentation: {Path(input_dir).name} -> {seg_dir.name}")
    log_container = st.empty()

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        output_lines = []
        if proc.stdout:
            for line in proc.stdout:
                output_lines.append(line.rstrip())
                if len(output_lines) > 20:
                    output_lines.pop(0)
                log_container.code("\n".join(output_lines[-10:]))

        ret = proc.wait()
        if ret != 0:
            st.error(f"Segmentation failed with exit code {ret}")
        else:
            st.success(f"Segmentation complete: {seg_dir}")
    except Exception as e:
        st.error(f"Segmentation error: {e}")

    return str(seg_dir)


def run_tracking(seg_dir: str, out_root: Path, params: dict[str, str]) -> str:
    """Run nucleus tracking using bfs2.tracking modules (direct import).

    Thread-safe version using direct Python imports for better performance
    and error handling. No subprocess overhead.

    Parameters
    ----------
    seg_dir : str
        Input directory containing segmentation masks (*_cp_masks.tif).
    out_root : Path
        Output root directory (project root or TRACK directory).
    params : Dict[str, str]
        Tracking parameters from UI.

    Returns
    -------
    str
        Path to tracking output directory.
    """
    # Import tracking orchestrator
    # Handle different path scenarios:
    # 1. out_root is project root -> create {input_source}_tracked subdirectory
    # 2. out_root is already a _tracked dir or scene-specific -> use it directly
    # 3. out_root is scene-specific dir inside _tracked (batch mode) -> use it directly
    import re

    from bfs2.tracking import run_tracking as tracking_orchestrator

    # Check if out_root is already a tracking output directory or scene-specific
    is_track_dir = (
        out_root.name.endswith('_tracked') or
        re.search(r'_S\d+$', out_root.name) or
        '_tracked' in str(out_root) or
        out_root.name == "TRACK"  # Legacy support
    )

    if is_track_dir:
        # Already a tracking output directory or scene-specific subdirectory
        track_dir = out_root
    else:
        # Project root - create {input_source}_tracked subdirectory
        track_input_source = params.get("track_input_source", "segment")
        track_output_name = f"{track_input_source}_tracked"
        track_dir = out_root / track_output_name

    track_dir.mkdir(parents=True, exist_ok=True)

    # Parse timepoint range if specified
    tp_range = parse_timepoint_range(get_param(params, "tp_range", ""))

    # Convert string params to appropriate types for tracking orchestrator
    tracking_params = {
        # Basic tracking
        'search_radius': get_param(params, 'track_search_radius', 'auto'),
        'tracking_method': get_param(params, 'track_method', 'overlap'),
        'gap_closing': get_param(params, 'track_gap_closing', 'True') == 'True',
        'max_gap_length': int(get_param(params, 'track_max_gap', 3)),
        'enable_mitosis': get_param(params, 'track_mitosis_detection', 'True') == 'True',

        # Advanced parameters
        'global_window': int(get_param(params, 'track_global_window', 0)),
        'max_jump_factor': float(get_param(params, 'track_max_jump_factor', 1.9)),
        'max_z_step': float(get_param(params, 'track_max_z_step', 10.0)) if get_param(params, 'track_max_z_step', '') else None,
        'z_scale': float(get_param(params, 'anisotropy_ratio', None) or 1.0),
        'dist_weight_in_cost': float(get_param(params, 'track_dist_weight', 0.5)),
        'min_overlap_fraction': float(get_param(params, 'track_min_overlap', 0.2)),

        # Post-processing
        'split_on_outlier_step': get_param(params, 'track_split_outliers', 'False') == 'True',
        'outlier_k_sigma': float(get_param(params, 'track_outlier_k_sigma', 4.0)),
        'post_filter': get_param(params, 'track_post_filter', 'False') == 'True',

        # Post-filter parameters
        'post_filter_batch_size': int(get_param(params, 'track_post_filter_batch_size', 1000)),
        'post_filter_min_track_len': int(get_param(params, 'track_post_filter_min_len', 10)),
        'post_filter_early_tp': int(get_param(params, 'track_post_filter_early_tp', 10)),
        'post_filter_max_dpf': float(get_param(params, 'track_post_filter_max_dpf', 50.0)),
        'post_filter_max_total': float(get_param(params, 'track_post_filter_max_total', 300.0)),
        'post_filter_max_area_cv': float(get_param(params, 'track_post_filter_max_area_cv', 0.5)),
        'post_filter_max_disp_cv': float(get_param(params, 'track_post_filter_max_disp_cv', 1.0)),

        # Timepoint range
        'start_timepoint': tp_range[0] if tp_range else None,
        'end_timepoint': tp_range[1] if tp_range else None,

        # Processing options
        'max_workers': int(get_param(params, 'track_max_workers', 1)),
        'write_outputs': True,
        'debug_mode': get_param(params, 'track_debug_mode', 'False') == 'True',
    }

    # Detect scene subfolders (for tif folder inputs that create scene structure)
    seg_path = Path(seg_dir)
    scene_subfolders = []

    if seg_path.is_dir():
        # Look for scene subfolders matching pattern *_S[0-9]
        # Example: H2B_S0, filename_S1, etc.
        potential_scenes = sorted([
            d for d in seg_path.iterdir()
            if d.is_dir() and re.search(r'_S\d+$', d.name)
        ])

        # Verify each potential scene has mask files
        for scene_dir in potential_scenes:
            mask_files = list(scene_dir.glob("*_cp_masks.tif*"))
            if mask_files:
                scene_subfolders.append(scene_dir.name)

    try:
        if scene_subfolders:
            # Multiple scenes found - process each independently
            try:
                st.info(f"Detected {len(scene_subfolders)} scene(s): {', '.join(scene_subfolders)}")
            except Exception:
                print(f"Detected {len(scene_subfolders)} scene(s): {', '.join(scene_subfolders)}")

            total_results = {
                'total_tracks': 0,
                'total_nuclei': 0,
                'scenes_processed': 0
            }

            for scene_name in scene_subfolders:
                scene_seg_dir = seg_path / scene_name
                scene_track_dir = track_dir / scene_name
                scene_track_dir.mkdir(parents=True, exist_ok=True)

                try:
                    st.info(f"Running tracking on scene: {scene_name}")
                except Exception:
                    print(f"Running tracking on scene: {scene_name}")

                # Call tracking orchestrator for this scene
                result = tracking_orchestrator(
                    input_dir=scene_seg_dir,
                    output_dir=scene_track_dir,
                    params=tracking_params,
                    progress_callback=None,
                    output_callback=None
                )

                total_results['total_tracks'] += result.get('total_tracks', 0)
                total_results['total_nuclei'] += result.get('total_nuclei', 0)
                total_results['scenes_processed'] += 1

                try:
                    st.success(f"Scene {scene_name}: {result['total_tracks']} tracks, {result['total_nuclei']} nuclei")
                except Exception:
                    print(f"Scene {scene_name}: {result['total_tracks']} tracks, {result['total_nuclei']} nuclei")

            # Display summary
            try:
                st.success(f"All scenes complete: {total_results['scenes_processed']} scenes, "
                          f"{total_results['total_tracks']} total tracks, {total_results['total_nuclei']} total nuclei")
            except Exception:
                print(f"All scenes complete: {total_results['scenes_processed']} scenes, "
                      f"{total_results['total_tracks']} total tracks, {total_results['total_nuclei']} total nuclei")
        else:
            # No scene subfolders - process directory directly (original behavior)
            try:
                st.info(f"Running tracking: {Path(seg_dir).name} -> {track_dir.name}")
            except Exception:
                print(f"Running tracking: {seg_dir} -> {track_dir}")

            result = tracking_orchestrator(
                input_dir=Path(seg_dir),
                output_dir=track_dir,
                params=tracking_params,
                progress_callback=None,
                output_callback=None
            )

            try:
                st.success(f"Tracking complete: {result['total_tracks']} tracks, {result['total_nuclei']} nuclei")
            except Exception:
                print(f"Tracking complete: {result['total_tracks']} tracks, {result['total_nuclei']} nuclei")

            # Relabel cytoplasm masks if enabled
            if get_param(params, "track_relabel_cyto", "False") == "True":
                try:
                    st.info("Relabeling cytoplasm masks with tracked nuclei IDs...")
                except Exception:
                    print("Relabeling cytoplasm masks with tracked nuclei IDs...")

                # Get cyto source directory (segmentation input)
                cyto_source_dir = Path(seg_dir)

                # Call relabeling function
                relabel_stats = relabel_cyto_masks_with_nuclei(
                    nuclei_tracked_dir=track_dir,
                    cyto_source_dir=cyto_source_dir,
                    output_dir=track_dir,  # Save alongside tracked nuclei
                    params=params
                )

                try:
                    st.success(f"Cytoplasm relabeling complete: {relabel_stats['matched']} cells matched, "
                              f"{relabel_stats['unmatched']} unmatched, {relabel_stats['skipped']} skipped")
                except Exception:
                    print(f"Cytoplasm relabeling complete: {relabel_stats['matched']} cells matched, "
                          f"{relabel_stats['unmatched']} unmatched, {relabel_stats['skipped']} skipped")

    except Exception as e:
        error_msg = f"Tracking failed: {str(e)}"
        try:
            st.error(error_msg)
        except Exception:
            print(error_msg)

        # Log full traceback for debugging
        import logging
        import traceback
        logger = logging.getLogger(__name__)
        logger.error(f"Tracking error: {e}")
        logger.debug(traceback.format_exc())

        raise  # Re-raise to ensure error is propagated

    return str(track_dir)


def enforce_nuclei_within_cells_shave(
    nuclei_mask: np.ndarray,
    cell_mask: np.ndarray,
    nucleus_id: int
) -> np.ndarray:
    """
    Shave nuclei voxels that extend outside their matched cell mask.

    Args:
        nuclei_mask: Nuclei mask array
        cell_mask: Cell mask array (relabeled with nucleus IDs)
        nucleus_id: The nucleus ID to process

    Returns:
        Modified nuclei mask with shaved voxels
    """
    # Create copy to modify
    modified_nuclei = nuclei_mask.copy()

    # Get nucleus and its matched cell regions
    nucleus_region = (nuclei_mask == nucleus_id)
    cell_region = (cell_mask == nucleus_id)

    # Find nuclei voxels outside cell
    outside_voxels = nucleus_region & (~cell_region)

    # Remove those voxels from nuclei mask
    if np.any(outside_voxels):
        modified_nuclei[outside_voxels] = 0

    return modified_nuclei


def enforce_nuclei_within_cells_expand(
    nuclei_mask: np.ndarray,
    cell_mask: np.ndarray,
    nucleus_id: int
) -> np.ndarray:
    """
    Expand cell mask to contain all voxels of its matched nucleus.

    Args:
        nuclei_mask: Nuclei mask array
        cell_mask: Cell mask array (relabeled with nucleus IDs)
        nucleus_id: The nucleus ID to process

    Returns:
        Modified cell mask with expanded regions
    """
    # Create copy to modify
    modified_cell = cell_mask.copy()

    # Get nucleus region
    nucleus_region = (nuclei_mask == nucleus_id)

    # Expand cell mask to include all nucleus voxels
    # This will overwrite any other cell IDs in those voxels
    modified_cell[nucleus_region] = nucleus_id

    return modified_cell


def compute_cytoplasm_masks(
    nuclei_tracked_dir: Path,
    cell_tracked_dir: Path,
    output_dir: Path,
    params: dict[str, str]
) -> int:
    """
    Compute cytoplasm masks by subtracting nuclei from whole cell masks.

    Args:
        nuclei_tracked_dir: Directory containing tracked nuclei masks (*_tracked.tif)
        cell_tracked_dir: Directory containing relabeled cell masks (*_cyto_tracked.tif)
        output_dir: Directory to save cytoplasm masks (*_cytoplasm.tif)
        params: Processing parameters

    Returns:
        Number of cytoplasm masks created
    """
    try:
        import tifffile
    except ImportError as e:
        st.error(f"Required library not available: {e}")
        return 0

    # Find all tracked nuclei masks
    nuclei_files = sorted(nuclei_tracked_dir.glob("*_tracked.tif*"))

    if not nuclei_files:
        st.warning("No tracked nuclei masks found for cytoplasm computation")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    cytoplasm_count = 0

    # Process each timepoint
    for nuc_file in nuclei_files:
        # Parse filename to find corresponding cell mask
        nuc_name = nuc_file.stem

        # Remove '_tracked' suffix to get base name
        if nuc_name.endswith("_tracked"):
            base_name = nuc_name[:-8]
        else:
            base_name = nuc_name

        # Look for corresponding relabeled cell mask
        cell_pattern = f"{base_name}_cyto_tracked.tif*"
        cell_files = list(cell_tracked_dir.glob(cell_pattern))

        if not cell_files:
            st.warning(f"No relabeled cell mask found for {nuc_file.name}, skipping cytoplasm computation")
            continue

        cell_file = cell_files[0]

        try:
            # Load masks
            nuclei_mask = tifffile.imread(str(nuc_file))
            cell_mask = tifffile.imread(str(cell_file))

            # Check shape compatibility
            if nuclei_mask.shape != cell_mask.shape:
                st.warning(f"Shape mismatch for {nuc_file.name}: nuclei {nuclei_mask.shape} vs cell {cell_mask.shape}, skipping")
                continue

            # Compute cytoplasm = cell - nuclei
            # Keep cell label IDs, but remove nuclei pixels
            cytoplasm_mask = cell_mask.copy()
            cytoplasm_mask[nuclei_mask > 0] = 0

            # Save cytoplasm mask
            output_file = output_dir / f"{base_name}_cytoplasm.tif"
            tifffile.imwrite(str(output_file), cytoplasm_mask, compression='zlib')

            cytoplasm_count += 1

        except Exception as e:
            st.warning(f"Error computing cytoplasm for {nuc_file.name}: {e}")
            continue

    return cytoplasm_count


def relabel_cyto_masks_with_nuclei(
    nuclei_tracked_dir: Path,
    cyto_source_dir: Path,
    output_dir: Path,
    params: dict[str, str]
) -> dict[str, int]:
    """
    Relabel cytoplasm masks with tracked nuclei IDs using IoU matching.

    Args:
        nuclei_tracked_dir: Directory containing tracked nuclei masks (*_tracked.tif)
        cyto_source_dir: Directory containing original cytoplasm masks (*_cyto.tif)
        output_dir: Directory to save relabeled cytoplasm masks (*_cyto_tracked.tif)
        params: Processing parameters

    Returns:
        Dictionary with statistics (matched, unmatched, total_timepoints)
    """
    try:
        import tifffile
    except ImportError as e:
        st.error(f"Required library not available: {e}")
        return {"matched": 0, "unmatched": 0, "total_timepoints": 0}

    # Find all tracked nuclei masks
    nuclei_files = sorted(nuclei_tracked_dir.glob("*_tracked.tif*"))

    if not nuclei_files:
        st.warning("No tracked nuclei masks found for relabeling")
        return {"matched": 0, "unmatched": 0, "total_timepoints": 0}

    stats = {
        "matched": 0,
        "unmatched": 0,
        "total_timepoints": 0,
        "skipped": 0
    }

    # Process each timepoint
    for nuc_file in nuclei_files:
        # Parse filename to find corresponding cyto mask
        # Typical format: scene_C0_T001_tracked.tif -> scene_C0_T001_cyto.tif
        nuc_name = nuc_file.stem

        # Remove '_tracked' suffix and look for _cyto version
        if nuc_name.endswith("_tracked"):
            base_name = nuc_name[:-8]  # Remove '_tracked'
        else:
            base_name = nuc_name

        # Look for corresponding cyto mask in source directory
        cyto_pattern = f"{base_name}_cyto.tif*"
        cyto_files = list(cyto_source_dir.glob(cyto_pattern))

        if not cyto_files:
            st.warning(f"No cytoplasm mask found for {nuc_file.name}, skipping")
            stats["skipped"] += 1
            continue

        cyto_file = cyto_files[0]

        try:
            # Load masks
            nuclei_mask = tifffile.imread(str(nuc_file))
            cyto_mask = tifffile.imread(str(cyto_file))

            # Check shape compatibility
            if nuclei_mask.shape != cyto_mask.shape:
                st.warning(f"Shape mismatch for {nuc_file.name}: nuclei {nuclei_mask.shape} vs cyto {cyto_mask.shape}, skipping")
                stats["skipped"] += 1
                continue

            # Create relabeled cytoplasm mask
            relabeled_cyto = np.zeros_like(cyto_mask)

            # Get unique nucleus IDs (excluding background)
            nucleus_ids = np.unique(nuclei_mask)
            nucleus_ids = nucleus_ids[nucleus_ids > 0]

            # Track matched cells per timepoint
            matched_this_tp = 0

            # For each nucleus ID, find best matching cytoplasm region
            for nuc_id in nucleus_ids:
                # Get nucleus mask for this ID
                nuc_region = (nuclei_mask == nuc_id)

                # Find overlapping cytoplasm regions
                overlapping_cyto_ids = np.unique(cyto_mask[nuc_region])
                overlapping_cyto_ids = overlapping_cyto_ids[overlapping_cyto_ids > 0]

                if len(overlapping_cyto_ids) == 0:
                    # No overlap found
                    continue

                # Calculate IoU for each overlapping region
                best_iou = 0
                best_cyto_id = None

                for cyto_id in overlapping_cyto_ids:
                    cyto_region = (cyto_mask == cyto_id)

                    # Calculate IoU
                    intersection = np.sum(nuc_region & cyto_region)
                    union = np.sum(nuc_region | cyto_region)

                    if union > 0:
                        iou = intersection / union
                        if iou > best_iou:
                            best_iou = iou
                            best_cyto_id = cyto_id

                # Assign nucleus ID to best matching cytoplasm region
                if best_cyto_id is not None:
                    relabeled_cyto[cyto_mask == best_cyto_id] = nuc_id
                    matched_this_tp += 1

            # Count unmatched cytoplasm regions
            cyto_ids = np.unique(cyto_mask)
            cyto_ids = cyto_ids[cyto_ids > 0]
            unmatched_this_tp = len(cyto_ids) - matched_this_tp

            stats["matched"] += matched_this_tp
            stats["unmatched"] += unmatched_this_tp
            stats["total_timepoints"] += 1

            # Apply nuclei-cell boundary enforcement if requested
            enforcement_mode = params.get("track_nuc_cell_enforcement", "shave")

            if enforcement_mode != "none":
                shaved_voxels = 0
                expanded_voxels = 0

                # Apply enforcement for each matched nucleus
                for nuc_id in nucleus_ids:
                    if enforcement_mode == "shave":
                        # Shave nuclei voxels that extend outside cells
                        original_nuc_count = np.sum(nuclei_mask == nuc_id)
                        nuclei_mask = enforce_nuclei_within_cells_shave(
                            nuclei_mask, relabeled_cyto, nuc_id
                        )
                        new_nuc_count = np.sum(nuclei_mask == nuc_id)
                        shaved_voxels += (original_nuc_count - new_nuc_count)

                    elif enforcement_mode == "expand":
                        # Expand cell masks to contain all nuclei voxels
                        original_cell_count = np.sum(relabeled_cyto == nuc_id)
                        relabeled_cyto = enforce_nuclei_within_cells_expand(
                            nuclei_mask, relabeled_cyto, nuc_id
                        )
                        new_cell_count = np.sum(relabeled_cyto == nuc_id)
                        expanded_voxels += (new_cell_count - original_cell_count)

                # Save modified nuclei mask if shaving was applied
                if enforcement_mode == "shave" and shaved_voxels > 0:
                    tifffile.imwrite(str(nuc_file), nuclei_mask, compression='zlib')
                    print(f"[INFO] Shaved {shaved_voxels} nuclei voxels extending outside cells for {nuc_file.name}")

                if enforcement_mode == "expand" and expanded_voxels > 0:
                    print(f"[INFO] Expanded cell masks by {expanded_voxels} voxels to contain nuclei for {nuc_file.name}")

            # Save relabeled mask
            output_file = output_dir / f"{base_name}_cyto_tracked.tif"
            tifffile.imwrite(str(output_file), relabeled_cyto, compression='zlib')

        except Exception as e:
            st.warning(f"Error processing {nuc_file.name}: {e}")
            stats["skipped"] += 1
            continue

    return stats


def detect_raw_pattern(raw_dir: str) -> str | None:
    """
    Auto-detect raw image filename pattern from files in a directory.

    Looks for files matching common BFS patterns like:
    - *_C{channel}_T{timepoint}.tif
    - *_T{timepoint}.tif

    Returns a pattern string with {t:04d} and optionally {c} placeholders,
    or None if no pattern could be detected.
    """
    import re
    from pathlib import Path

    raw_path = Path(raw_dir)
    if not raw_path.is_dir():
        return None

    # Find all TIFF files
    tif_files = list(raw_path.glob("*.tif")) + list(raw_path.glob("*.tiff"))
    if not tif_files:
        return None

    # Try to detect pattern from first file
    sample_file = tif_files[0].name

    # Pattern 1: *_C{ch}_T{tp}.tif (multi-channel with channel and timepoint)
    match = re.match(r'(.+)_C(\d+)_T(\d+)\.tiff?$', sample_file, re.IGNORECASE)
    if match:
        prefix = match.group(1)
        # Count digits in timepoint to determine padding
        tp_digits = len(match.group(3))
        return f"{prefix}_C{{c}}_T{{t:0{tp_digits}d}}.tif"

    # Pattern 2: *_T{tp}.tif (single channel with timepoint only)
    match = re.match(r'(.+)_T(\d+)\.tiff?$', sample_file, re.IGNORECASE)
    if match:
        prefix = match.group(1)
        tp_digits = len(match.group(2))
        return f"{prefix}_T{{t:0{tp_digits}d}}.tif"

    # Pattern 3: Check if files have T### anywhere in the name
    match = re.search(r'T(\d+)', sample_file)
    if match:
        tp_digits = len(match.group(1))
        # Replace the T### with placeholder
        pattern = re.sub(r'T\d+', f'T{{t:0{tp_digits}d}}', sample_file)
        # Also check for C# channel marker
        pattern = re.sub(r'_C\d+', '_C{c}', pattern)
        return pattern

    return None


def run_features(raw: str, track_dir: str, out_root: Path, params: dict[str, str], append: bool = False) -> str:
    """Run GPU feature measurements with all parameters and multi-compartment support.

    Parameters
    ----------
    raw : str
        Path to raw/preprocessed image directory
    track_dir : str
        Path to tracked mask directory
    out_root : Path
        Project root directory (features will be saved to out_root/FEATURES/)
        OR if out_root already ends with FEATURES, use it directly
    params : Dict[str, str]
        Feature extraction parameters
    append : bool
        If True, append to existing CSV instead of overwriting
    """
    # Handle case where out_root is already FEATURES directory
    if out_root.name == "FEATURES":
        features_dir = out_root
    else:
        features_dir = out_root / "FEATURES"
    features_dir.mkdir(parents=True, exist_ok=True)

    # Get output filename from params
    out_csv_name = str(get_param(params, "feat_out_csv_name", "features.csv"))
    features_csv = features_dir / out_csv_name

    # Get compartments to measure
    compartments_str = str(get_param(params, "feat_compartments", "nuclei"))
    compartments = [c.strip() for c in compartments_str.split(",") if c.strip()]

    # Get input source and resolve to actual raw directory
    feat_input_source = str(get_param(params, "feat_input_source", "Auto (use latest preprocessing)"))

    # Resolve input source to actual directory
    if feat_input_source == "Auto (use latest preprocessing)":
        # Use the raw parameter as-is (original behavior)
        resolved_raw = raw
    else:
        # Use the specified preprocessing directory
        # raw is typically the original file path, we need to find the preprocessing output
        raw_path = Path(raw)
        if raw_path.is_file():
            # If raw is a file, look in project root for preprocessing folders
            project_root = out_root
            preprocessing_path = project_root / feat_input_source
            if preprocessing_path.exists():
                resolved_raw = str(preprocessing_path)
            else:
                st.warning(f"Preprocessing directory not found: {preprocessing_path}, using original raw path")
                resolved_raw = raw
        else:
            # raw is already a directory
            resolved_raw = raw

    # Use the refactored bfs2.features module for feature extraction
    if True:  # Feature extraction code path
        st.info("Running feature extraction with multi-compartment support")

        # Store individual compartment results
        compartment_csvs = []

        try:
            import argparse

            from bfs2.features import run_feature_extraction

            # Get GPU metrics and convert UI naming to script naming
            gpu_metrics_str = str(get_param(params, "feat_gpu_metrics", "gpu_volume,int_mean"))
            # Convert "gpu_volume" back to "voxels" for the feature extraction module
            gpu_metrics_legacy = gpu_metrics_str.replace("gpu_volume", "voxels")

            # Get timepoint range (0-based)
            t_start = str(get_param(params, "feat_t_start", "0"))
            t_stop = str(get_param(params, "feat_t_stop", "auto"))
            if t_stop == "auto" or t_stop == "-1" or t_stop == "0":
                t_stop = None  # Script interprets None as "all"

            # Get GPU mode
            gpu_mode = str(get_param(params, "feat_gpu_mode", "auto"))

            # Get mask patterns for base compartments
            mask_pattern_nuclei = str(get_param(params, "feat_mask_pattern_nuclei", "*_tracked.tif"))
            mask_pattern_nuclei_seg = str(get_param(params, "feat_mask_pattern_nuclei_seg", "*_cp_masks.tif"))
            mask_pattern_cyto = str(get_param(params, "feat_mask_pattern_cyto", "*_cyto.tif"))
            mask_pattern_cyto_seg = str(get_param(params, "feat_mask_pattern_cyto_seg", "*_cyto.tif"))

            # Process each compartment
            for comp_idx, compartment in enumerate(compartments):
                st.info(f"Processing compartment: {compartment} ({comp_idx + 1}/{len(compartments)})")

                # Determine mask pattern for this compartment
                if compartment == "nuclei":
                    # Base compartment: tracked nuclei
                    mask_pattern = mask_pattern_nuclei
                    comp_track_dir = track_dir

                elif compartment == "nuclei_seg":
                    # Base compartment: segmentation masks (untracked)
                    mask_pattern = mask_pattern_nuclei_seg
                    # For segmentation masks, use segment output directory
                    segment_dir = str(get_param(params, "segment_output_dir", ""))
                    if segment_dir and Path(segment_dir).exists():
                        comp_track_dir = segment_dir
                        st.info(f"✓ Using segmentation masks from: {segment_dir}")
                    else:
                        # Fall back to track_dir if segment_dir not set
                        comp_track_dir = track_dir
                        st.info(f"Using masks from: {track_dir}")

                elif compartment == "whole_cell":
                    # Base compartment: relabeled cell masks
                    # Check for tracked cyto masks (relabeled cell masks)
                    tracked_cyto_pattern = mask_pattern_cyto.replace(".tif", "_tracked.tif")
                    test_files = list(Path(track_dir).glob(tracked_cyto_pattern))

                    if test_files:
                        mask_pattern = tracked_cyto_pattern
                        st.info(f"✓ Using relabeled cell masks: {mask_pattern}")
                    else:
                        st.error("⚠ No relabeled cell masks found!")
                        st.error("💡 Run tracking with 'Relabel Cytoplasm Masks' enabled first")
                        st.stop()
                    comp_track_dir = track_dir

                elif compartment == "whole_cell_seg":
                    # Base compartment: cell segmentation masks (untracked)
                    mask_pattern = mask_pattern_cyto_seg
                    # For segmentation masks, use segment output directory
                    segment_dir = str(get_param(params, "segment_output_dir", ""))
                    if segment_dir and Path(segment_dir).exists():
                        comp_track_dir = segment_dir
                        st.info(f"✓ Using cell segmentation masks from: {segment_dir}")
                    else:
                        comp_track_dir = track_dir
                        st.info(f"Using masks from: {track_dir}")

                elif compartment == "cytoplasm":
                    # Derived compartment: compute (cell - nuclei)
                    st.info("Computing cytoplasm masks (cell - nuclei)...")

                    # Create temporary directory for cytoplasm masks
                    cytoplasm_dir = features_dir / "temp_cytoplasm_masks"
                    cytoplasm_dir.mkdir(parents=True, exist_ok=True)

                    # Compute cytoplasm masks
                    num_computed = compute_cytoplasm_masks(
                        nuclei_tracked_dir=Path(track_dir),
                        cell_tracked_dir=Path(track_dir),
                        output_dir=cytoplasm_dir,
                        params=params
                    )

                    if num_computed == 0:
                        st.error("Failed to compute cytoplasm masks. Skipping this compartment.")
                        continue

                    st.success(f"✓ Computed {num_computed} cytoplasm masks")

                    # Use computed cytoplasm masks
                    mask_pattern = "*_cytoplasm.tif"
                    comp_track_dir = str(cytoplasm_dir)

                else:
                    st.warning(f"Unknown compartment '{compartment}', skipping")
                    continue

                # Create temporary output CSV for this compartment
                comp_csv = features_dir / f"temp_{compartment}_{out_csv_name}"

                # Build argparse.Namespace for run_feature_extraction
                t_start_int = int(t_start) if t_start else 0
                t_stop_int = int(t_stop) if t_stop else None
                prefetch_val = int(get_param(params, "feat_prefetch", "16"))

                # Auto-detect raw pattern if raw is a directory
                raw_pattern = None
                if Path(resolved_raw).is_dir():
                    raw_pattern = detect_raw_pattern(resolved_raw)
                    if raw_pattern:
                        st.info(f"  Auto-detected raw pattern: {raw_pattern}")
                    else:
                        st.warning(f"  Could not auto-detect raw pattern from {resolved_raw}")

                # Extract scene_id from track_dir path (e.g., "3500006256_19_raw_converted_S0")
                scene_id = Path(comp_track_dir).name

                # Get clean input source name for column suffix
                input_source_name = None
                if feat_input_source and feat_input_source != "Auto (use latest preprocessing)":
                    input_source_name = feat_input_source
                elif Path(resolved_raw).is_dir():
                    # Try to extract from resolved_raw path
                    # e.g., .../FixedOffsetCorrected/scene_name -> FixedOffsetCorrected
                    input_source_name = Path(resolved_raw).parent.name

                args = argparse.Namespace(
                    raw=resolved_raw,
                    raw_pattern=raw_pattern,
                    masks=comp_track_dir,
                    mask_pattern=mask_pattern,
                    channels=str(get_param(params, "feat_channels", "0")),
                    out=str(comp_csv),
                    append=append,  # Use passed append flag for multi-scene accumulation
                    t_start=t_start_int,
                    t_stop=t_stop_int,
                    norm=str(get_param(params, "feat_norm", "none")),
                    p_low=float(get_param(params, "feat_p_low", 1.0)),
                    p_high=float(get_param(params, "feat_p_high", 99.0)),
                    gpu=gpu_mode,
                    require_gpu=str(get_param(params, "feat_require_gpu", "True")) == "True",
                    gpu_metrics=gpu_metrics_legacy,
                    gpu_slots=int(get_param(params, "feat_gpu_slots", "2")),
                    free_gpu_between_tp=str(get_param(params, "feat_free_gpu_between_tp", "False")) == "True",
                    workers=int(get_param(params, "feat_workers", "2")),
                    channels_threads=int(get_param(params, "feat_channels_threads", "1")),
                    prefetch=prefetch_val if prefetch_val > 0 else None,
                    mem_budget_gb=None,
                    # Use voxel_xy_um/voxel_z_um from processing_parameter.csv (metadata-extracted)
                    voxel_xy_um=float(get_param(params, "voxel_xy_um", None) or 0),
                    voxel_z_um=float(get_param(params, "voxel_z_um", None) or 0),
                    # New: scene identifier and input source for CSV output
                    scene_id=scene_id,
                    input_source=input_source_name,
                )

                st.info(f"Running features [{compartment}]: {Path(comp_track_dir).name} -> {comp_csv.name}")
                st.info(f"Metrics: {gpu_metrics_str} | Mask: {mask_pattern}")

                run_feature_extraction(args)
                st.success(f"Features complete [{compartment}]: {comp_csv}")

                # Store the path to this compartment's CSV
                compartment_csvs.append((compartment, comp_csv))

            # Combine all compartment CSVs into a single output
            if len(compartment_csvs) > 0:
                st.info(f"Combining {len(compartment_csvs)} compartment result(s)...")

                combined_dfs = []
                for comp_name, comp_csv_path in compartment_csvs:
                    if comp_csv_path.exists():
                        df = pd.read_csv(comp_csv_path)
                        df['compartment'] = comp_name
                        combined_dfs.append(df)
                        # Clean up temporary file
                        try:
                            comp_csv_path.unlink()
                        except Exception:
                            pass

                if combined_dfs:
                    final_df = pd.concat(combined_dfs, ignore_index=True)
                    # Append to existing CSV if append=True, otherwise overwrite
                    if append and features_csv.exists():
                        final_df.to_csv(features_csv, mode='a', index=False, header=False)
                        st.success(f"Appended features: {features_csv} ({len(final_df)} rows)")
                    else:
                        final_df.to_csv(features_csv, index=False)
                        st.success(f"Combined features saved: {features_csv} ({len(final_df)} rows, {len(compartments)} compartments)")
                else:
                    st.warning("No compartment results to combine")

            # Clean up temporary cytoplasm masks directory if it exists
            cytoplasm_temp_dir = features_dir / "temp_cytoplasm_masks"
            if cytoplasm_temp_dir.exists():
                try:
                    import shutil
                    shutil.rmtree(cytoplasm_temp_dir)
                    st.info("✓ Cleaned up temporary cytoplasm masks")
                except Exception as e:
                    st.warning(f"Could not clean up temporary cytoplasm masks: {e}")

        except Exception as e:
            st.error(f"Feature extraction error: {e}")
            import traceback
            st.code(traceback.format_exc())
    # Run CellProfiler measurements if any are enabled
    run_cellprofiler_measurements(raw, track_dir, features_dir, params, features_csv)

    return str(features_csv)


def run_cellprofiler_measurements(
    raw: str,
    track_dir: str,
    features_dir: Path,
    params: dict[str, str],
    gpu_features_csv: Path
) -> None:
    """
    Run CellProfiler measurements using cp_measure package.

    This function processes each timepoint, running enabled measurements
    and merging results with the GPU features CSV.
    """
    from bfs2.features.cp_measure_wrapper import (
        CPMeasureConfig,
        check_cp_measure_available,
        convert_cp_results_to_dataframe,
        run_cp_measurements,
    )
    from bfs2.features.image_utils import _extract_timepoint_from_filename

    # Build config from params
    config = CPMeasureConfig.from_params(params, get_param)

    # Check if any CP measurements are enabled
    if not config.any_enabled():
        return

    if not check_cp_measure_available():
        st.warning("cp_measure not installed. Skipping CellProfiler measurements. Install with: pip install cp_measure")
        return

    import glob
    import logging
    import re

    import pandas as pd
    import tifffile

    # Suppress Streamlit ScriptRunContext warnings that occur during threaded GPU operations
    # These warnings are harmless but noisy - they occur when GPU libraries try to access
    # streamlit session state from worker threads
    logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)

    # Extract scene_id from track_dir path (e.g., "3500006256_19_raw_converted_S0")
    scene_id = Path(track_dir).name

    st.info(f"Running CellProfiler measurements (channel={config.intensity_channel}, mask={config.primary_mask}, use_gpu={config.use_gpu}, scene={scene_id})...")

    # Find mask files
    mask_pattern = str(get_param(params, "feat_mask_pattern", "*_tracked.tif"))
    # Handle both nuclei and cyto patterns for primary mask type
    if config.primary_mask == "tracked" or config.primary_mask == "nuclei":
        mask_pattern = str(get_param(params, "feat_mask_pattern_nuclei", "*_tracked.tif"))
    elif config.primary_mask == "cytoplasm":
        mask_pattern = str(get_param(params, "feat_mask_pattern_cyto", "*_cyto.tif"))

    mask_files = sorted(glob.glob(str(Path(track_dir) / mask_pattern)))

    if not mask_files:
        st.warning(f"No mask files found matching pattern: {mask_pattern}")
        return

    # Determine timepoint range (0-based)
    t_start = int(get_param(params, "feat_t_start", 0))
    t_stop_str = str(get_param(params, "feat_t_stop", "auto"))

    # Auto-detect raw pattern if raw is a directory
    raw_path = Path(raw)
    raw_pattern = None
    if raw_path.is_dir():
        raw_pattern = detect_raw_pattern(str(raw_path))
        if not raw_pattern:
            st.warning("Could not auto-detect raw image pattern")

    # Collect all CP measurements
    all_cp_results = []

    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()

    # Track which timepoints have been processed to avoid duplicates
    processed_timepoints = set()

    for i, mask_file in enumerate(mask_files):
        progress_bar.progress((i + 1) / len(mask_files))

        # Extract timepoint from filename using the same function as feature extraction
        mask_filename = Path(mask_file).name
        t = _extract_timepoint_from_filename(mask_filename)
        if t is None:
            # Fallback to old regex or index-based
            match = re.search(r'T(\d+)', Path(mask_file).stem)
            if match:
                t = int(match.group(1))
            else:
                t = i  # Use 0-based index as fallback

        # Check if within timepoint range
        if t < t_start:
            continue
        if t_stop_str != "auto" and t_stop_str != "-1" and t_stop_str != "0":
            if t > int(t_stop_str):
                continue

        # Skip if we've already processed this timepoint
        if t in processed_timepoints:
            continue
        processed_timepoints.add(t)

        status_text.text(f"Processing CellProfiler measurements: T{t}")

        try:
            # Load mask
            mask = tifffile.imread(mask_file)
            while mask.ndim > 3 and mask.shape[0] == 1:
                mask = mask[0]

            # Handle 2D masks
            if mask.ndim == 2:
                mask = mask[np.newaxis, :, :]  # Add Z dimension

            # Load primary channel image
            if raw_path.is_file():
                # Single file (ND2, CZI, etc.)
                from bioio import BioImage
                bio = BioImage(str(raw_path))
                # Use t directly (0-based) for BioImage T index
                image = bio.get_image_data("ZYX", T=t, C=config.intensity_channel)

                # Load second channel for colocalization
                second_image = None
                if config.enable_pearson or config.enable_manders or config.enable_costes or config.enable_rwc:
                    second_image = bio.get_image_data("ZYX", T=t, C=config.second_channel)
            else:
                # Directory of TIFFs - use pattern-based lookup like feature extraction
                image = None

                if raw_pattern and "{t" in raw_pattern:
                    # Use templated pattern - handle both {t} and {c} placeholders
                    format_kwargs = {"t": t}
                    if "{c" in raw_pattern:
                        format_kwargs["c"] = config.intensity_channel
                    raw_file = raw_path / raw_pattern.format(**format_kwargs)
                    if raw_file.exists():
                        image = tifffile.imread(str(raw_file))
                else:
                    # Try multiple glob patterns to find matching raw file
                    search_patterns = [
                        f"*_T{t:04d}*.tif",
                        f"*_T{t:03d}*.tif",
                        f"*_T{t:02d}*.tif",
                        f"*_T{t}*.tif",
                        f"*T{t:04d}*.tif",
                        f"*T{t:03d}*.tif",
                        f"*T{t}*.tif",
                    ]
                    for pattern in search_patterns:
                        raw_files = list(raw_path.glob(pattern))
                        if raw_files:
                            image = tifffile.imread(str(raw_files[0]))
                            break

                if image is None:
                    st.warning(f"  CP: No raw file found for t={t} in {raw_path}")
                    continue

                while image.ndim > 3 and image.shape[0] == 1:
                    image = image[0]

                # Handle 2D images
                if image.ndim == 2:
                    image = image[np.newaxis, :, :]

                second_image = None

            # Run CellProfiler measurements
            # Note: run_cp_measurements handles normalization and label relabeling internally
            cp_results = run_cp_measurements(
                mask=mask,
                image=image,
                config=config,
                second_image=second_image,
                second_mask=None,
            )

            # Convert to dataframe rows with channel, mask, and scene metadata
            cp_df = convert_cp_results_to_dataframe(
                cp_results,
                mask,
                timepoint=t,
                channel=config.intensity_channel,
                mask_type=config.primary_mask,
                scene_id=scene_id,
            )

            # Diagnostic: compare object counts and track_ids
            mask_unique = np.unique(mask)
            mask_labels = mask_unique[mask_unique > 0]
            mask_objects = len(mask_labels)
            cp_objects = len(cp_df)
            if mask_objects != cp_objects:
                st.warning(f"  T{t}: Object count mismatch - mask has {mask_objects}, CP has {cp_objects}")

            # Show sample track_ids for debugging
            if len(cp_df) > 0:
                cp_track_ids = sorted(cp_df['track_id'].unique())[:5]
                mask_track_ids = sorted(mask_labels)[:5]
                if cp_track_ids != mask_track_ids:
                    st.warning(f"  T{t}: Track ID mismatch - mask labels: {mask_track_ids}, CP track_ids: {cp_track_ids}")

            if len(cp_df) > 0:
                all_cp_results.append(cp_df)

        except Exception as e:
            st.warning(f"Error processing CellProfiler measurements at T{t}: {e}")
            continue

    progress_bar.progress(1.0)
    status_text.empty()

    if all_cp_results:
        # Concatenate all timepoint results
        cp_df = pd.concat(all_cp_results, ignore_index=True)

        # Check for and remove duplicate entries
        # Use scene_id in the key if available
        dup_keys = ['scene_id', 'track_id', 'timepoint'] if 'scene_id' in cp_df.columns else ['track_id', 'timepoint']
        duplicates = cp_df.duplicated(subset=dup_keys, keep='first')
        n_duplicates = duplicates.sum()
        if n_duplicates > 0:
            st.warning(f"  Removing {n_duplicates} duplicate {dup_keys} entries from CP results")
            cp_df = cp_df[~duplicates]

        # Try to merge with GPU features
        if gpu_features_csv.exists():
            try:
                gpu_df_full = pd.read_csv(gpu_features_csv, na_values=[], keep_default_na=False)

                # Determine merge keys - use scene_id if available in both dataframes
                has_scene_id = 'scene_id' in gpu_df_full.columns and 'scene_id' in cp_df.columns
                if has_scene_id:
                    merge_keys = ['scene_id', 'timepoint', 'track_id']
                else:
                    merge_keys = ['timepoint', 'track_id']

                # Ensure consistent dtypes for merge keys
                gpu_df_full['track_id'] = gpu_df_full['track_id'].astype(np.int64)
                gpu_df_full['timepoint'] = gpu_df_full['timepoint'].astype(np.int64)
                cp_df['track_id'] = cp_df['track_id'].astype(np.int64)
                cp_df['timepoint'] = cp_df['timepoint'].astype(np.int64)

                # CRITICAL FIX: Filter GPU features to only the current scene before merging
                # The features.csv file may contain data from multiple scenes (batch processing),
                # but CP features are only generated for the current scene (scene_id).
                # We must filter to only merge with the current scene's GPU features.
                if has_scene_id:
                    gpu_df = gpu_df_full[gpu_df_full['scene_id'] == scene_id].copy()
                    gpu_df_other_scenes = gpu_df_full[gpu_df_full['scene_id'] != scene_id].copy()
                    st.info(f"  Filtered GPU features: {len(gpu_df)} rows for scene '{scene_id}' (out of {len(gpu_df_full)} total)")
                else:
                    gpu_df = gpu_df_full.copy()
                    gpu_df_other_scenes = pd.DataFrame()

                # Drop any existing cp_ columns from CURRENT SCENE ONLY to avoid duplicates on re-run
                # Other scenes keep their CP data (they were processed in previous iterations)
                existing_cp_cols = [c for c in gpu_df.columns if c.startswith('cp_')]
                if existing_cp_cols:
                    gpu_df = gpu_df.drop(columns=existing_cp_cols)
                    st.info(f"  Dropped {len(existing_cp_cols)} existing CP columns from current scene")

                # Check for and remove duplicates in BOTH dataframes before merge
                gpu_dups = gpu_df.duplicated(subset=merge_keys, keep='first')
                cp_dups = cp_df.duplicated(subset=merge_keys, keep='first')
                if gpu_dups.sum() > 0:
                    st.warning(f"  Removing {gpu_dups.sum()} duplicate rows from GPU features")
                    gpu_df = gpu_df[~gpu_dups]
                if cp_dups.sum() > 0:
                    st.warning(f"  Removing {cp_dups.sum()} duplicate rows from CP features")
                    cp_df = cp_df[~cp_dups]

                # Sort both dataframes by the merge keys
                gpu_df = gpu_df.sort_values(merge_keys).reset_index(drop=True)
                cp_df = cp_df.sort_values(merge_keys).reset_index(drop=True)

                # Save temp tables for debugging
                gpu_temp_csv = features_dir / "temp_gpu_features.csv"
                cp_temp_csv = features_dir / "temp_cp_features.csv"
                gpu_df.to_csv(gpu_temp_csv, index=False)
                cp_df.to_csv(cp_temp_csv, index=False)
                st.info(f"  Saved temp tables: {gpu_temp_csv.name}, {cp_temp_csv.name}")

                # Show key columns for debugging
                st.info(f"  GPU columns: {list(gpu_df.columns[:10])}...")
                st.info(f"  CP columns: {list(cp_df.columns[:10])}...")

                # Show sample keys from each table
                if len(gpu_df) > 0:
                    sample_gpu = gpu_df[merge_keys].head(3).to_dict('records')
                    st.info(f"  GPU sample keys: {sample_gpu}")
                if len(cp_df) > 0:
                    sample_cp = cp_df[merge_keys].head(3).to_dict('records')
                    st.info(f"  CP sample keys: {sample_cp}")

                # Diagnostic: Check for key mismatches before merge
                if has_scene_id:
                    gpu_keys = set(zip(gpu_df['scene_id'], gpu_df['timepoint'], gpu_df['track_id']))
                    cp_keys = set(zip(cp_df['scene_id'], cp_df['timepoint'], cp_df['track_id']))
                else:
                    gpu_keys = set(zip(gpu_df['timepoint'], gpu_df['track_id']))
                    cp_keys = set(zip(cp_df['timepoint'], cp_df['track_id']))
                only_in_gpu = len(gpu_keys - cp_keys)
                only_in_cp = len(cp_keys - gpu_keys)
                matching = len(gpu_keys & cp_keys)
                st.info(f"  GPU rows: {len(gpu_df)}, CP rows: {len(cp_df)}, matching keys: {matching} (using {merge_keys})")
                if only_in_gpu > 0 or only_in_cp > 0:
                    st.warning(f"  Key mismatch: {only_in_gpu} only in GPU, {only_in_cp} only in CP")

                # Merge on scene_id, timepoint, and track_id (left join to keep GPU features as base)
                st.info(f"  Performing merge with keys: {merge_keys}")
                merged_df = gpu_df.merge(cp_df, on=merge_keys, how="left")
                st.info(f"  Merge result: {len(merged_df)} rows, {len(merged_df.columns)} columns")

                # Combine merged current scene with other scenes (which may already have CP data)
                if len(gpu_df_other_scenes) > 0:
                    # Ensure both dataframes have the same CP columns for proper concatenation
                    # Other scenes may already have CP data from previous iterations
                    all_cp_cols = {c for c in merged_df.columns if c.startswith('cp_')}
                    all_cp_cols.update(c for c in gpu_df_other_scenes.columns if c.startswith('cp_'))

                    # Add missing CP columns to both dataframes
                    for col in all_cp_cols:
                        if col not in merged_df.columns:
                            merged_df[col] = np.nan
                        if col not in gpu_df_other_scenes.columns:
                            gpu_df_other_scenes[col] = np.nan

                    # Count how many other scenes have CP data
                    other_scenes_with_cp = 0
                    if all_cp_cols:
                        sample_cp_col = list(all_cp_cols)[0]
                        other_scenes_with_cp = gpu_df_other_scenes[sample_cp_col].notna().sum()

                    merged_df = pd.concat([merged_df, gpu_df_other_scenes], ignore_index=True)
                    st.info(f"  Combined with {len(gpu_df_other_scenes)} rows from other scenes ({other_scenes_with_cp} with existing CP data)")

                # Sort final result
                merged_df = merged_df.sort_values(merge_keys).reset_index(drop=True)

                # Diagnostic: Check how many CP values are non-null after merge
                cp_cols = [c for c in merged_df.columns if c.startswith('cp_')]
                st.info(f"  CP columns in merged result: {cp_cols[:5]}...")
                if cp_cols:
                    non_null = merged_df[cp_cols[0]].notna().sum()
                    st.info(f"  After merge: {non_null}/{len(merged_df)} rows have CP values")
                    # Save merged result for debugging
                    merged_temp = features_dir / "temp_merged_features.csv"
                    merged_df.to_csv(merged_temp, index=False)
                    st.info(f"  Saved merged temp: {merged_temp.name}")

                merged_df.to_csv(gpu_features_csv, index=False)
                st.success(f"CellProfiler measurements merged: {len(cp_df)} CP rows into {len(merged_df)} total rows")
            except Exception as e:
                # Save CP results separately
                cp_csv = features_dir / "cp_features.csv"
                cp_df.to_csv(cp_csv, index=False)
                st.warning(f"Saved CP measurements separately to {cp_csv.name} (merge failed: {e})")
        else:
            # Save CP results
            cp_csv = features_dir / "cp_features.csv"
            cp_df.to_csv(cp_csv, index=False)
            st.success(f"Saved CP measurements to {cp_csv.name}")
    else:
        st.warning("No CellProfiler measurements were extracted")


def launch_napari_viewer(
    raw_dir: str,
    mask_dir: str,
    positions: list[str] | None = None,
    image_channels: list[int] | None = None,
    mask_channels: list[int] | None = None
) -> None:
    """Launch Napari viewer in separate process."""
    viewer_script = Path(__file__).parent / "scripts" / "visualize_tracks.py"
    if not viewer_script.exists():
        st.error(f"Viewer script not found: {viewer_script}")
        return

    cmd = [sys.executable, str(viewer_script), "--raw_dir", raw_dir, "--mask_dir", mask_dir]

    # Add optional position filter
    if positions:
        cmd.extend(["--positions", ",".join(positions)])

    # Add optional image channels
    if image_channels:
        cmd.extend(["--image_channels", ",".join(map(str, image_channels))])

    # Add optional mask channels
    if mask_channels:
        cmd.extend(["--mask_channels", ",".join(map(str, mask_channels))])

    try:
        import platform
        if platform.system() == "Windows":
            subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE)
        else:
            subprocess.Popen(cmd)
        st.success("Launched Napari viewer in separate process")
    except Exception as e:
        st.error(f"Failed to launch Napari: {e}")


# ==================== STREAMLIT UI ====================

st.set_page_config(page_title="BFS 2.0 Pipeline", layout="wide")
st.title("BFS 2.0: 3D Nuclei Segmentation Pipeline")

# Sidebar configuration
with st.sidebar:
    st.header("Configuration")

    # Initialize project_root from session state or default
    if 'project_root_value' not in st.session_state:
        st.session_state['project_root_value'] = str((Path.cwd() / "project").resolve())

    # Project root text input - use session state value
    project_root_input = st.text_input(
        "Project Root",
        value=st.session_state['project_root_value'],
        key="project_root"
    )

    # Update session state when changed
    if project_root_input != st.session_state['project_root_value']:
        st.session_state['project_root_value'] = project_root_input

    project_root = Path(project_root_input)
    configs_dir = project_root / "configs"
    params_csv_path = configs_dir / "processing_parameters.csv"

    # Parameter management
    st.subheader("Parameters")

    if st.button("Create/Load Default Parameters"):
        ensure_default_params(params_csv_path)
        st.success(f"Parameters loaded: {params_csv_path}")

    params = ensure_default_params(params_csv_path)

    # Always update project_root in CSV to match the current UI value
    # (ensures the CSV reflects what the user entered, not the hardcoded default)
    current_project_root = str(project_root)
    saved_project_root = get_param(params, "project_root", "")
    if saved_project_root != current_project_root:
        update_params_in_csv(params_csv_path, {"project_root": current_project_root})
        # Reload params to reflect the update
        params = load_params_csv(params_csv_path)

    uploaded_csv = st.file_uploader("Import Parameters CSV", type=["csv"])
    if uploaded_csv is not None:
        try:
            df = pd.read_csv(uploaded_csv)
            save_params_csv(params_csv_path, df.to_dict(orient="records"))
            params = load_params_csv(params_csv_path)
            st.success("Parameters imported")
        except Exception as e:
            st.error(f"Import failed: {e}")

    if st.button("Export Parameters CSV"):
        # Save channel metadata before exporting (if available)
        if 'bio_metadata' in st.session_state and st.session_state['bio_metadata']:
            meta = st.session_state['bio_metadata']
            channels = meta.get('channels', [])
            if channels:
                # Skip if channel names are generic/useless (e.g., 'Channel:0:0')
                is_generic = all('Channel:' in str(ch) and ':' in str(ch) for ch in channels)
                if not is_generic:
                    # Save channel metadata using update_params_in_csv with remove_prefix
                    channel_updates = {'channel_count': str(len(channels))}
                    for idx, ch_name in enumerate(channels):
                        channel_updates[f'ch{idx}_name'] = ch_name
                    update_params_in_csv(params_csv_path, channel_updates, remove_prefix='ch')
                    st.caption(f"✓ Updated CSV with {len(channels)} channel names before export")

        st.download_button(
            "Download CSV",
            data=params_csv_path.read_text(),
            file_name="processing_parameters.csv",
            mime="text/csv"
        )

    st.caption(f"CSV: {params_csv_path}")

# Main tabs
tabs = st.tabs(["Load Data", "Preprocessing", "Segment", "Features", "Classification", "Track", "Postprocessing", "Visualize", "Pipeline"])

# ==================== TAB: LOAD DATA ====================

with tabs[0]:
    st.subheader("Load Data")

    # Debug mode toggle
    debug_mode_load = st.checkbox(
        "🐛 Debug Mode (Verbose Console Logging)",
        value=get_param(params, "debug_mode", False),
        key="debug_mode_load_data",
        help="Enable verbose debug output to console for troubleshooting"
    )

    # Initialize session state for input mode and dataset paths if not exists
    if 'input_mode' not in st.session_state:
        st.session_state['input_mode'] = get_param(params, "input_mode", "Single Path")
    if 'dataset_paths' not in st.session_state:
        st.session_state['dataset_paths'] = None
    if 'csv_filepath' not in st.session_state:
        st.session_state['csv_filepath'] = None

    # Restore CSV from previous session if exists
    raw_param = get_param(params, "raw", "")
    if raw_param and Path(raw_param).suffix.lower() == '.csv' and Path(raw_param).exists():
        # CSV file path is saved - restore it
        if (st.session_state.get('csv_filepath') != raw_param or
            st.session_state.get('dataset_paths') is None):
            try:
                # Load CSV from disk
                dataset_df = pd.read_csv(raw_param)

                # Ensure required columns exist
                if 'path' in dataset_df.columns:
                    if 'File Path' in dataset_df.columns:
                        dataset_df = dataset_df.rename(columns={'File Path': 'path'})

                    # Initialize missing columns
                    if 'selected' not in dataset_df.columns:
                        dataset_df['selected'] = True
                    if 'valid' not in dataset_df.columns:
                        dataset_df['valid'] = dataset_df['path'].apply(
                            lambda p: is_url_path(str(p)) or safe_path_exists(str(p))
                        )
                    if 'scenes' not in dataset_df.columns:
                        dataset_df['scenes'] = 'all'
                    if 'tp_start' not in dataset_df.columns:
                        dataset_df['tp_start'] = ''
                    if 'tp_end' not in dataset_df.columns:
                        dataset_df['tp_end'] = ''
                    if 'channels' not in dataset_df.columns:
                        dataset_df['channels'] = ''

                    st.session_state['dataset_paths'] = dataset_df
                    st.session_state['csv_filepath'] = raw_param
                    st.session_state['input_mode'] = "CSV File of Paths"
            except Exception:
                # Failed to load CSV, clear it
                st.session_state['csv_filepath'] = None
                st.session_state['dataset_paths'] = None

    col1, col2 = st.columns([2, 1])

    with col1:
        # Radio button for input mode selection
        previous_mode = st.session_state.get('input_mode', "Single Path")
        input_mode = st.radio(
            "Input File Type",
            options=["Single Path", "CSV File of Paths"],
            index=0 if previous_mode == "Single Path" else 1,
            key="input_mode_radio",
            help="Choose between single file/directory input or batch processing from CSV"
        )

        # Detect mode change and clear appropriate session state
        if input_mode != previous_mode:
            if input_mode == "Single Path":
                # Switching to Single Path - clear CSV/directory data
                st.session_state['dataset_paths'] = None
                st.session_state['csv_filepath'] = None
                st.session_state['scanned_directory'] = None
            elif input_mode == "CSV File of Paths":
                # Switching to CSV mode - clear single path data
                st.session_state['scanned_directory'] = None

        st.session_state['input_mode'] = input_mode

        # Conditional UI based on input mode
        if input_mode == "Single Path":
            # Original single path input
            raw_path = st.text_input(
                "Input Path (ND2/CZI/OME-TIFF file or directory)",
                value=get_param(params, "raw", ""),
                key="raw_path",
                help="Enter a file path or directory path. If directory, will scan for all supported files."
            )

            # Check if path is a directory - if so, scan and treat like CSV mode
            if raw_path and safe_path_exists(raw_path) and safe_is_dir(raw_path):
                try:
                    # Check if we've already scanned this directory
                    if (st.session_state.get('scanned_directory') != raw_path or
                        st.session_state.get('dataset_paths') is None):

                        with st.spinner("Scanning directory for supported files..."):
                            # Scan directory (auto-populates from global settings)
                            dataset_df = scan_directory_for_files(raw_path, params)

                            # Initialize selection column
                            dataset_df['selected'] = True  # Auto-select all found files

                            # Save to CSV in the input directory with all configuration columns
                            # Use os.path.join for UNC path compatibility
                            if is_unc_path(raw_path):
                                csv_output_path = os.path.join(raw_path, "file_paths.csv")
                            else:
                                csv_output_path = Path(raw_path) / "file_paths.csv"
                            dataset_df[['path', 'scenes', 'tp_start', 'tp_end', 'channels']].rename(
                                columns={
                                    'path': 'File Path',
                                    'scenes': 'Scenes',
                                    'tp_start': 'Timepoint Start',
                                    'tp_end': 'Timepoint End',
                                    'channels': 'Channels'
                                }
                            ).to_csv(csv_output_path, index=False)

                            st.session_state['dataset_paths'] = dataset_df
                            st.session_state['scanned_directory'] = raw_path
                            st.session_state['csv_filepath'] = str(csv_output_path)

                            st.success(f"✓ Found {len(dataset_df)} files. Saved to: {csv_output_path}")

                            # Extract and save channel metadata from first valid file
                            if len(dataset_df) > 0 and dataset_df['valid'].iloc[0]:
                                first_file = dataset_df['path'].iloc[0]
                                try:
                                    meta = get_bio_metadata(first_file)

                                    # Store metadata in session state for Save/Export buttons
                                    if meta:
                                        st.session_state['bio_metadata'] = meta

                                    if meta:
                                        channels = meta.get('channels', [])
                                        if channels:
                                            # Skip if channel names are generic/useless
                                            is_generic = all('Channel:' in str(ch) and ':' in str(ch) for ch in channels)

                                            if not is_generic:
                                                params_to_update = {'channel_count': str(len(channels))}
                                                for idx, ch_name in enumerate(channels):
                                                    params_to_update[f'ch{idx}_name'] = ch_name

                                                update_params_in_csv(params_csv_path, params_to_update, remove_prefix='ch')
                                                st.caption(f"✓ Detected {len(channels)} channels: {', '.join(channels)}")
                                            else:
                                                st.caption("ℹ️ Generic channel names detected, will use filename-based detection")
                                except Exception as e:
                                    st.caption(f"⚠️ Could not extract channel metadata: {e}")
                    else:
                        # Use existing data from session state
                        dataset_df = st.session_state['dataset_paths']

                    # Display preview table with checkboxes (same as CSV mode)
                    st.markdown("**Files Found in Directory:**")

                    # Create display dataframe with status indicators
                    display_df = dataset_df.copy()
                    display_df['status'] = ' Valid'

                    # Ensure all configuration columns exist (for backward compatibility)
                    if 'scenes' not in display_df.columns:
                        display_df['scenes'] = 'all'
                    if 'tp_start' not in display_df.columns:
                        display_df['tp_start'] = ''
                    if 'tp_end' not in display_df.columns:
                        display_df['tp_end'] = ''
                    if 'channels' not in display_df.columns:
                        display_df['channels'] = ''

                    # Reorder columns: selected checkbox, path, processing params, status
                    # Ensure crop columns exist
                    crop_cols = ['crop_z_min', 'crop_z_max', 'crop_y_min', 'crop_y_max', 'crop_x_min', 'crop_x_max', 'crop_use_specific_timepoint', 'crop_timepoint']
                    for col in crop_cols:
                        if col not in display_df.columns:
                            display_df[col] = ''

                    display_df = display_df[['selected', 'path', 'scenes', 'tp_start', 'tp_end', 'channels'] + crop_cols + ['status']]

                    # Reset index for stable data_editor behavior
                    display_df = display_df.reset_index(drop=True)

                    # Add select/deselect all buttons
                    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 4])
                    with col_btn1:
                        if st.button("Select All", key="select_all_files_dir"):
                            dataset_df['selected'] = True
                            st.session_state['dataset_paths'] = dataset_df
                            st.rerun()
                    with col_btn2:
                        if st.button("Deselect All", key="deselect_all_files_dir"):
                            dataset_df['selected'] = False
                            st.session_state['dataset_paths'] = dataset_df
                            st.rerun()

                    # Editable dataframe with checkboxes and processing parameters
                    edited_df = st.data_editor(
                        display_df,
                        width='stretch',
                        height=200,
                        disabled=['path', 'status'],
                        key="dir_file_selector",
                        hide_index=True,
                        column_config={
                            "selected": st.column_config.CheckboxColumn(
                                "Select",
                                help="Select files to process",
                                width="small"
                            ),
                            "path": st.column_config.TextColumn(
                                "File Path",
                                width="large"
                            ),
                            "scenes": st.column_config.TextColumn(
                                "Scenes",
                                help="Scene selection: 'all', '0', '0,2,4', etc. (legacy)",
                                width="small"
                            ),
                            "tp_start": st.column_config.TextColumn(
                                "TP Start",
                                help="Timepoint start (empty = use global setting)",
                                width="small"
                            ),
                            "tp_end": st.column_config.TextColumn(
                                "TP End",
                                help="Timepoint end (empty = use global setting)",
                                width="small"
                            ),
                            "channels": st.column_config.TextColumn(
                                "Channels",
                                help="Channels to process: '0', '0,1', 'all' (empty = use global)",
                                width="small"
                            ),
                            "status": st.column_config.TextColumn(
                                "Status",
                                width="small"
                            ),
                            "crop_z_min": st.column_config.TextColumn("Crop Z Min", width="small"),
                            "crop_z_max": st.column_config.TextColumn("Crop Z Max", width="small"),
                            "crop_y_min": st.column_config.TextColumn("Crop Y Min", width="small"),
                            "crop_y_max": st.column_config.TextColumn("Crop Y Max", width="small"),
                            "crop_x_min": st.column_config.TextColumn("Crop X Min", width="small"),
                            "crop_x_max": st.column_config.TextColumn("Crop X Max", width="small"),
                            "crop_use_specific_timepoint": st.column_config.TextColumn("Use Crop TP", width="small"),
                            "crop_timepoint": st.column_config.TextColumn("Crop TP", width="small"),
                        }
                    )

                    # Update session state with edited selections and processing parameters
                    # Use .values to avoid index mismatch issues
                    dataset_df['selected'] = edited_df['selected'].values
                    dataset_df['scenes'] = edited_df['scenes'].values
                    dataset_df['tp_start'] = edited_df['tp_start'].values
                    dataset_df['tp_end'] = edited_df['tp_end'].values
                    dataset_df['channels'] = edited_df['channels'].values

                    # Update crop columns
                    crop_cols = ['crop_z_min', 'crop_z_max', 'crop_y_min', 'crop_y_max', 'crop_x_min', 'crop_x_max', 'crop_use_specific_timepoint', 'crop_timepoint']
                    for col in crop_cols:
                        if col in edited_df.columns:
                            dataset_df[col] = edited_df[col].values
                    st.session_state['dataset_paths'] = dataset_df

                    # Validation summary
                    selected_count = dataset_df['selected'].sum()
                    total_count = len(dataset_df)
                    st.info(f"📁 {total_count} files found | {selected_count} selected for processing")

                    # Per-file scene configuration UI
                    st.markdown("---")
                    st.markdown("**Configure Scenes Per File**")
                    st.caption("💡 Select a file below to configure which scenes to process for that specific file")

                    # File selector for scene configuration
                    file_paths_list = dataset_df['path'].tolist()
                    if file_paths_list:
                        selected_for_config = st.selectbox(
                            "Select file to configure scenes",
                            options=file_paths_list,
                            format_func=lambda x: safe_basename(x),
                            key="dir_scene_config_file_selector"
                        )

                        if selected_for_config and BIOIO_AVAILABLE:
                            # Get metadata for selected file
                            meta = get_bio_metadata(selected_for_config)
                            if meta and meta.get('scenes'):
                                n_scenes_config = len(meta['scenes'])
                                scene_names_config = meta['scenes']

                                st.caption(f"📁 {n_scenes_config} scenes detected in **{safe_basename(selected_for_config)}**")

                                # Get current scene selection for this file
                                current_scenes_str = dataset_df[dataset_df['path'] == selected_for_config]['scenes'].iloc[0]

                                # Parse current selection into boolean list
                                if current_scenes_str == 'all':
                                    scene_selections_config = [True] * n_scenes_config
                                else:
                                    try:
                                        selected_indices = [int(x) for x in current_scenes_str.split(',') if x.strip()]
                                        scene_selections_config = [i in selected_indices for i in range(n_scenes_config)]
                                    except (ValueError, AttributeError):
                                        scene_selections_config = [True] * n_scenes_config

                                # Checkbox grid (3 per row)
                                cols_per_row = 3
                                for row_start in range(0, n_scenes_config, cols_per_row):
                                    cols = st.columns(cols_per_row)
                                    for i in range(cols_per_row):
                                        idx = row_start + i
                                        if idx < n_scenes_config:
                                            with cols[i]:
                                                scene_name = scene_names_config[idx]
                                                scene_selections_config[idx] = st.checkbox(
                                                    f"{idx}: {scene_name}",
                                                    value=scene_selections_config[idx],
                                                    key=f"dir_file_scene_{selected_for_config}_{idx}"
                                                )

                                # Apply and Copy buttons
                                btn_col1, btn_col2 = st.columns([1, 1])
                                with btn_col1:
                                    if st.button("✓ Apply to This File", key="apply_scene_to_file_dir"):
                                        selected_indices = [i for i, sel in enumerate(scene_selections_config) if sel]
                                        if len(selected_indices) == n_scenes_config:
                                            new_scenes_str = "all"
                                        elif len(selected_indices) == 0:
                                            st.error("⚠️ At least one scene must be selected")
                                            new_scenes_str = None
                                        else:
                                            new_scenes_str = ",".join(map(str, selected_indices))

                                        if new_scenes_str:
                                            # Update dataset_df
                                            dataset_df.loc[dataset_df['path'] == selected_for_config, 'scenes'] = new_scenes_str
                                            st.session_state['dataset_paths'] = dataset_df

                                            # Re-save CSV with all configuration columns
                                            if is_unc_path(raw_path):
                                                csv_output_path = os.path.join(raw_path, "file_paths.csv")
                                            else:
                                                csv_output_path = Path(raw_path) / "file_paths.csv"
                                            dataset_df[['path', 'scenes', 'tp_start', 'tp_end', 'channels']].rename(
                                                columns={
                                                    'path': 'File Path',
                                                    'scenes': 'Scenes',
                                                    'tp_start': 'Timepoint Start',
                                                    'tp_end': 'Timepoint End',
                                                    'channels': 'Channels'
                                                }
                                            ).to_csv(csv_output_path, index=False)

                                            st.success(f"✓ Updated scenes for **{safe_basename(selected_for_config)}**: `{new_scenes_str}`")
                                            st.rerun()

                                with btn_col2:
                                    if st.button("📋 Copy to All Files", key="copy_scene_to_all_dir"):
                                        selected_indices = [i for i, sel in enumerate(scene_selections_config) if sel]
                                        if len(selected_indices) == n_scenes_config:
                                            new_scenes_str = "all"
                                        elif len(selected_indices) == 0:
                                            st.error("⚠️ At least one scene must be selected")
                                            new_scenes_str = None
                                        else:
                                            new_scenes_str = ",".join(map(str, selected_indices))

                                        if new_scenes_str:
                                            # Apply to all files
                                            dataset_df['scenes'] = new_scenes_str
                                            st.session_state['dataset_paths'] = dataset_df

                                            # Re-save CSV with all configuration columns
                                            if is_unc_path(raw_path):
                                                csv_output_path = os.path.join(raw_path, "file_paths.csv")
                                            else:
                                                csv_output_path = Path(raw_path) / "file_paths.csv"
                                            dataset_df[['path', 'scenes', 'tp_start', 'tp_end', 'channels']].rename(
                                                columns={
                                                    'path': 'File Path',
                                                    'scenes': 'Scenes',
                                                    'tp_start': 'Timepoint Start',
                                                    'tp_end': 'Timepoint End',
                                                    'channels': 'Channels'
                                                }
                                            ).to_csv(csv_output_path, index=False)

                                            st.success(f"✓ Applied scenes `{new_scenes_str}` to all {len(dataset_df)} files")
                                            st.rerun()

                            else:
                                st.caption("ℹ️ No scene metadata available for this file")
                        else:
                            if not BIOIO_AVAILABLE:
                                st.warning("⚠️ bioio library not available - cannot detect scenes")

                except Exception as e:
                    st.error(f"Failed to scan directory: {e}")
                    st.session_state['dataset_paths'] = None
                    st.session_state['scanned_directory'] = None
            else:
                # Single file mode - create minimal dataset_df for consistency
                # Check if we need to create/update the single file dataset
                needs_update = (
                    st.session_state.get('dataset_paths') is None or
                    st.session_state.get('scanned_directory') != raw_path or
                    len(st.session_state.get('dataset_paths', pd.DataFrame())) != 1
                )

                if needs_update and raw_path:
                    # Create single-row dataframe
                    path_exists = is_url_path(raw_path) or safe_path_exists(raw_path)

                    # Get processing parameters from params for auto-population
                    params_for_scan = {
                        'tp_range': st.session_state.get('tp_range', ''),
                        'channels_to_process': st.session_state.get('channels_to_process', ''),
                        'scene': st.session_state.get('scene_sel', '')
                    }

                    # Parse timepoint range
                    tp_start_val = ''
                    tp_end_val = ''
                    tp_range_str = params_for_scan.get('tp_range', '')
                    if tp_range_str and tp_range_str.strip():
                        from bfs2.preprocessing.denoise import parse_timepoint_range
                        try:
                            tp_range_parsed = parse_timepoint_range(tp_range_str)
                            if tp_range_parsed:
                                tp_start_val = str(tp_range_parsed[0])
                                tp_end_val = str(tp_range_parsed[1])
                        except Exception:
                            pass

                    # Get channels and scenes
                    channels_val = params_for_scan.get('channels_to_process', '')
                    if not channels_val or not channels_val.strip():
                        channels_val = ''

                    scene_val = params_for_scan.get('scene', '')
                    if not scene_val or not scene_val.strip():
                        scene_val = 'all'

                    dataset_df = pd.DataFrame({
                        'selected': [True],
                        'path': [raw_path],
                        'valid': [path_exists],
                        'scenes': [scene_val],
                        'tp_start': [tp_start_val],
                        'tp_end': [tp_end_val],
                        'channels': [channels_val]
                    })

                    st.session_state['dataset_paths'] = dataset_df
                    st.session_state['scanned_directory'] = raw_path  # Track single file path

                st.session_state['csv_filepath'] = None  # Clear CSV mode marker

                # Show "Configure Scenes Per File" UI for single file mode
                if raw_path and st.session_state.get('dataset_paths') is not None:
                    dataset_df = st.session_state['dataset_paths']

                    st.markdown("---")
                    st.markdown("**Configure Scenes Per File**")
                    st.caption(f"💡 Configure which scenes to process for **{safe_basename(raw_path)}**")

                    if dataset_df['valid'].iloc[0] and BIOIO_AVAILABLE:
                        # Get metadata for the file - use first valid file from dataset
                        # (raw_path may be a directory or CSV, not an image file)
                        first_valid = dataset_df[dataset_df['valid']]
                        if len(first_valid) > 0:
                            metadata_path = first_valid['path'].iloc[0]
                        else:
                            metadata_path = raw_path
                        meta = get_bio_metadata(metadata_path)

                        # Store metadata in session state for Save/Export buttons
                        if meta:
                            st.session_state['bio_metadata'] = meta

                        # Extract and save channel metadata to parameters CSV
                        if meta:
                            channels = meta.get('channels', [])
                            if channels:
                                try:
                                    # Skip if channel names are generic/useless (e.g., 'Channel:0:0')
                                    is_generic = all('Channel:' in str(ch) and ':' in str(ch) for ch in channels)

                                    if not is_generic:
                                        # Build updates dict with channel_count and ch*_name parameters
                                        params_to_update = {'channel_count': str(len(channels))}
                                        for idx, ch_name in enumerate(channels):
                                            params_to_update[f'ch{idx}_name'] = ch_name

                                        # Remove old ch*_name parameters and add new ones
                                        update_params_in_csv(params_csv_path, params_to_update, remove_prefix='ch')

                                        # Show success message inline without blocking
                                        st.caption(f"✓ Detected {len(channels)} channels: {', '.join(channels)}")
                                    else:
                                        st.caption("ℹ️ Generic channel names detected, will use filename-based detection")
                                except Exception as e:
                                    st.caption(f"⚠️ Could not save channel metadata: {e}")

                        if meta and meta.get('scenes'):
                            n_scenes_config = len(meta['scenes'])
                            scene_names_config = meta['scenes']

                            st.caption(f"📁 {n_scenes_config} scenes detected")

                            # Get current scene selection
                            current_scenes_str = dataset_df['scenes'].iloc[0]

                            # Parse current selection into boolean list
                            if current_scenes_str == 'all':
                                scene_selections_config = [True] * n_scenes_config
                            else:
                                try:
                                    selected_indices = [int(x) for x in str(current_scenes_str).split(',') if x.strip()]
                                    scene_selections_config = [i in selected_indices for i in range(n_scenes_config)]
                                except (ValueError, AttributeError):
                                    scene_selections_config = [True] * n_scenes_config

                            # Checkbox grid (3 per row)
                            cols_per_row = 3
                            for row_start in range(0, n_scenes_config, cols_per_row):
                                cols = st.columns(cols_per_row)
                                for i in range(cols_per_row):
                                    idx = row_start + i
                                    if idx < n_scenes_config:
                                        with cols[i]:
                                            scene_name = scene_names_config[idx]
                                            scene_selections_config[idx] = st.checkbox(
                                                f"{idx}: {scene_name}",
                                                value=scene_selections_config[idx],
                                                key=f"single_file_scene_{idx}"
                                            )

                            # Apply button (no "Copy to All Files" since it's single file)
                            if st.button("✓ Apply Scene Selection", key="apply_scene_to_single_file"):
                                selected_indices = [i for i, sel in enumerate(scene_selections_config) if sel]
                                if len(selected_indices) == n_scenes_config:
                                    new_scenes_str = "all"
                                elif len(selected_indices) == 0:
                                    st.error("⚠️ At least one scene must be selected")
                                    new_scenes_str = None
                                else:
                                    new_scenes_str = ",".join(map(str, selected_indices))

                                if new_scenes_str:
                                    # Update dataset_df
                                    dataset_df.loc[0, 'scenes'] = new_scenes_str
                                    st.session_state['dataset_paths'] = dataset_df
                                    st.success(f"✓ Updated scenes: `{new_scenes_str}`")
                                    st.rerun()

                        else:
                            st.caption("ℹ️ No scene metadata available for this file")
                    else:
                        if not dataset_df['valid'].iloc[0]:
                            st.warning("⚠️ File path is invalid - cannot detect scenes")
                        elif not BIOIO_AVAILABLE:
                            st.warning("⚠️ bioio library not available - cannot detect scenes")

        else:  # CSV File of Paths mode
            raw_path = ""  # Clear single path when in CSV mode

            uploaded_csv = st.file_uploader(
                "Upload CSV file of paths",
                type=["csv"],
                key="paths_csv_uploader",
                help='CSV should contain a "File Path" column with S3 URLs or local file paths'
            )

            if uploaded_csv is not None:
                try:
                    # Save uploaded CSV to persistent location
                    saved_csv_path = configs_dir / f"uploaded_{uploaded_csv.name}"
                    saved_csv_path.parent.mkdir(parents=True, exist_ok=True)

                    # Check if this is the same CSV already loaded in session state
                    if (st.session_state.get('csv_filepath') == str(saved_csv_path) and
                        st.session_state.get('dataset_paths') is not None):
                        # Use existing data from session state (preserves edits)
                        dataset_df = st.session_state['dataset_paths']
                    else:
                        # Parse CSV and validate paths (first time upload or new file)
                        dataset_df = parse_csv_file_paths(uploaded_csv)

                        # Initialize selection column if not present
                        if 'selected' not in dataset_df.columns:
                            dataset_df['selected'] = dataset_df['valid']  # Auto-select valid paths

                        # Save CSV to disk for persistence
                        with open(saved_csv_path, 'wb') as f:
                            f.write(uploaded_csv.getvalue())

                        st.session_state['dataset_paths'] = dataset_df
                        st.session_state['csv_filepath'] = str(saved_csv_path)

                    # Display preview table with checkboxes
                    st.markdown("**Dataset Preview:**")

                    # Create display dataframe with status indicators
                    display_df = dataset_df.copy()
                    display_df['status'] = display_df['valid'].apply(
                        lambda x: ' Valid' if x else ' Invalid'
                    )

                    # Ensure all configuration columns exist (for backward compatibility)
                    if 'scenes' not in display_df.columns:
                        display_df['scenes'] = 'all'
                    if 'tp_start' not in display_df.columns:
                        display_df['tp_start'] = ''
                    if 'tp_end' not in display_df.columns:
                        display_df['tp_end'] = ''
                    if 'channels' not in display_df.columns:
                        display_df['channels'] = ''

                    # Reorder columns: selected checkbox, path, processing params, status
                    # Ensure crop columns exist
                    crop_cols = ['crop_z_min', 'crop_z_max', 'crop_y_min', 'crop_y_max', 'crop_x_min', 'crop_x_max', 'crop_use_specific_timepoint', 'crop_timepoint']
                    for col in crop_cols:
                        if col not in display_df.columns:
                            display_df[col] = ''

                    display_df = display_df[['selected', 'path', 'scenes', 'tp_start', 'tp_end', 'channels'] + crop_cols + ['status']]

                    # Reset index for stable data_editor behavior
                    display_df = display_df.reset_index(drop=True)

                    # Add select/deselect all buttons
                    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 4])
                    with col_btn1:
                        if st.button("Select All", key="select_all_files"):
                            dataset_df['selected'] = dataset_df['valid']
                            st.session_state['dataset_paths'] = dataset_df
                            st.rerun()
                    with col_btn2:
                        if st.button("Deselect All", key="deselect_all_files"):
                            dataset_df['selected'] = False
                            st.session_state['dataset_paths'] = dataset_df
                            st.rerun()

                    # Editable dataframe with checkboxes and processing parameters
                    edited_df = st.data_editor(
                        display_df,
                        width='stretch',
                        height=200,
                        disabled=['path', 'status'],  # Processing params are editable
                        key="csv_file_selector",
                        hide_index=True,
                        column_config={
                            "selected": st.column_config.CheckboxColumn(
                                "Select",
                                help="Select files to process",
                                width="small"
                            ),
                            "path": st.column_config.TextColumn(
                                "File Path",
                                width="large"
                            ),
                            "scenes": st.column_config.TextColumn(
                                "Scenes",
                                help="Scene selection: 'all', '0', '0,2,4', etc. (legacy)",
                                width="small"
                            ),
                            "tp_start": st.column_config.TextColumn(
                                "TP Start",
                                help="Timepoint start (empty = use global setting)",
                                width="small"
                            ),
                            "tp_end": st.column_config.TextColumn(
                                "TP End",
                                help="Timepoint end (empty = use global setting)",
                                width="small"
                            ),
                            "channels": st.column_config.TextColumn(
                                "Channels",
                                help="Channels to process: '0', '0,1', 'all' (empty = use global)",
                                width="small"
                            ),
                            "status": st.column_config.TextColumn(
                                "Status",
                                width="small"
                            ),
                            "crop_z_min": st.column_config.TextColumn("Crop Z Min", width="small"),
                            "crop_z_max": st.column_config.TextColumn("Crop Z Max", width="small"),
                            "crop_y_min": st.column_config.TextColumn("Crop Y Min", width="small"),
                            "crop_y_max": st.column_config.TextColumn("Crop Y Max", width="small"),
                            "crop_x_min": st.column_config.TextColumn("Crop X Min", width="small"),
                            "crop_x_max": st.column_config.TextColumn("Crop X Max", width="small"),
                            "crop_use_specific_timepoint": st.column_config.TextColumn("Use Crop TP", width="small"),
                            "crop_timepoint": st.column_config.TextColumn("Crop TP", width="small"),
                        }
                    )

                    # Update session state with edited selections and processing parameters
                    # Use .values to avoid index mismatch issues
                    dataset_df['selected'] = edited_df['selected'].values
                    dataset_df['scenes'] = edited_df['scenes'].values
                    dataset_df['tp_start'] = edited_df['tp_start'].values
                    dataset_df['tp_end'] = edited_df['tp_end'].values
                    dataset_df['channels'] = edited_df['channels'].values

                    # Update crop columns
                    crop_cols = ['crop_z_min', 'crop_z_max', 'crop_y_min', 'crop_y_max', 'crop_x_min', 'crop_x_max', 'crop_use_specific_timepoint', 'crop_timepoint']
                    for col in crop_cols:
                        if col in edited_df.columns:
                            dataset_df[col] = edited_df[col].values
                    st.session_state['dataset_paths'] = dataset_df

                    # Validation summary
                    valid_count = dataset_df['valid'].sum()
                    selected_count = dataset_df['selected'].sum()
                    total_count = len(dataset_df)

                    if valid_count == total_count:
                        st.success(f" All {total_count} paths are valid | {selected_count} selected for processing")
                    else:
                        st.warning(f" {valid_count}/{total_count} paths are valid | {selected_count} selected for processing")

                    # Extract and save channel metadata from first valid file
                    if len(dataset_df) > 0 and dataset_df['valid'].any():
                        first_valid_idx = dataset_df[dataset_df['valid']].index[0]
                        first_file = dataset_df.loc[first_valid_idx, 'path']
                        try:
                            meta = get_bio_metadata(first_file)

                            # Store metadata in session state for Save/Export buttons
                            if meta:
                                st.session_state['bio_metadata'] = meta

                            if meta:
                                channels = meta.get('channels', [])
                                if channels:
                                    # Skip if channel names are generic/useless
                                    is_generic = all('Channel:' in str(ch) and ':' in str(ch) for ch in channels)

                                    if not is_generic:
                                        # Build updates dict with channel_count and ch*_name parameters
                                        params_to_update = {'channel_count': str(len(channels))}
                                        for idx, ch_name in enumerate(channels):
                                            params_to_update[f'ch{idx}_name'] = ch_name

                                        # Save channel metadata to processing_parameters.csv
                                        update_params_in_csv(params_csv_path, params_to_update, remove_prefix='ch')

                                        st.caption(f"✓ Detected {len(channels)} channels from first file: {', '.join(channels)}")
                                    else:
                                        st.caption("ℹ️ Generic channel names detected, will use filename-based detection")
                        except Exception as e:
                            st.caption(f"⚠️ Could not extract channel metadata: {e}")

                    # Per-file scene configuration UI (same as directory mode)
                    st.markdown("---")
                    st.markdown("**Configure Scenes Per File**")
                    st.caption("💡 Select a file below to configure which scenes to process for that specific file")

                    # File selector for scene configuration
                    valid_file_paths = dataset_df[dataset_df['valid']]['path'].tolist()
                    if valid_file_paths:
                        selected_for_config_csv = st.selectbox(
                            "Select file to configure scenes",
                            options=valid_file_paths,
                            format_func=lambda x: safe_basename(x) if not is_url_path(x) else x.split('/')[-1],
                            key="csv_scene_config_file_selector"
                        )

                        if selected_for_config_csv and BIOIO_AVAILABLE:
                            # Get metadata for selected file
                            meta_csv = get_bio_metadata(selected_for_config_csv)
                            if meta_csv and meta_csv.get('scenes'):
                                n_scenes_config_csv = len(meta_csv['scenes'])
                                scene_names_config_csv = meta_csv['scenes']

                                file_display_name = safe_basename(selected_for_config_csv) if not is_url_path(selected_for_config_csv) else selected_for_config_csv.split('/')[-1]
                                st.caption(f"📁 {n_scenes_config_csv} scenes detected in **{file_display_name}**")

                                # Get current scene selection for this file
                                current_scenes_str_csv = dataset_df[dataset_df['path'] == selected_for_config_csv]['scenes'].iloc[0]

                                # Parse current selection into boolean list
                                if current_scenes_str_csv == 'all':
                                    scene_selections_config_csv = [True] * n_scenes_config_csv
                                else:
                                    try:
                                        selected_indices_csv = [int(x) for x in current_scenes_str_csv.split(',') if x.strip()]
                                        scene_selections_config_csv = [i in selected_indices_csv for i in range(n_scenes_config_csv)]
                                    except (ValueError, AttributeError):
                                        scene_selections_config_csv = [True] * n_scenes_config_csv

                                # Checkbox grid (3 per row)
                                cols_per_row_csv = 3
                                for row_start_csv in range(0, n_scenes_config_csv, cols_per_row_csv):
                                    cols_csv = st.columns(cols_per_row_csv)
                                    for i_csv in range(cols_per_row_csv):
                                        idx_csv = row_start_csv + i_csv
                                        if idx_csv < n_scenes_config_csv:
                                            with cols_csv[i_csv]:
                                                scene_name_csv = scene_names_config_csv[idx_csv]
                                                scene_selections_config_csv[idx_csv] = st.checkbox(
                                                    f"{idx_csv}: {scene_name_csv}",
                                                    value=scene_selections_config_csv[idx_csv],
                                                    key=f"csv_file_scene_{selected_for_config_csv}_{idx_csv}"
                                                )

                                # Apply and Copy buttons
                                btn_col1_csv, btn_col2_csv = st.columns([1, 1])
                                with btn_col1_csv:
                                    if st.button("✓ Apply to This File", key="apply_scene_to_file_csv"):
                                        selected_indices_apply = [i for i, sel in enumerate(scene_selections_config_csv) if sel]
                                        if len(selected_indices_apply) == n_scenes_config_csv:
                                            new_scenes_str_csv = "all"
                                        elif len(selected_indices_apply) == 0:
                                            st.error("⚠️ At least one scene must be selected")
                                            new_scenes_str_csv = None
                                        else:
                                            new_scenes_str_csv = ",".join(map(str, selected_indices_apply))

                                        if new_scenes_str_csv:
                                            # Update dataset_df
                                            dataset_df.loc[dataset_df['path'] == selected_for_config_csv, 'scenes'] = new_scenes_str_csv
                                            st.session_state['dataset_paths'] = dataset_df

                                            st.success(f"✓ Updated scenes for **{file_display_name}**: `{new_scenes_str_csv}`")
                                            st.rerun()

                                with btn_col2_csv:
                                    if st.button("📋 Copy to All Files", key="copy_scene_to_all_csv"):
                                        selected_indices_copy = [i for i, sel in enumerate(scene_selections_config_csv) if sel]
                                        if len(selected_indices_copy) == n_scenes_config_csv:
                                            new_scenes_str_all = "all"
                                        elif len(selected_indices_copy) == 0:
                                            st.error("⚠️ At least one scene must be selected")
                                            new_scenes_str_all = None
                                        else:
                                            new_scenes_str_all = ",".join(map(str, selected_indices_copy))

                                        if new_scenes_str_all:
                                            # Apply to all files
                                            dataset_df['scenes'] = new_scenes_str_all
                                            st.session_state['dataset_paths'] = dataset_df

                                            st.success(f"✓ Applied scenes `{new_scenes_str_all}` to all {len(dataset_df)} files")
                                            st.rerun()

                            else:
                                st.caption("ℹ️ No scene metadata available for this file")
                        else:
                            if not BIOIO_AVAILABLE:
                                st.warning("⚠️ bioio library not available - cannot detect scenes")

                except Exception as e:
                    st.error(f"Failed to parse CSV: {e}")
                    st.session_state['dataset_paths'] = None
            else:
                st.info(" Upload a CSV file with 'File Path' column to process multiple files")

            # Add save button for updated CSV (writes to input directory)
            if st.session_state.get('dataset_paths') is not None and st.session_state.get('csv_filepath'):
                st.markdown("### Save Configuration")
                if st.button("💾 Save Updated CSV to Input Directory", key="save_csv_to_input_dir"):
                    try:
                        csv_save_path = st.session_state['csv_filepath']
                        save_dataset_csv(st.session_state['dataset_paths'], csv_save_path)
                        st.success(f"✓ Saved updated CSV to: {csv_save_path}")
                    except Exception as e:
                        st.error(f"Failed to save CSV: {e}")

        # Processing parameters section
        st.markdown("---")

        # Note: Scene selection is now handled per-file via "Configure Scenes Per File" section
        # Set default scene_sel for backward compatibility with preview and crop sections
        scene_sel = "all"  # Default value, actual scene config is in dataset_df['scenes']

        tp_range = st.text_input(
            "Timepoint Range (e.g., '1-100' or '5')",
            value=get_param(params, "tp_range", ""),
            key="tp_range",
            help="Applies to all files in batch mode"
        )

        channels_to_process = st.text_input(
            "Channels to Process (e.g., '0' or '0,1' or 'all')",
            value=get_param(params, "channels_to_process", "all"),
            key="channels_to_process",
            help="0-indexed channel selection. Examples: '0' (single), '0,1' (multiple), 'all' (all channels)"
        )

        # Auto-update dataset_df when tp_range or channels_to_process changes
        if st.session_state.get('dataset_paths') is not None:
            dataset_df = st.session_state['dataset_paths']
            needs_update = False

            # Update tp_start/tp_end from tp_range
            if tp_range and tp_range.strip():
                from bfs2.preprocessing.denoise import parse_timepoint_range
                try:
                    tp_range_parsed = parse_timepoint_range(tp_range)
                    if tp_range_parsed:
                        tp_start_new = str(tp_range_parsed[0])
                        tp_end_new = str(tp_range_parsed[1])

                        # Update all rows that don't have manual overrides
                        # (we consider empty or matching old value as "no manual override")
                        for idx in dataset_df.index:
                            current_start = str(dataset_df.loc[idx, 'tp_start']).strip()
                            current_end = str(dataset_df.loc[idx, 'tp_end']).strip()

                            # Update if empty or if we want to override
                            # For now, always update to ensure consistency
                            if dataset_df.loc[idx, 'tp_start'] != tp_start_new or dataset_df.loc[idx, 'tp_end'] != tp_end_new:
                                dataset_df.loc[idx, 'tp_start'] = tp_start_new
                                dataset_df.loc[idx, 'tp_end'] = tp_end_new
                                needs_update = True
                except Exception as e:
                    print(f"Warning: Could not parse tp_range '{tp_range}': {e}")

            # Update channels from channels_to_process
            if channels_to_process and channels_to_process.strip():
                channels_new = channels_to_process.strip()

                # Update all rows
                for idx in dataset_df.index:
                    if dataset_df.loc[idx, 'channels'] != channels_new:
                        dataset_df.loc[idx, 'channels'] = channels_new
                        needs_update = True

            # Save updated dataframe back to session state
            if needs_update:
                st.session_state['dataset_paths'] = dataset_df

        st.markdown("---")
        st.markdown("**Channel Specification** (specify once, used throughout pipeline)")

        nuclei_ch = st.number_input(
            "Nuclei Channel Index (e.g., 0 for DAPI)",
            min_value=0,
            max_value=10,
            value=int(get_param(params, "nuclei_channel_index", "0")),
            key="nuclei_ch_idx"
        )

        cyto_ch = st.number_input(
            "Cytoplasm Channel Index (e.g., 1 for GFP)",
            min_value=0,
            max_value=10,
            value=int(get_param(params, "cyto_channel_index", "1")),
            key="cyto_ch_idx"
        )

        st.caption(" These channel indices are 0-based and apply to all downstream steps (denoise, segmentation)")

        # ==================== TEST CROPPING ====================
        st.markdown("---")
        st.markdown("###  Test Cropping")
        st.caption("Crop to small region for quick testing. Outputs saved to *_Crop folders (doesn't overwrite full FOV).")

        crop_enabled = st.checkbox(
            "Enable Test Cropping",
            value=get_param(params, "crop_enabled", False),
            key="crop_enabled",
            help="Enable volume cropping for faster testing through the pipeline"
        )

        if crop_enabled:
            col_crop1, col_crop2 = st.columns(2)

            with col_crop1:
                crop_percentage = st.slider(
                    "Crop %",
                    min_value=5,
                    max_value=100,
                    value=int(get_param(params, "crop_percentage", 20)),
                    step=5,
                    key="crop_percentage",
                    help="Percentage of ROI volume to keep (5-100%)"
                )

            with col_crop2:
                crop_xy_only = st.checkbox(
                    "XY-only (keep full Z)",
                    value=get_param(params, "crop_xy_only", True),
                    key="crop_xy_only",
                    help="Crop XY to percentage, keep all Z planes within ROI. Unchecked: crops Z, Y, X equally."
                )

                crop_remove_zero_padding = st.checkbox(
                    "Remove Zero-Padded Borders",
                    value=get_param(params, "crop_remove_zero_padding", False),
                    key="crop_remove_zero_padding",
                    help="Remove zero-padded voxels before calculating crop region. Improves ROI detection and percentile stretching."
                )

                crop_use_specific_timepoint = st.checkbox(
                    "Use Specific Timepoint for Crop",
                    value=get_param(params, "crop_use_specific_timepoint", False),
                    key="crop_use_specific_timepoint",
                    help="Use a specific timepoint to calculate the crop region (e.g., end of timelapse when colony is largest)"
                )

                if crop_use_specific_timepoint:
                    crop_timepoint = st.number_input(
                        "Crop Timepoint",
                        min_value=0,
                        value=int(get_param(params, "crop_timepoint", 0)),
                        key="crop_timepoint",
                        help="Timepoint index to use for calculating the crop region"
                    )
                else:
                    crop_timepoint = 0

            # Auto-calculate crop coordinates when settings change
            # Determine which path to use
            path_to_crop = None
            if input_mode == "Single Path" and raw_path:
                path_to_crop = raw_path
            elif input_mode == "CSV File of Paths" and 'csv_selected_path' in st.session_state and st.session_state['csv_selected_path']:
                path_to_crop = st.session_state['csv_selected_path']

            # Preserve original path for dataset_df matching (before it gets modified to local TIFF dir)
            original_path_to_crop = path_to_crop

            # For TIFF folders, try to find local processed TIFF directory with scene subfolders
            if path_to_crop and safe_is_dir(path_to_crop):
                # Determine which preprocessing folder to check based on settings
                blackref_mode = get_param(params, "blackref_mode", "none")
                attenuation_enabled = get_param(params, "attenuation_enabled", False)
                denoise_enabled = get_param(params, "denoise_enabled", False)

                # Try folders in order of most processed to least
                folders_to_try = []
                if blackref_mode in ["offset", "median"]:
                    if attenuation_enabled and denoise_enabled:
                        folders_to_try.append("FixedOffsetCorrected_AttenuationCorrected_Denoised")
                    if attenuation_enabled:
                        folders_to_try.append("FixedOffsetCorrected_AttenuationCorrected")
                    if denoise_enabled:
                        folders_to_try.append("FixedOffsetCorrected_Denoised")
                    folders_to_try.append("FixedOffsetCorrected")

                # Try to find local TIFF directory with scene subfolder
                local_tiff_dir = None
                for folder_name in folders_to_try:
                    local_tiff_dir = find_local_tiff_dir(path_to_crop, project_root, folder_name, params)
                    if local_tiff_dir:
                        print(f"Found local TIFF scene subfolder for crop: {local_tiff_dir}")
                        path_to_crop = str(local_tiff_dir)
                        break

                if not local_tiff_dir and folders_to_try:
                    print(f"No processed TIFF scene subfolder found. Will attempt to use raw path: {path_to_crop}")

            if path_to_crop:
                # Determine current path and scene
                current_path = path_to_crop
                current_scene = scene_sel

                # Check if anything changed
                last_pct = st.session_state.get('crop_last_percentage')
                last_xy = st.session_state.get('crop_last_xy_only')
                last_remove_padding = st.session_state.get('crop_last_remove_padding')
                last_path = st.session_state.get('crop_last_path')
                last_scene = st.session_state.get('crop_last_scene')

                needs_recalc = (last_pct != crop_percentage or
                               last_xy != crop_xy_only or
                               last_remove_padding != crop_remove_zero_padding or
                               last_path != current_path or
                               last_scene != current_scene or
                               st.session_state.get('crop_last_timepoint') != crop_timepoint or
                               not st.session_state.get('crop_coords_calculated'))

                st.warning(f"🔍 DEBUG: needs_recalc = {needs_recalc}")
                st.warning(f"🔍 DEBUG: crop_enabled = {crop_enabled}")
                st.warning(f"🔍 DEBUG: path_to_crop = {path_to_crop}")

                if needs_recalc:
                    st.warning("🔍 DEBUG: Starting crop calculation...")
                    with st.spinner("Calculating crop coordinates..."):
                        try:
                            import tifffile

                            from bfs2.preprocessing.crop import calculate_test_crop_coords, remove_zero_padded_borders

                            # Load volume - try different formats
                            try:
                                # Check if it's a URL, OME-Zarr, or special format that needs BioImage
                                needs_bioimage = (is_url_path(path_to_crop) or
                                                path_to_crop.lower().endswith(('.ome.zarr', '.nd2', '.czi', '.ome.tiff', '.ome.tif')))

                                # Check if it's Zarr (which is a directory but needs BioImage)
                                is_zarr = '.zarr' in str(path_to_crop).lower()

                                if needs_bioimage or is_zarr:
                                    # Use BioImage for URLs, OME-Zarr, ND2, CZI, OME-TIFF
                                    if BIOIO_AVAILABLE:
                                        # Use cached BioImage if available
                                        scene_to_use = st.session_state.get('csv_selected_scene', scene_sel) if input_mode == "CSV File of Paths" else scene_sel
                                        bio = get_cached_bioimage(path_to_crop, scene_to_use)
                                        if bio is None:
                                            st.error("Failed to load image.")
                                            st.stop()
                                        # Get nuclei channel for crop calculation
                                        nuclei_ch = st.session_state.get("nuclei_ch_idx", int(get_param(params, "nuclei_channel_index", 0)))
                                        # Use lazy dask loading
                                        lazy_vol = bio.get_image_dask_data("ZYX", T=crop_timepoint, C=nuclei_ch)
                                        vol = lazy_vol.compute()  # Selected timepoint, nuclei channel
                                    else:
                                        st.error("bioio not available. Cannot load this file format.")
                                        st.stop()
                                else:
                                    # Handle TIFF - could be a file or a folder of TIFFs
                                    if safe_is_dir(path_to_crop):
                                        # TIFF folder - find and load first timepoint for nuclei channel
                                        nuclei_ch = st.session_state.get("nuclei_ch_idx", int(get_param(params, "nuclei_channel_index", 0)))
                                        tiff_files = sorted(
                                            list(Path(path_to_crop).glob(f"*_C{nuclei_ch}_T*.tif")) +
                                            list(Path(path_to_crop).glob(f"*_C{nuclei_ch}_T*.tiff"))
                                        )
                                        if not tiff_files:
                                            # Fallback: try any TIFF file
                                            tiff_files = sorted(
                                                list(Path(path_to_crop).glob("*.tif")) +
                                                list(Path(path_to_crop).glob("*.tiff"))
                                            )

                                        if not tiff_files:
                                            st.error(f"No TIFF files found in directory: {path_to_crop}")
                                            st.stop()

                                        # Load first timepoint TIFF file
                                        first_tiff = tiff_files[0]
                                        print(f"Loading TIFF from folder: {first_tiff}")
                                        vol = tifffile.imread(str(first_tiff))
                                    else:
                                        # Single TIFF file
                                        vol = tifffile.imread(path_to_crop)
                                    # Handle different TIFF formats
                                    if vol.ndim == 4:  # Likely (T, Z, Y, X) or (Z, C, Y, X)
                                        if vol.shape[0] > 100:  # Likely timepoints
                                            vol = vol[crop_timepoint]  # Take selected timepoint
                                        elif vol.shape[1] < 10:  # Likely channels
                                            nuclei_ch = st.session_state.get("nuclei_ch_idx", int(get_param(params, "nuclei_channel_index", 0)))
                                            vol = vol[:, nuclei_ch]  # Take nuclei channel
                                    elif vol.ndim == 5:  # (T, Z, C, Y, X) or (T, C, Z, Y, X)
                                        nuclei_ch = st.session_state.get("nuclei_ch_idx", int(get_param(params, "nuclei_channel_index", 0)))
                                        vol = vol[0, :, nuclei_ch] if vol.shape[2] < 10 else vol[0, nuclei_ch]
                            except Exception as e:
                                st.error(f"Failed to load image: {e}")
                                st.stop()

                            # Remove zero-padded borders if enabled
                            zero_padding_offset = (0, 0, 0)
                            zero_padding_removed_dims = (0, 0, 0)
                            original_vol_dims = vol.shape

                            if crop_remove_zero_padding:
                                vol, zero_padding_offset, zero_padding_removed_dims = remove_zero_padded_borders(vol)
                                print(f"Removed zero-padding before crop calculation: offset={zero_padding_offset}, removed={zero_padding_removed_dims}")

                            # Calculate crop (on potentially trimmed volume)
                            crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
                                vol,
                                crop_percentage=crop_percentage,
                                crop_xy_only=crop_xy_only,
                                params=params
                            )

                            # Adjust crop coordinates to reference original (pre-trimmed) volume
                            if crop_remove_zero_padding:
                                crop_coords = (
                                    crop_coords[0] + zero_padding_offset[0],  # z_min
                                    crop_coords[1] + zero_padding_offset[0],  # z_max
                                    crop_coords[2] + zero_padding_offset[1],  # y_min
                                    crop_coords[3] + zero_padding_offset[1],  # y_max
                                    crop_coords[4] + zero_padding_offset[2],  # x_min
                                    crop_coords[5] + zero_padding_offset[2],  # x_max
                                )
                                # Update orig_dims to reflect true original dimensions
                                if len(original_vol_dims) == 3:
                                    orig_dims = original_vol_dims
                                else:  # 4D volume
                                    orig_dims = (original_vol_dims[0], original_vol_dims[2], original_vol_dims[3])

                            # Save to session state
                            st.session_state['crop_coords_calculated'] = True
                            st.session_state['crop_coords'] = crop_coords
                            st.session_state['crop_original_dims'] = orig_dims
                            st.session_state['crop_cropped_dims'] = crop_dims
                            # Store zero-padding information
                            st.session_state['crop_zero_padding_removed'] = crop_remove_zero_padding
                            st.session_state['crop_zero_padding_offset'] = zero_padding_offset
                            st.session_state['crop_zero_padding_removed_dims'] = zero_padding_removed_dims
                            # Store settings and context used for this calculation
                            st.session_state['crop_last_percentage'] = crop_percentage
                            st.session_state['crop_last_xy_only'] = crop_xy_only
                            st.session_state['crop_last_remove_padding'] = crop_remove_zero_padding
                            st.session_state['crop_last_path'] = path_to_crop
                            st.session_state['crop_last_scene'] = scene_to_use if 'scene_to_use' in locals() else scene_sel
                            st.session_state['crop_last_timepoint'] = crop_timepoint

                            # Save coordinates to params
                            updates = {
                                "crop_enabled": str(crop_enabled),
                                "crop_percentage": str(crop_percentage),
                                "crop_xy_only": str(crop_xy_only),
                                "crop_remove_zero_padding": str(crop_remove_zero_padding),
                                "crop_z_min": str(crop_coords[0]),
                                "crop_z_max": str(crop_coords[1]),
                                "crop_y_min": str(crop_coords[2]),
                                "crop_y_max": str(crop_coords[3]),
                                "crop_x_min": str(crop_coords[4]),
                                "crop_x_max": str(crop_coords[5]),
                                "crop_use_specific_timepoint": str(crop_use_specific_timepoint),
                                "crop_timepoint": str(crop_timepoint),
                            }
                            params = update_params_csv(params_csv_path, updates, stage_hint="load_data")

                            # Debug: Check state before updating dataset_df
                            st.warning(f"🔍 DEBUG: Crop calculated successfully. crop_coords={crop_coords}")
                            st.warning(f"🔍 DEBUG: dataset_paths exists: {st.session_state.get('dataset_paths') is not None}")
                            st.warning(f"🔍 DEBUG: original_path_to_crop={original_path_to_crop}")
                            if st.session_state.get('dataset_paths') is not None:
                                st.warning(f"🔍 DEBUG: dataset_df has {len(st.session_state['dataset_paths'])} rows")

                            # Also update dataset_df if in CSV mode
                            if st.session_state.get('dataset_paths') is not None and original_path_to_crop:
                                dataset_df = st.session_state['dataset_paths']
                                # Find row matching original_path_to_crop (not path_to_crop which may have been modified)
                                # Use the original path from the CSV for matching

                                # Debug output
                                st.info(f"🔍 DEBUG: Attempting to match original_path_to_crop='{original_path_to_crop}'")
                                st.info(f"🔍 DEBUG: Paths in dataset_df: {list(dataset_df['path'].values)}")

                                # For OME-Zarr files, strip the resolution level suffix (e.g., \0, \1, etc.)
                                match_path = original_path_to_crop
                                if match_path and '\\' in match_path and match_path.split('\\')[-1].isdigit():
                                    # Last component is a digit (resolution level), use parent
                                    match_path = '\\'.join(match_path.split('\\')[:-1])
                                    st.info(f"🔍 DEBUG: Stripped OME-Zarr resolution suffix. New match_path='{match_path}'")
                                elif match_path and '/' in match_path and match_path.split('/')[-1].isdigit():
                                    # Handle forward slashes too
                                    match_path = '/'.join(match_path.split('/')[:-1])
                                    st.info(f"🔍 DEBUG: Stripped OME-Zarr resolution suffix. New match_path='{match_path}'")

                                mask = dataset_df['path'] == match_path
                                st.info(f"🔍 DEBUG: Exact match found: {mask.any()}")

                                if not mask.any():
                                    # Try matching by basename
                                    dataset_df_basenames = dataset_df['path'].apply(lambda p: safe_basename(p) if not is_url_path(p) else p.split('/')[-1])
                                    path_basename = safe_basename(match_path) if not is_url_path(match_path) else match_path.split('/')[-1]
                                    mask = dataset_df_basenames == path_basename
                                    st.info(f"🔍 DEBUG: Basename match (looking for '{path_basename}'): {mask.any()}")

                                if mask.any():
                                    idx = dataset_df[mask].index[0]
                                    # Don't update the path - keep it as the original without resolution level
                                    # The \0 suffix is only for internal crop calculation, not for storage
                                    dataset_df.loc[idx, 'crop_z_min'] = str(crop_coords[0])
                                    dataset_df.loc[idx, 'crop_z_max'] = str(crop_coords[1])
                                    dataset_df.loc[idx, 'crop_y_min'] = str(crop_coords[2])
                                    dataset_df.loc[idx, 'crop_y_max'] = str(crop_coords[3])
                                    dataset_df.loc[idx, 'crop_x_min'] = str(crop_coords[4])
                                    dataset_df.loc[idx, 'crop_x_max'] = str(crop_coords[5])
                                    dataset_df.loc[idx, 'crop_use_specific_timepoint'] = str(crop_use_specific_timepoint)
                                    dataset_df.loc[idx, 'crop_timepoint'] = str(crop_timepoint)

                                    st.session_state['dataset_paths'] = dataset_df
                                    st.success(f"✓ Updated crop coordinates for {safe_basename(original_path_to_crop)} in file list")

                                    # Auto-save the updated CSV to the input path directory
                                    if st.session_state.get('csv_filepath'):
                                        try:
                                            csv_save_path = st.session_state['csv_filepath']
                                            save_dataset_csv(dataset_df, csv_save_path)
                                            st.success(f"💾 Auto-saved updated CSV to: {csv_save_path}")
                                        except Exception as e:
                                            st.error(f"Failed to auto-save CSV: {e}")
                                else:
                                    st.error(f"❌ Could not find matching path in dataset_df for '{original_path_to_crop}'")

                        except Exception as e:
                            st.error(f"Failed to calculate crop: {e}")
                            import traceback
                            st.code(traceback.format_exc())

            # Show saved crop dimensions if available
            if st.session_state.get('crop_coords_calculated'):
                orig = st.session_state.get('crop_original_dims')
                crop = st.session_state.get('crop_cropped_dims')
                reduction = (crop[0] * crop[1] * crop[2]) / (orig[0] * orig[1] * orig[2]) * 100

                # Check if zero-padding was removed
                if st.session_state.get('crop_zero_padding_removed', False):
                    removed_dims = st.session_state.get('crop_zero_padding_removed_dims', (0, 0, 0))
                    trimmed = (
                        orig[0] - removed_dims[0],
                        orig[1] - removed_dims[1],
                        orig[2] - removed_dims[2]
                    )
                    st.caption(f"✓ Crop: {orig[2]}×{orig[1]}×{orig[0]} → {trimmed[2]}×{trimmed[1]}×{trimmed[0]} (trimmed) → {crop[2]}×{crop[1]}×{crop[0]} (X×Y×Z) | {reduction:.1f}% of original volume")
                else:
                    st.caption(f"✓ Crop: {orig[2]}×{orig[1]}×{orig[0]} → {crop[2]}×{crop[1]}×{crop[0]} (X×Y×Z) | {reduction:.1f}% of original volume")

            # Show Save CSV button if dataset_df exists
            if st.session_state.get('dataset_paths') is not None:
                csv_data = get_dataset_csv_data(st.session_state['dataset_paths'])
                st.download_button(
                    label="💾 Save Updated CSV (with Crop Coordinates)",
                    data=csv_data,
                    file_name="updated_file_list.csv",
                    mime="text/csv",
                    key="save_csv_after_crop",
                    help="Download the CSV with updated crop coordinates and scene selections"
                )

    with col2:
        # Metadata display (only for single file, not directory)
        if input_mode == "Single Path" and raw_path and st.session_state.get('dataset_paths') is None:
            # Check if path exists locally or is a URL
            path_exists = is_url_path(raw_path) or safe_path_exists(raw_path)

            if path_exists and BIOIO_AVAILABLE:
                if st.checkbox("Show Metadata"):
                    # Pre-warm the BioImage cache for faster preview loading
                    with st.spinner("Loading metadata..."):
                        get_cached_bioimage(raw_path, scene=scene_sel)  # Cache BioImage for later preview use

                    meta = get_bio_metadata(raw_path)
                    if meta:
                        st.json(meta)

                        # Auto-save pixel sizes and anisotropy to CSV if available
                        # Single source of truth: voxel_xy_um, voxel_z_um, anisotropy_ratio
                        if "voxel_size_x_um" in meta and "voxel_size_z_um" in meta:
                            pixel_updates = {
                                "voxel_xy_um": str(meta["voxel_size_x_um"]),
                                "voxel_z_um": str(meta["voxel_size_z_um"]),
                                "anisotropy_ratio": str(meta["anisotropy_ratio"]),
                            }
                            params = update_params_csv(params_csv_path, pixel_updates, stage_hint="metadata")
                            st.success(f" Auto-saved pixel sizes: XY={meta['voxel_size_x_um']:.3f}µm, Z={meta['voxel_size_z_um']:.3f}µm, Anisotropy={meta['anisotropy_ratio']:.3f}")
                    else:
                        st.caption("No metadata available")

            # ==================== IMAGE PREVIEW (SINGLE PATH) ====================
            if path_exists and BIOIO_AVAILABLE:
                st.markdown("---")
                st.markdown("**Image Preview**")

                try:
                    from io import BytesIO

                    import numpy as np
                    import tifffile
                    from PIL import Image

                    # Determine which path to use for preview
                    preview_path = raw_path

                    # If directory was scanned, use selected file from file selector
                    if st.session_state.get('dataset_paths') is not None:
                        file_paths_list = st.session_state['dataset_paths']['path'].tolist()
                        if file_paths_list:
                            # Get selected file index (from file selector dropdown at line ~1988)
                            selected_idx = st.session_state.get('selected_path_index', 0)
                            preview_path = file_paths_list[selected_idx]
                            print(f"DEBUG: Directory mode - using selected file for preview: {safe_basename(preview_path)}")

                    # Load metadata to get dimensions
                    meta = get_bio_metadata(preview_path)
                    if meta:
                        # Initialize session state for preview settings
                        if 'preview_timepoint' not in st.session_state:
                            st.session_state['preview_timepoint'] = 0
                        if 'preview_z_mode' not in st.session_state:
                            st.session_state['preview_z_mode'] = "Single Slice"  # Default to Single Slice (faster)
                        if 'preview_z_slice' not in st.session_state:
                            # Default to middle Z slice instead of 0 (which is often out of focus)
                            num_z = meta.get('num_z', 1)
                            st.session_state['preview_z_slice'] = num_z // 2

                        # Preview controls
                        preview_col1, preview_col2 = st.columns(2)

                        with preview_col1:
                            # Scene selector - read from dataset_df['scenes'] for this file
                            scene_names_preview = meta.get('scenes', [])
                            n_scenes_preview = len(scene_names_preview) if scene_names_preview else 1

                            if n_scenes_preview > 1:
                                # Get scene configuration from dataset_df for this file
                                selected_scene_indices = list(range(n_scenes_preview))  # Default to all scenes

                                # Try to get per-file scene config from dataset_df
                                if st.session_state.get('dataset_paths') is not None:
                                    dataset_df = st.session_state['dataset_paths']
                                    matching_rows = dataset_df[dataset_df['path'] == preview_path]
                                    if not matching_rows.empty:
                                        scenes_config = matching_rows['scenes'].iloc[0]
                                        if scenes_config and str(scenes_config).strip() and str(scenes_config).strip().lower() != 'all':
                                            try:
                                                # Parse "0,2,4" -> [0,2,4]
                                                selected_scene_indices = [int(x) for x in str(scenes_config).split(',') if x.strip()]
                                            except (ValueError, AttributeError):
                                                selected_scene_indices = list(range(n_scenes_preview))

                                # Build scene options for preview dropdown
                                preview_scene_options = []
                                for idx in selected_scene_indices:
                                    if idx < len(scene_names_preview):
                                        scene_name = scene_names_preview[idx]
                                        preview_scene_options.append(f"{idx}: {scene_name}")

                                if preview_scene_options:
                                    # Initialize preview scene index in session state
                                    if 'preview_scene_idx' not in st.session_state:
                                        st.session_state['preview_scene_idx'] = selected_scene_indices[0]

                                    # Ensure current preview scene is in selected list
                                    if st.session_state['preview_scene_idx'] not in selected_scene_indices:
                                        st.session_state['preview_scene_idx'] = selected_scene_indices[0]

                                    # Scene dropdown
                                    current_idx = selected_scene_indices.index(st.session_state['preview_scene_idx'])
                                    preview_scene_display = st.selectbox(
                                        "Scene",
                                        options=preview_scene_options,
                                        index=current_idx,
                                        key="preview_scene_select",
                                        help=f"Preview one of {len(selected_scene_indices)} selected scene(s) (configured in 'Configure Scenes Per File')"
                                    )
                                    # Extract scene index from display string "0: #1" -> 0
                                    st.session_state['preview_scene_idx'] = int(preview_scene_display.split(":")[0])
                                    preview_scene_sel = str(st.session_state['preview_scene_idx'])
                                else:
                                    st.warning("⚠️ No scenes configured for preview")
                                    preview_scene_sel = "0"
                            else:
                                # Single scene file
                                preview_scene_sel = "0"

                            # Timepoint selector
                            num_timepoints = meta.get('num_timepoints', 1)
                            preview_tp = st.number_input(
                                "Timepoint",
                                min_value=0,
                                max_value=max(0, num_timepoints - 1),
                                value=st.session_state['preview_timepoint'],
                                key="preview_tp_input"
                            )
                            st.session_state['preview_timepoint'] = preview_tp

                            # Channel selection using checkboxes
                            st.markdown("**Channels:**")
                            num_channels = meta.get('num_channels', 1)
                            channel_cols = st.columns(min(num_channels, 3))
                            selected_channels = []
                            for ch_idx in range(num_channels):
                                with channel_cols[ch_idx % 3]:
                                    ch_name = meta.get('channels', [])[ch_idx] if ch_idx < len(meta.get('channels', [])) else f"Ch{ch_idx}"
                                    if st.checkbox(f"{ch_name}", value=(ch_idx == 0), key=f"preview_ch_{ch_idx}"):
                                        selected_channels.append(ch_idx)

                        with preview_col2:
                            # Z-slice mode
                            z_modes = ["Single Slice", "Max Projection"]
                            preview_z_mode = st.selectbox(
                                "Z Display",
                                options=z_modes,
                                index=z_modes.index(st.session_state['preview_z_mode']),
                                key="preview_z_mode_select",
                                help="Single Slice: Fast (~1s). Max Projection: Slower (~5s for 30 slices)"
                            )
                            st.session_state['preview_z_mode'] = preview_z_mode

                            # Single slice selector if needed
                            if preview_z_mode == "Single Slice":
                                num_z = meta.get('num_z', 1)
                                # Clamp cached value to valid range for this file
                                cached_z = st.session_state.get('preview_z_slice', num_z // 2)
                                clamped_z = min(max(0, cached_z), num_z - 1)
                                preview_z = st.number_input(
                                    "Z-slice",
                                    min_value=0,
                                    max_value=max(0, num_z - 1),
                                    value=clamped_z,
                                    key="preview_z_slice_input",
                                    help=f"Valid range: 0-{num_z-1} (middle: {num_z//2})"
                                )
                                st.session_state['preview_z_slice'] = preview_z

                        # Pre-compute and cache the preview slice in background
                        # This makes the first "Load Preview" click instant!
                        # Pre-cache the slice(s) for instant preview
                        # Only run pre-computation if parameters have changed
                        if selected_channels:
                            import time

                            # Create cache key from current parameters
                            z_param = -1 if preview_z_mode == "Max Projection" else preview_z
                            cache_key = f"{preview_path}_{preview_tp}_{tuple(selected_channels)}_{z_param}_{preview_scene_sel}"

                            # Check if we've already pre-computed for these parameters
                            if st.session_state.get('single_preview_cache_key') != cache_key:
                                t_precache = time.perf_counter()
                                print("\n" + "="*60)
                                print("SINGLE PATH PREVIEW PRE-COMPUTATION TIMING")
                                print(f"File: {preview_path[-60:] if len(preview_path) > 60 else preview_path}")
                                print(f"Channels: {selected_channels}")
                                print(f"Z-mode: {preview_z_mode}")
                                print(f"Scene: {preview_scene_sel}")
                                print("="*60)

                                for ch in selected_channels:
                                    t0 = time.perf_counter()
                                    get_cached_preview_slice(preview_path, preview_tp, ch, z_param, scene=preview_scene_sel)
                                    print(f"  Channel {ch}: {(time.perf_counter()-t0)*1000:.1f}ms")

                                print(f"\n⏱️  TOTAL PRE-COMPUTATION: {(time.perf_counter()-t_precache)*1000:.1f}ms ({(time.perf_counter()-t_precache):.2f}s)")
                                print("="*60 + "\n")

                                # Mark this parameter set as cached
                                st.session_state['single_preview_cache_key'] = cache_key

                        # Warn if no channels selected
                        if not selected_channels:
                            st.warning("⚠️ Please select at least one channel to preview.")

                        # Load and display button
                        if st.button("Load Preview", key="load_preview_single", disabled=(not selected_channels)):
                            t_start = time.perf_counter()
                            print(f"\n{'='*60}")
                            print("SINGLE PATH PREVIEW - TIMING ANALYSIS")
                            print(f"{'='*60}")

                            with st.spinner("Loading image..."):
                                try:
                                    t0 = time.perf_counter()
                                    # Check if we need to use BioImage (URLs, OME-Zarr, special formats)
                                    needs_bioimage = (is_url_path(preview_path) or
                                                    preview_path.lower().endswith(('.ome.zarr', '.nd2', '.czi', '.ome.tiff', '.ome.tif')))
                                    print(f"⏱️  Format check: {(time.perf_counter()-t0)*1000:.1f}ms")

                                    # Load the image data
                                    if needs_bioimage:
                                        # Use selected channels from checkboxes
                                        channels = selected_channels

                                        print(f"📊 Loading {len(channels)} channel(s): {channels}")

                                        # Load each channel using cached preview slices
                                        channel_images = []
                                        for ch in channels:
                                            t_ch = time.perf_counter()
                                            print(f"\n  Channel {ch}:")

                                            # Use cached preview slice for instant repeated viewing
                                            t0 = time.perf_counter()
                                            z_param = -1 if preview_z_mode == "Max Projection" else preview_z
                                            img_2d = get_cached_preview_slice(
                                                preview_path,
                                                preview_tp,
                                                ch,
                                                z_param,
                                                scene=preview_scene_sel  # Include scene to invalidate cache on scene change
                                            )

                                            if img_2d is None:
                                                st.error(f"Failed to load channel {ch}")
                                                continue

                                            mode_str = "max projection" if z_param == -1 else f"slice Z={z_param}"
                                            print(f"    ⏱️  Get cached slice ({mode_str}): {(time.perf_counter()-t0)*1000:.1f}ms")
                                            print(f"    📦 Result shape: {img_2d.shape}, dtype: {img_2d.dtype}")

                                            # Apply crop if enabled and calculated
                                            if crop_enabled and st.session_state.get('crop_coords_calculated'):
                                                t0 = time.perf_counter()
                                                crop_coords = st.session_state['crop_coords']
                                                z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                                                img_2d = img_2d[y_min:y_max, x_min:x_max]
                                                print(f"    ⏱️  Crop: {(time.perf_counter()-t0)*1000:.1f}ms")

                                            channel_images.append(img_2d)
                                            print(f"  ✅ Channel {ch} total: {(time.perf_counter()-t_ch)*1000:.1f}ms")

                                    else:
                                        # TIFF file
                                        img_data = tifffile.imread(preview_path)

                                        # Handle different TIFF dimensions
                                        if img_data.ndim == 5:  # (T, Z, C, Y, X) or (T, C, Z, Y, X)
                                            # Assume (T, C, Z, Y, X) is more common
                                            if img_data.shape[1] < 10:  # Likely channels
                                                img_data = img_data[preview_tp]  # Now (C, Z, Y, X)
                                            else:
                                                img_data = img_data[preview_tp, :, 0]  # (Z, Y, X)
                                        elif img_data.ndim == 4:
                                            if img_data.shape[0] > 100:  # Likely (T, Z, Y, X)
                                                img_data = img_data[preview_tp]
                                            # Otherwise assume (C, Z, Y, X) or (Z, C, Y, X)

                                        # Use selected channels from checkboxes
                                        channels = selected_channels

                                        channel_images = []
                                        for ch in channels:
                                            # Extract channel
                                            if img_data.ndim == 4:  # (C, Z, Y, X) or (Z, C, Y, X)
                                                if img_data.shape[0] < 10:  # (C, Z, Y, X)
                                                    ch_data = img_data[ch]
                                                else:  # (Z, C, Y, X)
                                                    ch_data = img_data[:, ch]
                                            elif img_data.ndim == 3:  # (Z, Y, X)
                                                ch_data = img_data
                                            else:
                                                st.error(f"Unsupported TIFF dimensions: {img_data.shape}")
                                                continue

                                            # Apply Z-processing
                                            if preview_z_mode == "Max Projection":
                                                img_2d = ch_data.max(axis=0) if ch_data.ndim == 3 else ch_data
                                            else:
                                                img_2d = ch_data[preview_z] if ch_data.ndim == 3 else ch_data

                                            # Apply crop if enabled and calculated
                                            if crop_enabled and st.session_state.get('crop_coords_calculated'):
                                                crop_coords = st.session_state['crop_coords']
                                                z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                                                img_2d = img_2d[y_min:y_max, x_min:x_max]

                                            channel_images.append(img_2d)

                                    # Normalize and convert to 8-bit for display
                                    def normalize_to_8bit(img):
                                        # Clip outliers for better contrast
                                        p2, p98 = np.percentile(img, (2, 98))
                                        img_clipped = np.clip(img, p2, p98)
                                        # Normalize to 0-255
                                        img_norm = ((img_clipped - img_clipped.min()) /
                                                   (img_clipped.max() - img_clipped.min() + 1e-8) * 255)
                                        return img_norm.astype(np.uint8)

                                    # Create display image
                                    t0 = time.perf_counter()
                                    if len(channel_images) == 1:
                                        # Single channel - grayscale
                                        display_img = normalize_to_8bit(channel_images[0])
                                        pil_img = Image.fromarray(display_img, mode='L')
                                    else:
                                        # Multiple channels - create RGB merge
                                        # Distribute channels across RGB
                                        h, w = channel_images[0].shape
                                        rgb_img = np.zeros((h, w, 3), dtype=np.uint8)

                                        # Distribute channels across RGB (up to 3 channels)
                                        for i, ch_img in enumerate(channel_images[:3]):
                                            rgb_img[:, :, i] = normalize_to_8bit(ch_img)

                                        pil_img = Image.fromarray(rgb_img, mode='RGB')
                                    print(f"⏱️  Normalize & create PIL image: {(time.perf_counter()-t0)*1000:.1f}ms")

                                    # Save to session state for "open in new tab" functionality
                                    t0 = time.perf_counter()
                                    st.session_state['preview_image'] = pil_img
                                    st.session_state['preview_image_info'] = {
                                        'path': preview_path,
                                        'timepoint': preview_tp,
                                        'channels': channels,
                                        'z_mode': preview_z_mode,
                                        'z_slice': preview_z if preview_z_mode == "Single Slice" else None,
                                        'cropped': crop_enabled and st.session_state.get('crop_coords_calculated', False)
                                    }
                                    print(f"⏱️  Save to session state: {(time.perf_counter()-t0)*1000:.1f}ms")

                                    # Display the image
                                    t0 = time.perf_counter()
                                    crop_status = " (Cropped)" if st.session_state['preview_image_info']['cropped'] else ""
                                    z_status = "Max Projection" if preview_z_mode == "Max Projection" else f"Z={preview_z}"
                                    # Build channel names for caption
                                    channel_names = [meta.get('channels', [])[ch] if ch < len(meta.get('channels', [])) else f"Ch{ch}" for ch in channels]
                                    channels_str = ", ".join(channel_names) if len(channel_names) <= 3 else f"{len(channel_names)} channels"
                                    caption = f"T={preview_tp}, {channels_str}, {z_status}{crop_status}"
                                    st.image(pil_img, caption=caption, width='stretch')
                                    print(f"⏱️  Display image (st.image): {(time.perf_counter()-t0)*1000:.1f}ms")

                                    print(f"\n{'='*60}")
                                    print(f"✅ TOTAL PREVIEW TIME: {(time.perf_counter()-t_start)*1000:.1f}ms ({(time.perf_counter()-t_start):.2f}s)")
                                    print(f"{'='*60}\n")

                                    st.success("Image loaded successfully")

                                except Exception as e:
                                    st.error(f"Failed to load image: {str(e)}")
                                    import traceback
                                    st.code(traceback.format_exc())

                        # Open in new tab button (only shown if image is loaded)
                        if 'preview_image' in st.session_state:
                            if st.button("Open in New Browser Tab", key="open_new_tab_single"):
                                try:
                                    # Convert PIL image to bytes
                                    img_buffer = BytesIO()
                                    st.session_state['preview_image'].save(img_buffer, format='PNG')
                                    img_bytes = img_buffer.getvalue()

                                    # Convert to base64 for embedding in HTML
                                    import base64
                                    img_base64 = base64.b64encode(img_bytes).decode()

                                    # Get image info for title
                                    info = st.session_state['preview_image_info']
                                    path_name = Path(info['path']).stem
                                    ch_names = "_".join([str(c) for c in info['channels']])
                                    z_name = "MIP" if info['z_mode'] == "Max Projection" else f"Z{info['z_slice']}"
                                    crop_name = "_Crop" if info['cropped'] else ""

                                    title = f"{path_name}_T{info['timepoint']}_Ch{ch_names}_{z_name}{crop_name}"

                                    # Create HTML with JavaScript to open new window
                                    html = f"""
                                    <script>
                                        var newWindow = window.open('', '_blank');
                                        newWindow.document.write('<html><head><title>{title}</title></head><body style="margin:0; display:flex; justify-content:center; align-items:center; height:100vh; background-color:#000;">');
                                        newWindow.document.write('<img src="data:image/png;base64,{img_base64}" style="max-width:100%; max-height:100%; object-fit:contain;">');
                                        newWindow.document.write('</body></html>');
                                        newWindow.document.close();
                                    </script>
                                    """

                                    st.components.v1.html(html, height=0)
                                    st.success(f"Opening image in new tab: {title}")

                                except Exception as e:
                                    st.error(f"Failed to open in new tab: {str(e)}")
                    else:
                        st.caption("Unable to load metadata for preview")

                except ImportError:
                    st.warning("Required libraries not available for preview")
                except Exception as e:
                    st.error(f"Preview error: {str(e)}")

        elif st.session_state.get('dataset_paths') is not None:
            # Show batch processing info (for both CSV mode and directory scan mode)
            dataset_df = st.session_state['dataset_paths']
            valid_paths = dataset_df[dataset_df['valid']]['path'].tolist()

            # Calculate actual processing units (files × scenes)
            total_files = len(dataset_df)
            selected_files = dataset_df['selected'].sum() if 'selected' in dataset_df.columns else total_files

            # Calculate total scenes across all files
            total_scenes = 0
            if 'scenes' in dataset_df.columns or 'scene' in dataset_df.columns:
                for _, row in dataset_df.iterrows():
                    if not row.get('selected', True):
                        continue  # Skip unselected files

                    # Check 'scene' column first (new), then 'scenes' (legacy)
                    scene_sel = ''
                    if 'scene' in dataset_df.columns and row.get('scene'):
                        scene_sel = str(row['scene']).strip()
                    elif 'scenes' in dataset_df.columns and row.get('scenes'):
                        scene_sel = str(row['scenes']).strip()

                    if not scene_sel or scene_sel.lower() == 'all':
                        # "all" scenes - need to get metadata to count
                        # For display purposes, just count as 1 unit
                        total_scenes += 1
                    else:
                        # Count specified scenes (e.g., "0" = 1 scene, "0,2,4" = 3 scenes)
                        try:
                            # Try parsing as single integer
                            int(scene_sel)
                            total_scenes += 1
                        except ValueError:
                            # Try parsing as comma-separated list
                            scene_list = [s.strip() for s in scene_sel.split(',') if s.strip()]
                            total_scenes += len(scene_list) if scene_list else 1
            else:
                # No scene column - assume 1 scene per file
                total_scenes = selected_files

            mode_label = "Directory Scan" if input_mode == "Single Path" else "CSV Batch"
            st.info(f"**{mode_label} Mode Active**\n\n{total_files} files | {selected_files} selected | ~{total_scenes} processing units")

            # Path selector for metadata inspection
            if valid_paths:
                st.markdown("---")
                st.markdown("**Inspect Path Metadata**")

                # Initialize selected path index in session state
                if 'selected_path_index' not in st.session_state:
                    st.session_state['selected_path_index'] = 0

                # Create display options with truncated paths for readability
                path_options = []
                for i, path in enumerate(valid_paths):
                    # Truncate path if too long
                    display_path = path if len(path) <= 60 else "..." + path[-57:]
                    path_options.append(f"{i+1}. {display_path}")

                selected_index = st.selectbox(
                    "Select path to inspect",
                    range(len(valid_paths)),
                    format_func=lambda x: path_options[x],
                    key="path_selector",
                    help="Choose a file path to view its metadata"
                )

                st.session_state['selected_path_index'] = selected_index
                selected_path = valid_paths[selected_index]

                # Store current path for crop validation (handled in crop settings section)
                st.session_state['csv_selected_path'] = selected_path

                # Display the full path
                st.caption("Full path:")
                st.code(selected_path, language=None)

                # Show metadata for selected path
                if BIOIO_AVAILABLE:
                    if st.checkbox("Show Metadata", key="show_metadata_csv"):
                        # Pre-warm the BioImage cache for faster preview loading
                        with st.spinner("Loading metadata..."):
                            get_cached_bioimage(selected_path, scene=scene_sel)

                        meta = get_bio_metadata(selected_path)
                        if meta:
                            st.json(meta)

                            # Auto-save pixel sizes and anisotropy to CSV if available
                            # Single source of truth: voxel_xy_um, voxel_z_um, anisotropy_ratio
                            if "voxel_size_x_um" in meta and "voxel_size_z_um" in meta:
                                pixel_updates = {
                                    "voxel_xy_um": str(meta["voxel_size_x_um"]),
                                    "voxel_z_um": str(meta["voxel_size_z_um"]),
                                    "anisotropy_ratio": str(meta["anisotropy_ratio"]),
                                }
                                params = update_params_csv(params_csv_path, pixel_updates, stage_hint="metadata")
                                st.success(f" Auto-saved pixel sizes: XY={meta['voxel_size_x_um']:.3f}µm, Z={meta['voxel_size_z_um']:.3f}µm, Anisotropy={meta['anisotropy_ratio']:.3f}")
                        else:
                            st.caption("No metadata available")
                else:
                    st.warning("bioio not available - cannot display metadata")

                # ==================== IMAGE PREVIEW SECTION ====================
                st.markdown("---")
                st.markdown("**Preview Selected File**")

                # Initialize session state for preview settings
                if 'preview_enabled' not in st.session_state:
                    st.session_state['preview_enabled'] = False

                # Enable/disable preview
                preview_enabled = st.checkbox(
                    "Enable Preview",
                    value=st.session_state.get('preview_enabled', False),
                    key="preview_checkbox",
                    help="Load and preview the selected file"
                )

                if preview_enabled:
                    st.session_state['preview_enabled'] = True

                    # Get metadata to determine available channels and timepoints
                    meta = get_bio_metadata(selected_path)

                    print(f"\nDEBUG CSV Preview: meta dict keys = {meta.keys() if meta else 'EMPTY'}")
                    print(f"DEBUG CSV Preview: meta['channels'] = {meta.get('channels', 'KEY MISSING') if meta else 'NO META'}")
                    print(f"DEBUG CSV Preview: meta['num_channels'] = {meta.get('num_channels', 'KEY MISSING') if meta else 'NO META'}")
                    print(f"DEBUG CSV Preview: meta['num_z'] = {meta.get('num_z', 'KEY MISSING') if meta else 'NO META'}")

                    if meta and BIOIO_AVAILABLE:
                        # Initialize session state for CSV preview settings (same as Single Path)
                        if 'csv_preview_timepoint' not in st.session_state:
                            st.session_state['csv_preview_timepoint'] = 0
                        if 'csv_preview_z_mode' not in st.session_state:
                            st.session_state['csv_preview_z_mode'] = "Single Slice"  # Default to Single Slice (faster)
                        if 'csv_preview_z_slice' not in st.session_state:
                            # Default to middle Z slice
                            num_z = meta.get('num_z', 1)
                            st.session_state['csv_preview_z_slice'] = num_z // 2

                        # Preview controls (same layout as Single Path)
                        preview_col1, preview_col2 = st.columns(2)

                        with preview_col1:
                            # Scene selector - read from dataset_df['scenes'] for selected file
                            scene_names_csv = meta.get('scenes', [])
                            n_scenes_csv = len(scene_names_csv) if scene_names_csv else 1

                            if n_scenes_csv > 1:
                                # Get scene configuration from dataset_df for this file
                                selected_scene_indices = list(range(n_scenes_csv))  # Default to all scenes

                                # Try to get per-file scene config from dataset_df
                                if st.session_state.get('dataset_paths') is not None:
                                    dataset_df = st.session_state['dataset_paths']
                                    matching_rows = dataset_df[dataset_df['path'] == selected_path]
                                    if not matching_rows.empty:
                                        scenes_config = matching_rows['scenes'].iloc[0]
                                        if scenes_config and str(scenes_config).strip() and str(scenes_config).strip().lower() != 'all':
                                            try:
                                                # Parse "0,2,4" -> [0,2,4]
                                                selected_scene_indices = [int(x) for x in str(scenes_config).split(',') if x.strip()]
                                            except (ValueError, AttributeError):
                                                selected_scene_indices = list(range(n_scenes_csv))

                                # Build scene options for preview dropdown
                                csv_preview_scene_options = []
                                for idx in selected_scene_indices:
                                    if idx < len(scene_names_csv):
                                        scene_name = scene_names_csv[idx]
                                        csv_preview_scene_options.append(f"{idx}: {scene_name}")

                                if csv_preview_scene_options:
                                    # Initialize CSV preview scene index in session state
                                    if 'csv_preview_scene_idx' not in st.session_state:
                                        st.session_state['csv_preview_scene_idx'] = selected_scene_indices[0]

                                    # Ensure current preview scene is in selected list
                                    if st.session_state['csv_preview_scene_idx'] not in selected_scene_indices:
                                        st.session_state['csv_preview_scene_idx'] = selected_scene_indices[0]

                                    # Scene dropdown
                                    current_idx = selected_scene_indices.index(st.session_state['csv_preview_scene_idx'])
                                    csv_preview_scene_display = st.selectbox(
                                        "Scene",
                                        options=csv_preview_scene_options,
                                        index=current_idx,
                                        key="csv_preview_scene_select",
                                        help=f"Preview one of {len(selected_scene_indices)} selected scene(s) (configured in 'Configure Scenes Per File')"
                                    )
                                    # Extract scene index from display string "0: #1" -> 0
                                    st.session_state['csv_preview_scene_idx'] = int(csv_preview_scene_display.split(":")[0])
                                    csv_preview_scene_sel = str(st.session_state['csv_preview_scene_idx'])
                                else:
                                    st.warning("⚠️ No scenes configured for preview")
                                    csv_preview_scene_sel = "0"
                            else:
                                # Single scene file
                                csv_preview_scene_sel = "0"

                            # Timepoint selector
                            num_timepoints = meta.get('num_timepoints', 1)
                            selected_timepoint = st.number_input(
                                "Timepoint",
                                min_value=0,
                                max_value=max(0, num_timepoints - 1),
                                value=st.session_state['csv_preview_timepoint'],
                                key="csv_preview_tp_input"
                            )
                            st.session_state['csv_preview_timepoint'] = selected_timepoint

                            # Channel selection using checkboxes
                            st.markdown("**Channels:**")
                            n_channels = meta.get('num_channels', 1)
                            channel_cols = st.columns(min(n_channels, 3))
                            selected_channels = []
                            for ch_idx in range(n_channels):
                                with channel_cols[ch_idx % 3]:
                                    ch_name = meta.get('channels', [])[ch_idx] if ch_idx < len(meta.get('channels', [])) else f"Ch{ch_idx}"
                                    if st.checkbox(f"{ch_name}", value=(ch_idx == 0), key=f"csv_preview_ch_{ch_idx}"):
                                        selected_channels.append(ch_idx)

                        with preview_col2:
                            # Z-slice mode (same as Single Path)
                            z_modes = ["Single Slice", "Max Projection"]
                            z_display_mode = st.selectbox(
                                "Z Display",
                                options=z_modes,
                                index=z_modes.index(st.session_state['csv_preview_z_mode']),
                                key="csv_preview_z_mode_select",
                                help="Single Slice: Fast (~1s). Max Projection: Slower (~5s for 30 slices)"
                            )
                            st.session_state['csv_preview_z_mode'] = z_display_mode

                            # Single slice selector if needed
                            if z_display_mode == "Single Slice":
                                num_z = meta.get('num_z', 1)
                                # Clamp cached value to valid range for this file
                                cached_z = st.session_state.get('csv_preview_z_slice', num_z // 2)
                                clamped_z = min(max(0, cached_z), num_z - 1)
                                preview_z = st.number_input(
                                    "Z-slice",
                                    min_value=0,
                                    max_value=max(0, num_z - 1),
                                    value=clamped_z,
                                    key="csv_preview_z_slice_input",
                                    help=f"Valid range: 0-{num_z-1} (middle: {num_z//2})"
                                )
                                st.session_state['csv_preview_z_slice'] = preview_z
                            else:
                                preview_z = st.session_state['csv_preview_z_slice']

                        # Pre-compute and cache the preview slices
                        # Only run pre-computation if parameters have changed
                        if selected_channels:
                            import time

                            # Create cache key from current parameters
                            z_param = -1 if z_display_mode == "Max Projection" else preview_z
                            cache_key = f"{selected_path}_{selected_timepoint}_{tuple(selected_channels)}_{z_param}_{csv_preview_scene_sel}"

                            # Check if we've already pre-computed for these parameters
                            if st.session_state.get('csv_preview_cache_key') != cache_key:
                                t_precache = time.perf_counter()
                                print("\n" + "="*60)
                                print("CSV PREVIEW PRE-COMPUTATION TIMING")
                                print(f"File: {selected_path[-60:]}")
                                print(f"Channels: {selected_channels}")
                                print(f"Z-mode: {z_display_mode}")
                                print(f"Scene: {csv_preview_scene_sel}")
                                print("="*60)

                                for ch in selected_channels:
                                    t0 = time.perf_counter()
                                    get_cached_preview_slice(selected_path, selected_timepoint, ch, z_param, scene=csv_preview_scene_sel)
                                    print(f"  Channel {ch}: {(time.perf_counter()-t0)*1000:.1f}ms")

                                print(f"\n⏱️  TOTAL PRE-COMPUTATION: {(time.perf_counter()-t_precache)*1000:.1f}ms ({(time.perf_counter()-t_precache):.2f}s)")
                                print("="*60 + "\n")

                                # Mark this parameter set as cached
                                st.session_state['csv_preview_cache_key'] = cache_key

                        # Warn if no channels selected
                        if not selected_channels:
                            st.warning(" Please select at least one channel to preview.")

                        # Load and display preview button
                        if st.button("Load Preview", key="load_preview_btn", disabled=(not selected_channels)):
                            t_start = time.perf_counter()
                            print("\n" + "="*60)
                            print("CSV MODE PREVIEW - TIMING ANALYSIS")
                            print(f"File path: {selected_path}")
                            print(f"Selected channels: {selected_channels}")
                            print(f"Timepoint: {selected_timepoint}")
                            print(f"Z-display mode: {z_display_mode}")
                            print("="*60 + "\n")

                            with st.spinner("Loading image..."):
                                try:
                                    # Load each channel using cached preview slices (same as Single Path)
                                    channel_images = []
                                    z_param = -1 if z_display_mode == "Max Projection" else preview_z

                                    for ch in selected_channels:
                                        t_ch = time.perf_counter()
                                        print(f"\n  Channel {ch}:")

                                        # Use cached preview slice
                                        t0 = time.perf_counter()
                                        img_2d = get_cached_preview_slice(
                                            selected_path,
                                            selected_timepoint,
                                            ch,
                                            z_param,
                                            scene=csv_preview_scene_sel
                                        )

                                        if img_2d is None:
                                            st.error(f"Failed to load channel {ch}")
                                            continue

                                        mode_str = "max projection" if z_param == -1 else f"slice Z={z_param}"
                                        print(f"    ⏱️  Get cached slice ({mode_str}): {(time.perf_counter()-t0)*1000:.1f}ms")
                                        print(f"    📦 Result shape: {img_2d.shape}, dtype: {img_2d.dtype}")

                                        # Apply crop if enabled (same as Single Path)
                                        if crop_enabled and st.session_state.get('crop_coords_calculated'):
                                            t0 = time.perf_counter()
                                            crop_coords = st.session_state['crop_coords']
                                            z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                                            img_2d = img_2d[y_min:y_max, x_min:x_max]
                                            print(f"    ⏱️  Crop: {(time.perf_counter()-t0)*1000:.1f}ms")

                                        channel_images.append(img_2d)
                                        print(f"  ✅ Channel {ch} total: {(time.perf_counter()-t_ch)*1000:.1f}ms")

                                    # Normalize and display (same as Single Path)
                                    if len(channel_images) == 0:
                                        st.warning("No images loaded")
                                    elif len(channel_images) == 1:
                                        # Single channel - grayscale
                                        t0 = time.perf_counter()
                                        display_img = normalize_for_display(channel_images[0])
                                        from PIL import Image
                                        pil_img = Image.fromarray(display_img, mode='L')
                                        print(f"⏱️  Normalize & create PIL image: {(time.perf_counter()-t0)*1000:.1f}ms")

                                        t0 = time.perf_counter()
                                        st.session_state['preview_image_csv'] = pil_img
                                        caption = f"Channel {selected_channels[0]} (T={selected_timepoint}, {z_display_mode})"
                                        st.image(pil_img, caption=caption, width='stretch')
                                        print(f"⏱️  Display image: {(time.perf_counter()-t0)*1000:.1f}ms")
                                    else:
                                        # Multiple channels - create RGB merge (same as Single Path)
                                        t0 = time.perf_counter()
                                        h, w = channel_images[0].shape
                                        rgb_img = np.zeros((h, w, 3), dtype=np.uint8)

                                        # Map channels to RGB colors
                                        color_map = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]  # R, G, B
                                        for idx, img in enumerate(channel_images[:3]):
                                            normalized = normalize_for_display(img)
                                            for color_idx, intensity in enumerate(color_map[idx]):
                                                if intensity > 0:
                                                    rgb_img[:, :, color_idx] = np.maximum(
                                                        rgb_img[:, :, color_idx],
                                                        (normalized * intensity).astype(np.uint8)
                                                    )

                                        from PIL import Image
                                        pil_img = Image.fromarray(rgb_img, mode='RGB')
                                        print(f"⏱️  Create RGB composite: {(time.perf_counter()-t0)*1000:.1f}ms")

                                        t0 = time.perf_counter()
                                        st.session_state['preview_image_csv'] = pil_img
                                        caption = f"Composite (T={selected_timepoint}, {z_display_mode})"
                                        st.image(pil_img, caption=caption, width='stretch')
                                        print(f"⏱️  Display composite: {(time.perf_counter()-t0)*1000:.1f}ms")

                                    # Store metadata for "Open in new tab" button
                                    st.session_state['preview_image_info_csv'] = {
                                        'path': selected_path,
                                        'timepoint': selected_timepoint,
                                        'channels': selected_channels,
                                        'z_mode': z_display_mode,
                                        'cropped': crop_enabled and st.session_state.get('crop_coords_calculated', False)
                                    }

                                    print(f"\n{'='*60}")
                                    print(f"✅ TOTAL PREVIEW TIME: {(time.perf_counter()-t_start)*1000:.1f}ms ({(time.perf_counter()-t_start):.2f}s)")
                                    print(f"{'='*60}\n")

                                except Exception as e:
                                    print(f"\n{'='*60}")
                                    print("PREVIEW LOADING FAILED - ERROR")
                                    print(f"Exception: {e}")
                                    print(f"{'='*60}\n")
                                    st.error(f"Failed to load preview: {str(e)}")
                                    import traceback
                                    st.code(traceback.format_exc())

                        # Open in new tab button (only shown if image is loaded)
                        if 'preview_image_csv' in st.session_state:
                            if st.button("Open in New Browser Tab", key="open_new_tab_csv"):
                                try:
                                    import base64
                                    from io import BytesIO

                                    # Convert PIL image to bytes
                                    img_buffer = BytesIO()
                                    st.session_state['preview_image_csv'].save(img_buffer, format='PNG')
                                    img_bytes = img_buffer.getvalue()

                                    # Convert to base64 for embedding in HTML
                                    img_base64 = base64.b64encode(img_bytes).decode()

                                    # Get image info for title
                                    info = st.session_state['preview_image_info_csv']
                                    path_name = Path(info['path']).stem
                                    ch_names = "_".join([str(c) for c in info['channels']])
                                    z_name = info['z_mode'].replace(" ", "_")
                                    crop_suffix = "_Crop" if info.get('cropped', False) else ""

                                    title = f"{path_name}_T{info['timepoint']}_Ch{ch_names}_{z_name}{crop_suffix}"

                                    # Create HTML with JavaScript to open new window
                                    html = f"""
                                    <script>
                                        var newWindow = window.open('', '_blank');
                                        newWindow.document.write('<html><head><title>{title}</title></head><body style="margin:0; display:flex; justify-content:center; align-items:center; height:100vh; background-color:#000;">');
                                        newWindow.document.write('<img src="data:image/png;base64,{img_base64}" style="max-width:100%; max-height:100%; object-fit:contain;">');
                                        newWindow.document.write('</body></html>');
                                        newWindow.document.close();
                                    </script>
                                    """

                                    st.components.v1.html(html, height=0)
                                    st.success(f"Opening image in new tab: {title}")

                                except Exception as e:
                                    st.error(f"Failed to open in new tab: {str(e)}")

                    else:
                        st.warning("Metadata not available. Cannot determine channel/timepoint information.")
                else:
                    st.session_state['preview_enabled'] = False

    # Save Data Settings button at the end of the tab
    st.markdown("---")
    if st.button("💾 Save Data Settings", key="save_data", width='stretch'):
        # Convert "All Scenes" to "all" for saving
        scene_value = "all" if scene_sel == "All Scenes" else scene_sel

        updates = {
            "scene": scene_value,
            "tp_range": tp_range,
            "channels_to_process": channels_to_process,
            "nuclei_channel_index": str(int(nuclei_ch)),
            "cyto_channel_index": str(int(cyto_ch)),
            "crop_enabled": str(crop_enabled),
            "crop_percentage": str(st.session_state.get("crop_percentage", 20)),
            "crop_xy_only": str(st.session_state.get("crop_xy_only", True)),
            "debug_mode": str(debug_mode_load),
        }

        # DEBUG: Log what's being saved
        print("\n[DEBUG BFS.py] Saving Data Settings:", flush=True)
        print(f"  tp_range: '{tp_range}'", flush=True)
        print(f"  channels_to_process: '{channels_to_process}'", flush=True)
        print(f"  scene: '{scene_value}'", flush=True)

        # Save path info based on mode
        if input_mode == "Single Path":
            updates["raw"] = raw_path
        else:
            # Store CSV full path (now saved to disk in configs dir)
            if st.session_state.get('csv_filepath'):
                updates["raw"] = st.session_state['csv_filepath']

        # Save input mode for restoration on app restart
        updates["input_mode"] = input_mode

        # Save main parameters first
        params = update_params_csv(params_csv_path, updates, stage_hint="io")

        # Add channel metadata if available (separately, with remove_prefix)
        if 'bio_metadata' in st.session_state and st.session_state['bio_metadata']:
            meta = st.session_state['bio_metadata']
            channels = meta.get('channels', [])
            if channels:
                # Skip if channel names are generic/useless (e.g., 'Channel:0:0')
                is_generic = all('Channel:' in str(ch) and ':' in str(ch) for ch in channels)
                if not is_generic:
                    # Save channel metadata using update_params_in_csv with remove_prefix
                    channel_updates = {'channel_count': str(len(channels))}
                    for idx, ch_name in enumerate(channels):
                        channel_updates[f'ch{idx}_name'] = ch_name
                    update_params_in_csv(params_csv_path, channel_updates, remove_prefix='ch')
                    st.caption(f"✓ Saved {len(channels)} channel names: {', '.join(channels)}")

        st.success(f"✓ Saved {len(updates)} Load Data settings to parameters CSV")

# ==================== TAB: PREPROCESSING ====================

with tabs[1]:
    st.subheader("Preprocessing")

    # Debug mode toggle
    debug_mode_preproc = st.checkbox(
        "🐛 Debug Mode (Verbose Console Logging)",
        value=get_param(params, "debug_mode", False),
        key="debug_mode_preprocessing",
        help="Enable verbose debug output to console for troubleshooting"
    )

    st.markdown("### Preprocessing Pipeline")
    st.caption(" Steps run in order: **Black Ref → Attenuation → Denoise**")

    # Save raw TIFFs checkbox (for Raw Extraction only)
    save_raw = st.checkbox(
        "Save Raw TIFFs (Raw Extraction Only)",
        value=get_param(params, "save_raw", False),
        key="save_raw",
        help="Save raw TIFF files when extracting from ND2/CZI/OME-ZARR. Does NOT affect denoise processing (use 'Denoise Input Source' to control denoise input)."
    )

    # ==================== PERFORMANCE SETTINGS ====================
    st.markdown("---")
    st.markdown("### ⚡ Performance Settings")
    st.caption("Configure parallel workers for each preprocessing step")

    perf_col1, perf_col2, perf_col3 = st.columns(3)

    with perf_col1:
        raw_workers = st.number_input(
            "Raw Extraction Workers",
            value=int(get_param(params, "raw_workers", 16)),
            min_value=1,
            max_value=64,
            key="raw_workers",
            help="Parallel workers for extracting scenes from raw files (uses zstd compression)"
        )

        blackref_workers = st.number_input(
            "Black Reference Workers",
            value=int(get_param(params, "blackref_workers", 8)),
            min_value=1,
            max_value=32,
            key="blackref_workers",
            help="Parallel workers for BR subtraction"
        )

    with perf_col2:
        zatt_workers = st.number_input(
            "Z-Attenuation Workers",
            value=int(get_param(params, "zatt_workers", 2)),
            min_value=1,
            max_value=16,
            key="zatt_workers",
            help="Parallel workers for Z-attenuation correction"
        )

        denoise_batch_workers = st.number_input(
            "Denoise: Batch Workers",
            value=int(get_param(params, "denoise_batch_workers", 1)),
            min_value=1,
            max_value=16,
            key="denoise_batch_workers",
            help="Files processed in parallel (Level 1)"
        )

    with perf_col3:
        denoise_max_workers = st.number_input(
            "Denoise: Max Workers",
            value=int(get_param(params, "denoise_max_workers", 4)),
            min_value=1,
            max_value=16,
            key="denoise_max_workers",
            help="(Channel, Timepoint) tasks in parallel per file (Level 2)"
        )

        denoise_file_workers = st.number_input(
            "Denoise: File Workers",
            value=int(get_param(params, "denoise_file_workers", 2)),
            min_value=1,
            max_value=8,
            key="denoise_file_workers",
            help="I/O threads inside each CP3 subprocess (Level 3)"
        )

    st.caption("💡 **Denoise 3-level parallelism:** Batch Workers (files) × Max Workers (C×T tasks) × File Workers (I/O threads)")

    # ==================== SKIP-IF-EXISTS CONTROLS ====================
    st.markdown("---")
    st.markdown("### ⏭ Skip-If-Exists Controls")
    st.caption("Skip processing if output already exists (speeds up reruns)")

    skip_col1, skip_col2, skip_col3, skip_col4 = st.columns(4)

    with skip_col1:
        raw_skip_if_exists = st.checkbox(
            "Skip Raw Extraction",
            value=get_param(params, "raw_skip_if_exists", False),
            key="raw_skip_if_exists",
            help="Skip if Raw/ output exists"
        )

    with skip_col2:
        blackref_skip_if_exists = st.checkbox(
            "Skip Black Reference",
            value=get_param(params, "blackref_skip_if_exists", False),
            key="blackref_skip_if_exists",
            help="Skip if BR output exists"
        )

    with skip_col3:
        zatt_skip_if_exists = st.checkbox(
            "Skip Z-Attenuation",
            value=get_param(params, "zatt_skip_if_exists", False),
            key="zatt_skip_if_exists",
            help="Skip if attenuation output exists"
        )

    with skip_col4:
        denoise_skip_if_exists = st.checkbox(
            "Skip Denoise",
            value=get_param(params, "denoise_skip_if_exists", False),
            key="denoise_skip_if_exists",
            help="Skip if denoised output exists"
        )

    # ==================== BLACK REFERENCE SUBTRACTION ====================
    with st.expander(" Black Reference / Fixed Pixel Offset Correction", expanded=False):
        blackref_enabled = st.checkbox(
            "Enable Black Reference / Fixed Offset Correction",
            value=get_param(params, "blackref_enabled", False),
            key="blackref_enabled",
            help="Remove camera fixed pattern noise using BR images or fixed pixel offset"
        )

        if blackref_enabled:
            # Mode selector: Image Subtraction or Fixed Pixel Offset
            blackref_mode = st.radio(
                "Correction Mode",
                options=["Image Subtraction", "Fixed Pixel Offset"],
                index=0 if get_param(params, "blackref_mode", "image") == "image" else 1,
                key="blackref_mode_radio",
                help="Image: Use BR image files (best). Fixed Offset: Constant value subtraction (when BR unavailable)"
            )

            # Convert radio selection to parameter value
            blackref_mode = "image" if blackref_mode == "Image Subtraction" else "offset"

            if blackref_mode == "offset":
                # Fixed Pixel Offset Mode
                st.info("ℹ **Fixed Pixel Offset Mode**: Subtracts constant camera offset from all pixels. Output → `FixedOffsetCorrected/`")

                blackref_pixel_offset = st.number_input(
                    "Pixel Offset Value",
                    value=int(get_param(params, "blackref_pixel_offset", 100)),
                    min_value=0,
                    max_value=500,
                    key="blackref_pixel_offset",
                    help="Constant pixel value to subtract (typical: 100 for 1x1 binning, 400 for 2x2 binning)"
                )

                st.caption("💡 **Tip**: Use 100 for 1x1 binning, 400 for 2x2 binning. Consult camera manual for exact offset.")

            else:
                # Image Subtraction Mode (existing BR logic)
                st.info("ℹ **Image Subtraction Mode**: Uses BR image files. Output → `BROffsetCorrected/`")

                blackref_auto_detect = st.checkbox(
                    "Auto-detect BR files",
                    value=get_param(params, "blackref_auto_detect", True),
                    key="blackref_auto_detect",
                    help="Automatically find BR files with '_BR' suffix in same directory as raw files"
                )

                if not blackref_auto_detect:
                    st.markdown("**Manual BR File Paths** (leave empty if channel not used)")
                    blackref_manual_ch0 = st.text_input(
                        "Channel C0 BR Path",
                        value=get_param(params, "blackref_manual_ch0", ""),
                        key="blackref_manual_ch0",
                        help="Path to black reference file for channel C0 (ND2/CZI/TIF)"
                    )
                    blackref_manual_ch1 = st.text_input(
                        "Channel C1 BR Path",
                        value=get_param(params, "blackref_manual_ch1", ""),
                        key="blackref_manual_ch1",
                        help="Path to black reference file for channel C1"
                    )
                    blackref_manual_ch2 = st.text_input(
                        "Channel C2 BR Path",
                        value=get_param(params, "blackref_manual_ch2", ""),
                        key="blackref_manual_ch2",
                        help="Path to black reference file for channel C2"
                    )

                col_br1, col_br2 = st.columns(2)

                with col_br1:
                    blackref_nd2_pattern = st.text_input(
                        "BR Pattern",
                        value=get_param(params, "blackref_nd2_pattern", "*_BR*"),
                        key="blackref_nd2_pattern",
                        help="Glob pattern for BR file detection"
                    )
                    blackref_workers = st.number_input(
                        "Workers",
                        value=int(get_param(params, "blackref_workers", 8)),
                        min_value=1,
                        key="blackref_workers_detail",
                        help="Parallel workers for BR subtraction"
                    )
                    blackref_save_projections = st.checkbox(
                        "Save BR Projections",
                        value=get_param(params, "blackref_save_projections", True),
                        key="blackref_save_projections",
                        help="Save median-projected BR images for QC"
                    )

                with col_br2:
                    blackref_glob = st.text_input(
                        "Raw Files Glob",
                        value=get_param(params, "blackref_glob", "**/*.tif*"),
                        key="blackref_glob",
                        help="Pattern for raw TIFF files to process (use **/*.tif* for recursive subdirectory search)"
                    )
                    blackref_bigtiff = st.checkbox(
                        "BigTIFF",
                        value=get_param(params, "blackref_bigtiff", True),
                        key="blackref_bigtiff"
                    )

                with st.expander("Advanced BR Settings"):
                    blackref_compression = st.selectbox(
                        "Compression",
                        options=["zlib", "lzw", "none"],
                        index=["zlib", "lzw", "none"].index(get_param(params, "blackref_compression", "zlib")),
                        key="blackref_compression"
                    )
                    blackref_compresslevel = st.number_input(
                        "Compression Level (1-9)",
                        value=int(get_param(params, "blackref_compresslevel", 6)),
                        min_value=1,
                        max_value=9,
                        key="blackref_compresslevel"
                    )

    # ==================== Z-ATTENUATION & PHOTOBLEACHING ====================
    with st.expander(" Z-Attenuation & Photobleaching Correction", expanded=False):
        zatt_enabled = st.checkbox(
            "Enable Z-Attenuation & Photobleach Correction",
            value=get_param(params, "zatt_enabled", False),
            key="zatt_enabled",
            help="Correct for depth-dependent signal loss and time-dependent photobleaching"
        )

        if zatt_enabled:
            st.info("ℹ **Single-pass correction**: Handles both Z-attenuation AND photobleaching. Diagnostics → QC_Diagnostics/")

            # Channel Selection
            # Try to get path from batch mode first, then single mode
            metadata_path = None
            dataset_paths = st.session_state.get('dataset_paths', None)

            if dataset_paths is not None and len(dataset_paths) > 0:
                # CSV batch mode - use first file for metadata
                metadata_path = dataset_paths.iloc[0]['path']
            elif 'raw_path' in st.session_state and st.session_state['raw_path']:
                # Single path mode
                metadata_path = st.session_state['raw_path']

            if metadata_path:
                metadata = get_bio_metadata(metadata_path)
                channels = metadata.get('channels', [])

                if channels:
                    st.markdown("**Channels to Process**")
                    st.caption("ℹ️ Select fluorescence channels (brightfield typically excluded)")

                    # Create checkboxes for each channel
                    selected_channels = []
                    num_cols = min(len(channels), 4)
                    cols = st.columns(num_cols)

                    for idx, channel in enumerate(channels):
                        with cols[idx % num_cols]:
                            # Default: select non-brightfield channels
                            default_checked = 'bright' not in channel.lower()
                            if st.checkbox(
                                channel,
                                value=default_checked,
                                key=f"zatt_channel_{idx}_{channel}"
                            ):
                                selected_channels.append(channel)

                    # Store as param (will be saved when params are collected)
                    if selected_channels:
                        st.session_state['zatt_channels'] = ",".join(selected_channels)
                    else:
                        st.warning("⚠️ No channels selected. Z-attenuation will be skipped.")
                        st.session_state['zatt_channels'] = ""
                else:
                    st.info("ℹ️ Channel information not available from metadata. All channels will be processed.")
                    st.session_state['zatt_channels'] = ""
            else:
                st.info("ℹ️ Load a dataset in the 'Load Data' tab to see available channels.")
                st.session_state['zatt_channels'] = ""

            st.markdown("**Models & Strategy**")
            col_za1, col_za2 = st.columns(2)

            with col_za1:
                zatt_z_model = st.selectbox(
                    "Z-Attenuation Model",
                    options=["exp", "ma", "none"],
                    index=["exp", "ma", "none"].index(get_param(params, "zatt_z_model", "exp")),
                    key="zatt_z_model",
                    help="exp: exponential fit; ma: moving average; none: skip Z correction"
                )
                zatt_z_fit_auto = st.selectbox(
                    "Z Fit Start Detection",
                    options=["max_hi", "max_stat", "none"],
                    index=["max_hi", "max_stat", "none"].index(get_param(params, "zatt_z_fit_auto", "max_hi")),
                    key="zatt_z_fit_auto",
                    help="Auto-detect where to start exponential fit"
                )
                zatt_z_boost_min_auto = st.selectbox(
                    "Z Boost Region",
                    options=["fit_start", "max_hi", "max_stat", "none"],
                    index=["fit_start", "max_hi", "max_stat", "none"].index(get_param(params, "zatt_z_boost_min_auto", "fit_start")),
                    key="zatt_z_boost_min_auto",
                    help="Auto-determine which Z slices to boost"
                )

            with col_za2:
                zatt_time_model = st.selectbox(
                    "Time (Photobleach) Model",
                    options=["auto", "exp", "ma", "none"],
                    index=["auto", "exp", "ma", "none"].index(get_param(params, "zatt_time_model", "auto")),
                    key="zatt_time_model",
                    help="auto: select best fit; exp: exponential; ma: moving average; none: skip photobleach correction"
                )
                zatt_time_window = st.number_input(
                    "Time MA Window",
                    value=int(get_param(params, "zatt_time_window", 7)),
                    min_value=3,
                    key="zatt_time_window",
                    help="Moving average window for time smoothing"
                )
                zatt_time_edge_trim = st.number_input(
                    "Time Edge Trim",
                    value=int(get_param(params, "zatt_time_edge_trim", 3)),
                    min_value=0,
                    key="zatt_time_edge_trim",
                    help="Frames to trim from start/end for robust fitting"
                )

            st.markdown("**Boost & Targets**")
            col_za3, col_za4 = st.columns(2)

            with col_za3:
                zatt_max_gain = st.number_input(
                    "Max Gain",
                    value=float(get_param(params, "zatt_max_gain", 10.0)),
                    min_value=1.0,
                    key="zatt_max_gain",
                    help="Maximum allowed gain factor"
                )
                zatt_boost_only_z = st.checkbox(
                    "Boost Only (Z)",
                    value=get_param(params, "zatt_boost_only_z", True),
                    key="zatt_boost_only_z",
                    help="Only boost, never attenuate along Z"
                )
                zatt_boost_only_t = st.checkbox(
                    "Boost Only (Time)",
                    value=get_param(params, "zatt_boost_only_t", True),
                    key="zatt_boost_only_t",
                    help="Only boost, never attenuate over time"
                )

            with col_za4:
                zatt_target_percentile = st.number_input(
                    "Target Percentile",
                    value=float(get_param(params, "zatt_target_percentile", 60.0)),
                    min_value=1.0,
                    max_value=99.0,
                    key="zatt_target_percentile",
                    help="Target intensity percentile for normalization"
                )
                zatt_time_auto_exp_margin = st.number_input(
                    "Auto Exp Margin",
                    value=float(get_param(params, "zatt_time_auto_exp_margin", 0.98)),
                    min_value=0.8,
                    max_value=1.0,
                    key="zatt_time_auto_exp_margin",
                    help="Auto-selection margin (0.98 = exp must be 2% better than MA)"
                )

            with st.expander("Advanced Z-Attenuation Settings"):
                col_za_adv1, col_za_adv2 = st.columns(2)

                with col_za_adv1:
                    zatt_workers = st.number_input(
                        "Workers",
                        value=int(get_param(params, "zatt_workers", 2)),
                        min_value=1,
                        key="zatt_workers_adv"
                    )
                    zatt_z_chunk = st.number_input(
                        "Z Chunk Size",
                        value=int(get_param(params, "zatt_z_chunk", 32)),
                        min_value=8,
                        key="zatt_z_chunk",
                        help="Z chunk size for memory efficiency"
                    )
                    zatt_prepass_fast = st.checkbox(
                        "Fast Prepass",
                        value=get_param(params, "zatt_prepass_fast", True),
                        key="zatt_prepass_fast",
                        help="Use spatial subsampling for fast prepass"
                    )

                with col_za_adv2:
                    zatt_xy_stride = st.number_input(
                        "XY Stride",
                        value=int(get_param(params, "zatt_xy_stride", 16)),
                        min_value=1,
                        key="zatt_xy_stride",
                        help="XY subsampling stride for prepass"
                    )
                    zatt_use_gpu = st.checkbox(
                        "Use GPU",
                        value=get_param(params, "zatt_use_gpu", True),
                        key="zatt_use_gpu"
                    )
                    zatt_apply_gain = st.checkbox(
                        "Apply Gain",
                        value=get_param(params, "zatt_apply_gain", True),
                        key="zatt_apply_gain"
                    )

            with st.expander("Output & Diagnostics"):
                zatt_save_plots = st.checkbox(
                    "Save Diagnostic Plots",
                    value=get_param(params, "zatt_save_plots", True),
                    key="zatt_save_plots",
                    help="Save QC_Diagnostics/Normalization_QC.pdf"
                )
                zatt_save_fits = st.checkbox(
                    "Save Time Fits",
                    value=get_param(params, "zatt_save_fits", True),
                    key="zatt_save_fits",
                    help="Save time model parameters to CSVs"
                )
                zatt_save_z_fits = st.checkbox(
                    "Save Z Fits",
                    value=get_param(params, "zatt_save_z_fits", True),
                    key="zatt_save_z_fits",
                    help="Save Z fit parameters to CSV"
                )

    # ==================== CELLPOSE 3 DENOISING ====================
    with st.expander(" Cellpose 3 Denoising", expanded=True):
        denoise_enabled = st.checkbox(
            "Run Denoise",
            value=get_param(params, "denoise_enabled", True),
            key="denoise_enabled",
            help="Run Cellpose 3 denoising on preprocessed images"
        )

        if denoise_enabled:
            # Denoise input source selection
            denoise_input_source = st.selectbox(
                "Denoise Input Source",
                options=["Auto (use preprocessing chain)", "Raw (no preprocessing)",
                         "Fixed Offset Corrected", "Attenuation Corrected",
                         "Fixed Offset + Attenuation Corrected"],
                index=["Auto (use preprocessing chain)", "Raw (no preprocessing)",
                       "Fixed Offset Corrected", "Attenuation Corrected",
                       "Fixed Offset + Attenuation Corrected"].index(
                    get_param(params, "denoise_input_source", "Auto (use preprocessing chain)")
                ),
                key="denoise_input_source",
                help="Select which preprocessed images to denoise. 'Auto' uses the output from enabled preprocessing steps."
            )

            # BLACK OFFSET AUTO-SET TO 0 (moved to BR preprocessing step)
            if blackref_enabled:
                st.info("ℹ **Black offset set to 0** (preprocessing step handles offset correction)")
                denoise_black_offset = 0
            else:
                st.warning("⚠️ **No offset correction enabled**. Consider enabling 'Black Reference / Fixed Offset Correction' preprocessing step.")
                denoise_black_offset = 0  # Always 0 - offset correction moved to preprocessing

            denoise_method = st.radio(
                "Denoising Method",
                options=["Dynamic Rescaling", "Constant Rescaling"],
                index=0 if get_param(params, "denoise_method", "Dynamic Rescaling") == "Dynamic Rescaling" else 1,
                key="denoise_method"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Core Settings**")
                denoise_norm = st.selectbox(
                    "Normalization",
                    options=["none", "minmax", "percentile"],
                    index=["none", "minmax", "percentile"].index(get_param(params, "denoise_norm", "percentile")),
                    key="denoise_norm"
                )
                denoise_p_low = st.number_input(
                    "Percentile Low",
                    value=float(get_param(params, "denoise_p_low", 1.0)),
                    key="denoise_p_low"
                )
                denoise_p_high = st.number_input(
                    "Percentile High",
                    value=float(get_param(params, "denoise_p_high", 99.0)),
                    key="denoise_p_high"
                )
                denoise_channels = st.text_input(
                    "Channel(s) to Denoise (e.g., 0 or 0,1 or all)",
                    value=str(get_param(params, "denoise_channels", get_param(params, "channels_to_process", "0"))),
                    key="denoise_channels",
                    help="Defaults to 'Channels to Process' from Load Data tab if not specified"
                )

            with col2:
                denoise_eval_mode = st.selectbox(
                    "Eval Mode",
                    options=["slice", "3d"],
                    index=0 if get_param(params, "denoise_eval_mode", "slice") == "slice" else 1,
                    key="denoise_eval_mode",
                    help="slice: process 2D slices, 3d: process entire 3D volume"
                )

            if denoise_method == "Constant Rescaling":
                st.markdown("**Constant Rescaling Parameters**")
                col_const1, col_const2 = st.columns(2)

                with col_const1:
                    const_raw_max = st.number_input(
                        "Raw Max",
                        value=int(get_param(params, "const_raw_max", 2000)),
                        key="const_raw_max"
                    )
                    const_p99 = st.number_input(
                        "99th Percentile",
                        value=int(get_param(params, "const_p99", 8000)),
                        key="const_p99"
                    )

                with col_const2:
                    const_out_min = st.number_input(
                        "Denoised Min",
                        value=int(get_param(params, "const_out_min", 0)),
                        key="const_out_min"
                    )
                    const_out_max = st.number_input(
                        "Denoised Max",
                        value=int(get_param(params, "const_out_max", 65535)),
                        key="const_out_max"
                    )

            st.markdown("**CP3 Environment**")
            col_cp3_1, col_cp3_2 = st.columns(2)

            with col_cp3_1:
                use_external_cp3 = st.checkbox(
                    "Run in external CP3 environment",
                    value=True,
                    key="use_external_cp3"
                )

            with col_cp3_2:
                cp3_python = st.text_input(
                    "CP3 Python path",
                    value=get_param(params, "cp3_python", ""),
                    key="cp3_python"
                )
                cp3_env_name = st.text_input(
                    "CP3 Conda env name",
                    value=get_param(params, "cp3_env_name", "cellpose3"),
                    key="cp3_env_name"
                )

    # ==================== SAVE PREPROCESSING SETTINGS ====================
    if st.button(" Save Preprocessing Settings", width='stretch'):
        updates = {
            "save_raw": str(save_raw),
            "debug_mode": str(debug_mode_preproc),
            # Global processing parameters
            "tp_range": st.session_state.get("tp_range", ""),
            "channels_to_process": st.session_state.get("channels_to_process", "all"),
            # Performance settings (worker threads)
            "raw_workers": str(raw_workers),
            "blackref_workers": str(blackref_workers),
            "zatt_workers": str(zatt_workers),
            "denoise_batch_workers": str(denoise_batch_workers),
            "denoise_max_workers": str(denoise_max_workers),
            "denoise_file_workers": str(denoise_file_workers),
            # Skip-if-exists controls
            "raw_skip_if_exists": str(raw_skip_if_exists),
            "blackref_skip_if_exists": str(blackref_skip_if_exists),
            "zatt_skip_if_exists": str(zatt_skip_if_exists),
            "denoise_skip_if_exists": str(denoise_skip_if_exists),
        }

        # Black Reference parameters
        if blackref_enabled:
            updates.update({
                "blackref_enabled": str(blackref_enabled),
                "blackref_mode": blackref_mode,  # "image" or "offset"
            })

            if blackref_mode == "offset":
                # Fixed pixel offset mode
                updates["blackref_pixel_offset"] = str(blackref_pixel_offset)
            else:
                # Image subtraction mode
                updates.update({
                    "blackref_auto_detect": str(blackref_auto_detect),
                    "blackref_nd2_pattern": blackref_nd2_pattern,
                    "blackref_glob": blackref_glob,
                    "blackref_workers": str(blackref_workers),
                    "blackref_save_projections": str(blackref_save_projections),
                    "blackref_bigtiff": str(blackref_bigtiff),
                    "blackref_compression": blackref_compression,
                    "blackref_compresslevel": str(blackref_compresslevel),
                })
                if not blackref_auto_detect:
                    updates.update({
                        "blackref_manual_ch0": blackref_manual_ch0,
                        "blackref_manual_ch1": blackref_manual_ch1,
                        "blackref_manual_ch2": blackref_manual_ch2,
                    })
        else:
            updates["blackref_enabled"] = "False"

        # Z-Attenuation parameters
        if zatt_enabled:
            updates.update({
                "zatt_enabled": str(zatt_enabled),
                "zatt_channels": st.session_state.get('zatt_channels', ''),
                "zatt_use_gpu": str(zatt_use_gpu),
                "zatt_apply_gain": str(zatt_apply_gain),
                "zatt_z_model": zatt_z_model,
                "zatt_z_fit_auto": zatt_z_fit_auto,
                "zatt_z_boost_min_auto": zatt_z_boost_min_auto,
                "zatt_time_model": zatt_time_model,
                "zatt_time_window": str(zatt_time_window),
                "zatt_time_edge_trim": str(zatt_time_edge_trim),
                "zatt_time_auto_exp_margin": str(zatt_time_auto_exp_margin),
                "zatt_max_gain": str(zatt_max_gain),
                "zatt_boost_only_z": str(zatt_boost_only_z),
                "zatt_boost_only_t": str(zatt_boost_only_t),
                "zatt_target_percentile": str(zatt_target_percentile),
                "zatt_workers": str(zatt_workers),
                "zatt_z_chunk": str(zatt_z_chunk),
                "zatt_prepass_fast": str(zatt_prepass_fast),
                "zatt_xy_stride": str(zatt_xy_stride),
                "zatt_save_plots": str(zatt_save_plots),
                "zatt_save_fits": str(zatt_save_fits),
                "zatt_save_z_fits": str(zatt_save_z_fits),
            })
        else:
            updates["zatt_enabled"] = "False"

        # Denoise parameters
        if denoise_enabled:
            updates.update({
                "denoise_enabled": str(denoise_enabled),
                "denoise_input_source": denoise_input_source,
                "denoise_skip_if_exists": str(denoise_skip_if_exists),
                "denoise_method": denoise_method,
                "denoise_norm": denoise_norm,
                "denoise_p_low": str(denoise_p_low),
                "denoise_p_high": str(denoise_p_high),
                "denoise_max_workers": str(denoise_max_workers),
                "denoise_file_workers": str(denoise_file_workers),
                "denoise_batch_workers": str(denoise_batch_workers),
                "denoise_channels": denoise_channels,
                "denoise_black_offset": str(denoise_black_offset),
                "denoise_eval_mode": denoise_eval_mode,
                "cp3_python": cp3_python,
                "cp3_env_name": cp3_env_name,
            })

            if denoise_method == "Constant Rescaling":
                updates.update({
                    "const_raw_max": str(const_raw_max),
                    "const_p99": str(const_p99),
                    "const_out_min": str(const_out_min),
                    "const_out_max": str(const_out_max),
                })
        else:
            updates["denoise_enabled"] = "False"

        # CRITICAL: Force black_offset = 0 when BR enabled
        if blackref_enabled:
            updates["denoise_black_offset"] = "0"

        params = update_params_csv(params_csv_path, updates, stage_hint="preprocessing")
        st.success(" Preprocessing parameters saved!")
        st.rerun()

    # Run Denoise Button
    st.markdown("---")
    st.markdown("### Run Preprocessing")

    if st.button("▶ Run Preprocessing", key="run_preprocessing", width='stretch', type="primary"):
        # Check if we're in CSV batch mode
        input_mode = st.session_state.get('input_mode', 'Single Path')
        dataset_paths = st.session_state.get('dataset_paths', None)

        # Validate inputs based on mode
        if input_mode == "Single Path":
            raw = get_param(params, "raw", "")
            if not raw or not (is_url_path(raw) or safe_path_exists(raw)):
                st.error("Valid raw input path required. Please set it in the Load Data tab.")
                st.stop()
        elif input_mode == "CSV File of Paths":
            if dataset_paths is None or len(dataset_paths) == 0:
                st.error("No dataset paths loaded. Please upload a CSV file in the Load Data tab.")
                st.stop()
        else:
            st.error("Invalid input mode")
            st.stop()

        scene = get_param(params, "scene", "")

        # Create progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        output_container = st.container()

        try:
            # Determine preprocessing chain based on enabled flags
            blackref_enabled = get_param(params, "blackref_enabled", False)
            blackref_mode = get_param(params, "blackref_mode", "image")
            zatt_enabled = get_param(params, "zatt_enabled", False)
            denoise_enabled = get_param(params, "denoise_enabled", False)
            save_raw = get_param(params, "save_raw", False)

            # DEBUG: Log preprocessing parameters
            print("\n" + "="*80, flush=True)
            print("[DEBUG] Run Preprocessing - Parameter Values:", flush=True)
            print("="*80, flush=True)
            print(f"Input Mode: {input_mode}", flush=True)
            print("\nProcessing Parameters:", flush=True)
            print(f"  tp_range: '{get_param(params, 'tp_range', '')}'", flush=True)
            print(f"  channels_to_process: '{get_param(params, 'channels_to_process', 'all')}'", flush=True)
            print("\nPreprocessing Steps Enabled:", flush=True)
            print(f"  Save Raw: {save_raw}", flush=True)
            print(f"  Black Reference: {blackref_enabled} (mode: {blackref_mode})", flush=True)
            print(f"  Z-Attenuation: {zatt_enabled}", flush=True)
            print(f"  Denoise: {denoise_enabled}", flush=True)
            print("\nWorker Settings:", flush=True)
            print(f"  raw_workers: {get_param(params, 'raw_workers', 8)}", flush=True)
            print(f"  blackref_workers: {get_param(params, 'blackref_workers', 8)}", flush=True)
            print(f"  zatt_workers: {get_param(params, 'zatt_workers', 2)}", flush=True)
            print(f"  denoise_batch_workers: {get_param(params, 'denoise_batch_workers', 1)}", flush=True)
            print(f"  denoise_max_workers: {get_param(params, 'denoise_max_workers', 4)}", flush=True)
            print(f"  denoise_file_workers: {get_param(params, 'denoise_file_workers', 2)}", flush=True)
            print("\nSkip-If-Exists Settings:", flush=True)
            print(f"  raw_skip_if_exists: {get_param(params, 'raw_skip_if_exists', False)}", flush=True)
            print(f"  blackref_skip_if_exists: {get_param(params, 'blackref_skip_if_exists', False)}", flush=True)
            print(f"  zatt_skip_if_exists: {get_param(params, 'zatt_skip_if_exists', False)}", flush=True)
            print(f"  denoise_skip_if_exists: {get_param(params, 'denoise_skip_if_exists', False)}", flush=True)
            print("="*80 + "\n", flush=True)

            # AUTO-UPDATE params with current widget values (in case user didn't click "Save Settings")
            params["raw_skip_if_exists"] = str(st.session_state.get("raw_skip_if_exists", False))
            params["blackref_skip_if_exists"] = str(st.session_state.get("blackref_skip_if_exists", False))
            params["zatt_skip_if_exists"] = str(st.session_state.get("zatt_skip_if_exists", False))
            params["denoise_skip_if_exists"] = str(st.session_state.get("denoise_skip_if_exists", False))
            # FORCE glob to use recursive pattern to find files in scene subfolders
            params["blackref_glob"] = "**/*.tif*"
            params["debug_mode"] = str(st.session_state.get("debug_mode_preproc", False))

            print("[DEBUG] Auto-updated params with current widget values:", flush=True)
            print(f"  raw_skip_if_exists: {params.get('raw_skip_if_exists')}", flush=True)
            print(f"  blackref_skip_if_exists: {params.get('blackref_skip_if_exists')}", flush=True)
            print(f"  blackref_glob: {params.get('blackref_glob')}", flush=True)
            print(f"  debug_mode: {params.get('debug_mode')}\n", flush=True)

            # Validate: at least one step must be enabled
            if not blackref_enabled and not zatt_enabled and not denoise_enabled and not save_raw:
                st.error("No preprocessing steps enabled. Please enable at least one step:\n\n"
                        "- Black Reference / Fixed Offset Correction\n"
                        "- Z-Attenuation Correction\n"
                        "- Denoising\n"
                        "- Save Raw Image")
                st.stop()

            # Validate: attenuation requires BR step (either mode) first
            if zatt_enabled and not blackref_enabled:
                st.error(" Attenuation correction requires Black Reference / Fixed Offset Correction to be enabled first.\n\n"
                        "Reason: Fixed pattern noise (or pixel offset) must be removed before applying gain corrections.")
                st.stop()

            if input_mode == "CSV File of Paths":
                # Batch mode - process all files with dynamic naming
                from bfs2.preprocessing.crop import get_output_folder_name_with_crop
                from bfs2.preprocessing.denoise import denoise_batch_from_csv

                # Determine base folder name based on preprocessing chain
                if blackref_enabled and zatt_enabled and denoise_enabled:
                    # BR/Offset + Attenuation + Denoise
                    if blackref_mode == "offset":
                        base_folder_name = "FixedOffsetCorrected_AttenuationCorrected_Denoised"
                    else:
                        base_folder_name = "BROffsetCorrected_AttenuationCorrected_Denoised"
                elif blackref_enabled and zatt_enabled:
                    # BR/Offset + Attenuation (no denoise)
                    if blackref_mode == "offset":
                        base_folder_name = "FixedOffsetCorrected_AttenuationCorrected"
                    else:
                        base_folder_name = "BROffsetCorrected_AttenuationCorrected"
                elif blackref_enabled and denoise_enabled:
                    # BR/Offset + Denoise (no attenuation)
                    if blackref_mode == "offset":
                        base_folder_name = "FixedOffsetCorrected_Denoised"
                    else:
                        base_folder_name = "BROffsetCorrected_Denoised"
                elif blackref_enabled:
                    # BR/Offset only (no attenuation, no denoise)
                    if blackref_mode == "offset":
                        base_folder_name = "FixedOffsetCorrected"
                    else:
                        base_folder_name = "BROffsetCorrected"
                elif denoise_enabled:
                    # Denoise only (no BR, no attenuation)
                    base_folder_name = "Raw_Denoised"
                else:
                    # Save raw only
                    base_folder_name = "Raw"

                def progress_callback(current, total, filename):
                    # Thread-safe: catch NoSessionContext when called from worker threads
                    try:
                        progress_bar.progress(current / total)
                        status_text.markdown(f"**Preprocessing {current}/{total} - {Path(filename).name}...**")
                    except Exception:
                        # Worker thread - skip UI update, print to console instead
                        print(f"Progress: {current}/{total} - {Path(filename).name}", flush=True)

                def output_callback(message):
                    # Thread-safe: catch NoSessionContext when called from worker threads
                    try:
                        with output_container:
                            st.text(message)
                    except Exception:
                        # Worker thread - print to console instead
                        print(message, flush=True)

                # Run each preprocessing step conditionally with proper chaining
                total_files = len(dataset_paths[dataset_paths['selected']])
                successful_files = 0
                current_step_output_folder = None  # Track output folder from each step

                # Step 0: Save Raw (if enabled OR if subsequent steps need it)
                needs_raw = save_raw or blackref_enabled or zatt_enabled
                if needs_raw:
                    status_text.markdown("**Step 1: Extracting Raw Images...**")
                    successful_files = process_raw_extraction_batch(
                        dataset_paths, project_root, params,
                        progress_callback, output_callback
                    )
                    with output_container:
                        st.text(f"✓ Raw extraction: {successful_files}/{total_files} files")

                    from bfs2.preprocessing.crop import get_crop_suffix
                    suffix = get_crop_suffix(params)
                    current_step_output_folder = f"Raw{suffix}"

                # Step 1: Black Reference (if enabled)
                if blackref_enabled:
                    status_text.markdown("**Step 2: Black Reference / Fixed Offset Correction...**")

                    # Black reference needs local Raw TIFFs as input
                    # Modify dataset_paths temporarily to point to local TIFF directories
                    import pandas as pd
                    modified_paths = dataset_paths.copy()

                    for idx, row in modified_paths.iterrows():
                        if row['selected'] and row['valid']:
                            # Find local Raw TIFF directory
                            local_dir = find_local_tiff_dir(row['path'], project_root, "Raw", params)
                            if local_dir:
                                # Update path to point to local TIFF directory
                                modified_paths.at[idx, 'path'] = str(local_dir)
                            else:
                                if output_callback:
                                    output_callback(f"⚠ Warning: No Raw TIFFs found for {Path(row['path']).name}")

                    successful_files = process_black_reference_batch(
                        modified_paths, project_root, params,
                        progress_callback, output_callback
                    )
                    with output_container:
                        st.text(f"✓ Black reference: {successful_files}/{total_files} files")

                    # Update current output folder
                    blackref_mode = get_param(params, "blackref_mode", "image")
                    from bfs2.preprocessing.crop import get_crop_suffix
                    suffix = get_crop_suffix(params)
                    if blackref_mode == "offset":
                        current_step_output_folder = f"FixedOffsetCorrected{suffix}"
                    else:
                        current_step_output_folder = f"BROffsetCorrected{suffix}"

                # Step 2: Z-Attenuation (if enabled)
                if zatt_enabled:
                    status_text.markdown("**Step 3: Z-Attenuation Correction...**")

                    # Determine input folder (from BR or Raw)
                    if blackref_enabled:
                        blackref_mode = get_param(params, "blackref_mode", "image")
                        input_folder = "FixedOffsetCorrected" if blackref_mode == "offset" else "BROffsetCorrected"
                    else:
                        input_folder = "Raw"

                    successful_files = process_z_attenuation_batch(
                        dataset_paths, project_root, params,
                        input_base_folder=input_folder,
                        progress_callback=progress_callback,
                        output_callback=output_callback
                    )
                    with output_container:
                        st.text(f"✓ Z-attenuation: {successful_files}/{total_files} files")

                    # Update current output folder
                    from bfs2.preprocessing.crop import get_crop_suffix
                    suffix = get_crop_suffix(params)
                    current_step_output_folder = f"{input_folder}_AttenuationCorrected{suffix}"

                # Step 3: Denoise (if enabled)
                if denoise_enabled:
                    from bfs2.preprocessing.denoise import denoise_batch_from_csv

                    status_text.markdown("**Step 4: Denoising...**")

                    # Determine denoise input: use local TIFFs from previous step if available
                    import pandas as pd
                    modified_paths = dataset_paths.copy()

                    # Get denoise input source selection
                    denoise_input_source = get_param(params, "denoise_input_source", "Auto (use preprocessing chain)")

                    if output_callback:
                        output_callback(f"[DEBUG Denoise] Input source selection: '{denoise_input_source}'")
                        output_callback(f"[DEBUG Denoise] zatt_enabled={zatt_enabled}, blackref_enabled={blackref_enabled}, needs_raw={needs_raw}")
                        output_callback(f"[DEBUG Denoise] current_step_output_folder={current_step_output_folder}")

                    # Determine which folder to use as input for denoise
                    if denoise_input_source == "Auto (use preprocessing chain)":
                        # Auto mode - use preprocessing chain output
                        if zatt_enabled:
                            # Use z-attenuation output
                            denoise_input_folder = current_step_output_folder
                        elif blackref_enabled:
                            # Use black reference output
                            denoise_input_folder = current_step_output_folder
                        elif needs_raw:
                            # Use raw extraction output
                            denoise_input_folder = current_step_output_folder
                        else:
                            # No preprocessing - use original S3 URLs/paths
                            denoise_input_folder = None
                    elif denoise_input_source == "Raw (no preprocessing)":
                        # Use Raw folder or original file path
                        denoise_input_folder = "Raw"
                    elif denoise_input_source == "Fixed Offset Corrected":
                        # Use Fixed Offset Corrected folder
                        denoise_input_folder = "FixedOffsetCorrected"
                    elif denoise_input_source == "Attenuation Corrected":
                        # Use Fixed Offset + Attenuation Corrected folder
                        denoise_input_folder = "FixedOffsetCorrected_AttenuationCorrected"
                    elif denoise_input_source == "Fixed Offset + Attenuation Corrected":
                        # Use Fixed Offset + Attenuation Corrected folder
                        denoise_input_folder = "FixedOffsetCorrected_AttenuationCorrected"
                    else:
                        # Fallback to auto mode
                        denoise_input_folder = current_step_output_folder if (zatt_enabled or blackref_enabled or needs_raw) else None

                    if output_callback:
                        output_callback(f"[DEBUG Denoise] Resolved denoise_input_folder: '{denoise_input_folder}'")

                    if denoise_input_folder:
                        # Modify paths to point to local TIFF directories from previous step
                        paths_found = 0
                        paths_missing = 0

                        print(f"\n[DENOISE PATH RESOLUTION] denoise_input_folder: '{denoise_input_folder}'", flush=True)
                        print(f"[DENOISE PATH RESOLUTION] denoise_input_source: '{denoise_input_source}'", flush=True)

                        for idx, row in modified_paths.iterrows():
                            if row['selected'] and row['valid']:
                                print(f"[DENOISE PATH RESOLUTION] Processing: {Path(row['path']).name}", flush=True)
                                if output_callback:
                                    output_callback(f"[DEBUG Denoise] Looking for local TIFF dir for: {Path(row['path']).name}")
                                    output_callback(f"[DEBUG Denoise]   Base folder: {denoise_input_folder.replace(get_crop_suffix(params), '')}")

                                local_dir = find_local_tiff_dir(row['path'], project_root, denoise_input_folder.replace(get_crop_suffix(params), ""), params)

                                if local_dir:
                                    print(f"[DENOISE PATH RESOLUTION] ✓ Found: {local_dir}", flush=True)
                                    if output_callback:
                                        output_callback(f"[DEBUG Denoise]   ✓ Found local TIFF dir: {local_dir}")
                                    modified_paths.at[idx, 'path'] = str(local_dir)
                                    paths_found += 1
                                else:
                                    print("[DENOISE PATH RESOLUTION] ✗ NOT FOUND - keeping original path", flush=True)
                                    paths_missing += 1
                                    if output_callback:
                                        output_callback("[DEBUG Denoise]   ✗ No local TIFF dir found")
                                        if denoise_input_source != "Auto (use preprocessing chain)":
                                            # User manually selected a source - fail if not found
                                            output_callback(f"❌ ERROR: Selected input source '{denoise_input_source}' not found for {Path(row['path']).name}")
                                            output_callback(f"    Expected folder: {project_root / denoise_input_folder.replace(get_crop_suffix(params), '')}")
                                            output_callback("    Please ensure the selected preprocessing step has been run first.")
                                        else:
                                            output_callback(f"⚠ Warning: No preprocessed TIFFs found for {Path(row['path']).name}, will use original path")

                        print(f"[DENOISE PATH RESOLUTION] Result: {paths_found} found, {paths_missing} missing", flush=True)

                        if paths_missing > 0 and denoise_input_source != "Auto (use preprocessing chain)":
                            print("[DENOISE PATH RESOLUTION] ⛔ SKIPPING DENOISE - missing input files", flush=True)
                            if output_callback:
                                output_callback(f"\n⛔ DENOISE SKIPPED: {paths_missing} file(s) missing from '{denoise_input_source}'")
                                output_callback("   Please run the required preprocessing step first, or select 'Auto' mode.")
                            denoise_dataset = None
                        else:
                            denoise_dataset = modified_paths
                    else:
                        # Use original S3 URLs/paths
                        if output_callback:
                            output_callback("[DEBUG Denoise] No denoise_input_folder specified, using original S3 URLs/paths")
                        denoise_dataset = dataset_paths

                    # Only proceed if we have valid dataset paths
                    if denoise_dataset is not None:
                        # Determine base folder name for denoise output
                        output_folder_name = get_output_folder_name_with_crop(base_folder_name, params)

                        if output_callback:
                            output_callback("[DEBUG Denoise] Final dataset paths being sent to denoise:")
                            for _idx, row in denoise_dataset.iterrows():
                                if row['selected'] and row['valid']:
                                    output_callback(f"[DEBUG Denoise]   - {row['path']}")
                            output_callback(f"\n📁 DENOISE OUTPUT DIRECTORY: {project_root / output_folder_name}")
                            output_callback(f"📋 Output folder name: {output_folder_name}")
                            output_callback(f"🎯 Channel filter from params: {params.get('denoise_channels', 'NOT SET - will default to channels_to_process')}")
                            output_callback(f"🎯 channels_to_process from params: {params.get('channels_to_process', 'NOT SET')}\n")

                        batch_logger = denoise_batch_from_csv(
                            dataset_paths=denoise_dataset,
                            output_base_dir=project_root / output_folder_name,
                            params=params,
                            scene_sel=scene,
                            cp3_python=get_param(params, "cp3_python", None),
                            cp3_env_name=get_param(params, "cp3_env_name", "cellpose3"),
                            progress_callback=progress_callback,
                            output_callback=output_callback,
                            output_folder_name=output_folder_name,
                        )

                        # Check if任何 files were created
                        denoise_output_dir = project_root / output_folder_name
                        if denoise_output_dir.exists():
                            all_files = list(denoise_output_dir.rglob("*.tif*"))
                            if output_callback:
                                output_callback(f"\n🔍 Post-denoise check: Found {len(all_files)} TIFF files in output directory")
                                if all_files:
                                    output_callback("📁 Sample files:")
                                    for f in all_files[:5]:  # Show first 5 files
                                        output_callback(f"   - {f.relative_to(denoise_output_dir)}")
                                else:
                                    output_callback(f"⚠️ WARNING: No TIFF files found in {denoise_output_dir}")
                                    output_callback("   Check if subprocess completed successfully")
                    else:
                        # Denoise was skipped due to missing input files
                        if output_callback:
                            output_callback("\n⏭️ Denoise step skipped - required preprocessing not found")
                        batch_logger = None

                    with output_container:
                        if batch_logger:
                            st.text(f"✓ Denoise: {batch_logger.successful}/{total_files} files")
                        else:
                            st.text("⏭️ Denoise: skipped (missing input)")

                    # Show batch summary
                    if batch_logger:
                        st.code(batch_logger.get_summary())

                    # Offer log download
                    if batch_logger and batch_logger.log_file.exists():
                        with open(batch_logger.log_file) as f:
                            log_data = f.read()
                        st.download_button(
                            label="Download Batch Processing Log",
                            data=log_data,
                            file_name=batch_logger.log_file.name,
                            mime="text/csv"
                        )

                progress_bar.progress(1.0)
                status_text.markdown("**Batch Preprocessing Complete!**")
                st.success(f"Processed {successful_files} files successfully")

            else:
                # Single path mode - check if we have a dataset from Load Data tab
                # If dataset_paths exists (from directory scan), use batch processing
                if dataset_paths is not None and len(dataset_paths) > 0:
                    # Use batch processing with conditional step execution
                    from bfs2.preprocessing.crop import get_output_folder_name_with_crop

                    def progress_callback(current, total, filename):
                        try:
                            progress_bar.progress(current / total)
                            status_text.markdown(f"**Preprocessing {current}/{total} - {Path(filename).name}...**")
                        except Exception:
                            # Silently ignore Streamlit threading errors when using parallel workers
                            pass

                    def output_callback(message):
                        try:
                            with output_container:
                                st.text(message)
                        except Exception:
                            # Silently ignore Streamlit threading errors when using parallel workers
                            pass

                    st.info(f"Processing {len(dataset_paths[dataset_paths['selected']])} selected file(s) from Load Data")

                    # Count enabled steps
                    total_steps = sum([save_raw, blackref_enabled, zatt_enabled, denoise_enabled])
                    current_step = 0
                    successful_files = 0

                    # Step 0: Save Raw (if enabled)
                    if save_raw:
                        current_step += 1
                        status_text.markdown(f"**Step {current_step}/{total_steps}: Extracting Raw Images...**")
                        with output_container:
                            st.text(f"[Step {current_step}/{total_steps}] Extracting raw images to TIFF Z-stacks...")

                        successful_files = process_raw_extraction_batch(
                            dataset_paths, project_root, params,
                            progress_callback, output_callback
                        )

                        with output_container:
                            st.text(f"✓ Raw extraction complete: {successful_files} files processed")

                    # Step 1: Black Reference (if enabled)
                    if blackref_enabled:
                        current_step += 1
                        status_text.markdown(f"**Step {current_step}/{total_steps}: Black Reference / Fixed Offset Correction...**")
                        with output_container:
                            st.text(f"[Step {current_step}/{total_steps}] Applying {'fixed offset' if blackref_mode == 'offset' else 'black reference'} correction...")

                        # Black reference needs local Raw TIFFs as input
                        # Modify dataset_paths temporarily to point to local TIFF directories
                        import pandas as pd
                        modified_paths = dataset_paths.copy()

                        for idx, row in modified_paths.iterrows():
                            if row['selected'] and row['valid']:
                                # Find local Raw TIFF directory
                                local_dir = find_local_tiff_dir(row['path'], project_root, "Raw", params)
                                if local_dir:
                                    # Update path to point to local TIFF directory
                                    modified_paths.at[idx, 'path'] = str(local_dir)
                                else:
                                    if output_callback:
                                        output_callback(f"⚠ Warning: No Raw TIFFs found for {Path(row['path']).name}")

                        successful_files = process_black_reference_batch(
                            modified_paths, project_root, params,
                            progress_callback, output_callback
                        )

                        with output_container:
                            st.text(f"✓ Black reference correction complete: {successful_files} files processed")

                    # Step 2: Z-Attenuation (if enabled)
                    if zatt_enabled:
                        current_step += 1
                        status_text.markdown(f"**Step {current_step}/{total_steps}: Z-Attenuation Correction...**")
                        with output_container:
                            st.warning("⚠ Z-Attenuation batch processing not yet implemented")

                    # Step 3: Denoise (if enabled)
                    if denoise_enabled:
                        current_step += 1
                        status_text.markdown(f"**Step {current_step}/{total_steps}: Denoising...**")

                        from bfs2.preprocessing.denoise import denoise_batch_from_csv

                        # Determine output folder name based on preprocessing chain
                        if blackref_enabled and zatt_enabled:
                            if blackref_mode == "offset":
                                base_folder_name = "FixedOffsetCorrected_AttenuationCorrected_Denoised"
                            else:
                                base_folder_name = "BROffsetCorrected_AttenuationCorrected_Denoised"
                        elif blackref_enabled:
                            if blackref_mode == "offset":
                                base_folder_name = "FixedOffsetCorrected_Denoised"
                            else:
                                base_folder_name = "BROffsetCorrected_Denoised"
                        else:
                            base_folder_name = "Raw_Denoised"

                        output_folder_name = get_output_folder_name_with_crop(base_folder_name, params)

                        batch_logger = denoise_batch_from_csv(
                            dataset_paths=dataset_paths,
                            output_base_dir=project_root / output_folder_name,
                            params=params,
                            scene_sel=scene,
                            cp3_python=get_param(params, "cp3_python", None),
                            cp3_env_name=get_param(params, "cp3_env_name", "cellpose3"),
                            progress_callback=progress_callback,
                            output_callback=output_callback,
                            output_folder_name=output_folder_name,
                        )

                        with output_container:
                            st.text(f"✓ Denoising complete: {batch_logger.successful} files processed")

                    progress_bar.progress(1.0)
                    status_text.markdown("**Batch Preprocessing Complete!**")

                    if denoise_enabled:
                        st.success(f"Processed {batch_logger.successful} files successfully")
                        # Show batch summary
                        st.code(batch_logger.get_summary())
                        # Offer log download
                        if batch_logger.log_file.exists():
                            with open(batch_logger.log_file) as f:
                                log_data = f.read()
                            st.download_button(
                                label="Download Batch Processing Log",
                                data=log_data,
                                file_name=batch_logger.log_file.name,
                                mime="text/csv"
                            )
                    else:
                        st.success(f"Processed {successful_files} files successfully")

                else:
                    # True single file mode (no dataset_paths) - chain preprocessing steps
                    from bfs2.preprocessing.crop import get_output_folder_name_with_crop

                    raw = get_param(params, "raw", "")
                    current_dir = raw  # Start with raw input

                    # Count steps for progress tracking
                    total_steps = 0
                    if save_raw:
                        total_steps += 1
                    if blackref_enabled:
                        total_steps += 1
                    if zatt_enabled:
                        total_steps += 1
                    if denoise_enabled:
                        total_steps += 1

                    current_step = 0

                    # Stage 0: Save Raw (if enabled)
                    if save_raw:
                        current_step += 1
                        progress_bar.progress(current_step / total_steps)
                        status_text.markdown(f"**Step {current_step}/{total_steps}: Extracting Raw Images...**")
                        raw_dir = run_raw_extraction(raw, project_root, params)
                        with output_container:
                            st.text(f"✓ Completed: {raw_dir}")

                    # Stage 1: Black Reference / Fixed Offset (if enabled)
                    if blackref_enabled:
                        current_step += 1
                        progress_bar.progress(current_step / total_steps)
                        status_text.markdown(f"**Step {current_step}/{total_steps}: Black Reference / Fixed Offset Correction...**")
                        current_dir = run_black_reference(current_dir, project_root, params)
                        with output_container:
                            st.text(f"✓ Completed: {current_dir}")

                    # Stage 2: Z-Attenuation (if enabled)
                    if zatt_enabled:
                        current_step += 1
                        progress_bar.progress(current_step / total_steps)
                        status_text.markdown(f"**Step {current_step}/{total_steps}: Z-Attenuation Correction...**")
                        current_dir = run_z_attenuation(current_dir, project_root, params)
                        with output_container:
                            st.text(f"✓ Completed: {current_dir}")

                    # Stage 3: Denoise (if enabled)
                    if denoise_enabled:
                        current_step += 1
                        progress_bar.progress(current_step / total_steps)
                        status_text.markdown(f"**Step {current_step}/{total_steps}: Denoising...**")

                        # Determine output folder name based on preprocessing chain
                        if blackref_enabled and zatt_enabled:
                            if blackref_mode == "offset":
                                base_folder_name = "FixedOffsetCorrected_AttenuationCorrected_Denoised"
                            else:
                                base_folder_name = "BROffsetCorrected_AttenuationCorrected_Denoised"
                        elif blackref_enabled:
                            if blackref_mode == "offset":
                                base_folder_name = "FixedOffsetCorrected_Denoised"
                            else:
                                base_folder_name = "BROffsetCorrected_Denoised"
                        else:
                            base_folder_name = "Raw_Denoised"

                        output_folder_name = get_output_folder_name_with_crop(base_folder_name, params)

                        denoise_output = run_denoise_cp3(
                            str(current_dir),
                            project_root,
                            params,
                            scene,
                            output_folder_name=output_folder_name
                        )

                        with output_container:
                            st.text(f"✓ Completed: {denoise_output}")
                        current_dir = denoise_output

                    progress_bar.progress(1.0)
                    status_text.markdown("**Preprocessing Complete!**")
                    st.success(f"Final output: {current_dir}")

        except Exception as e:
            st.error(f"Preprocessing failed: {e}")
            import traceback
            st.code(traceback.format_exc())

# ==================== TAB: SEGMENT ====================

with tabs[2]:
    st.subheader("Segment (Cellpose 4)")

    # Debug mode toggle
    debug_mode_segment = st.checkbox(
        "🐛 Debug Mode (Verbose Console Logging)",
        value=get_param(params, "debug_mode", False),
        key="debug_mode_segment",
        help="Enable verbose debug output to console for troubleshooting"
    )

    # Skip if exists checkbox
    seg_skip_if_exists = st.checkbox(
        "Skip Segmentation if Output Already Exists ",
        value=get_param(params, "seg_skip_if_exists", False),
        key="seg_skip_if_exists",
        help="Skip processing files that already have segmentation output"
    )

    # ========== INPUT SELECTION & PREPROCESSING ==========
    st.markdown("**Input Selection**")
    st.caption("Select which preprocessed images to use for segmentation (for ablation testing)")

    seg_input_source_options = [
        "Raw (no preprocessing)",
        "Raw Denoised",
        "Fixed Offset Corrected",
        "Fixed Offset Corrected Denoised",
        "Fixed Offset + Attenuation Corrected",
        "Fixed Offset + Attenuation + Denoised",
        "Black Ref Subtracted",
        "Black Ref Subtracted Denoised",
        "Black Ref + Attenuation Corrected",
        "Black Ref + Attenuation + Denoised"
    ]
    saved_input_source = get_param(params, "seg_input_source", "Raw Denoised")
    seg_input_source_index = seg_input_source_options.index(saved_input_source) if saved_input_source in seg_input_source_options else 1

    seg_input_source = st.selectbox(
        "Segmentation Input Source",
        options=seg_input_source_options,
        index=seg_input_source_index,
        key="seg_input_source",
        help="Select which preprocessed images to use for segmentation"
    )

    # NEW: Crop checkbox
    seg_use_cropped = st.checkbox(
        "Use Cropped Volumes (if available)",
        value=get_param(params, "seg_use_cropped", False),
        key="seg_use_cropped",
        help="Use *_Crop folders instead of full FOV. Only available if crop was enabled in Load Data tab."
    )

    # Show info about selected source
    input_hints = {
        "Raw (no preprocessing)": "Uses Raw/ directory (no preprocessing applied)",
        "Raw Denoised": "Uses Raw_Denoised/ directory (denoising only)",
        "Fixed Offset Corrected": "Uses FixedOffsetCorrected/ directory (fixed offset subtraction only)",
        "Fixed Offset Corrected Denoised": "Uses FixedOffsetCorrected_Denoised/ directory (fixed offset + denoise)",
        "Fixed Offset + Attenuation Corrected": "Uses FixedOffsetCorrected_AttenuationCorrected/ directory (fixed offset + attenuation)",
        "Fixed Offset + Attenuation + Denoised": "Uses FixedOffsetCorrected_AttenuationCorrected_Denoised/ directory (full chain with fixed offset)",
        "Black Ref Subtracted": "Uses BROffsetCorrected/ directory (BR subtraction only)",
        "Black Ref Subtracted Denoised": "Uses BROffsetCorrected_Denoised/ directory (BR + denoise)",
        "Black Ref + Attenuation Corrected": "Uses BROffsetCorrected_AttenuationCorrected/ directory (BR + attenuation)",
        "Black Ref + Attenuation + Denoised": "Uses BROffsetCorrected_AttenuationCorrected_Denoised/ directory (full chain with BR)"
    }
    hint = input_hints[seg_input_source]
    if seg_use_cropped:
        hint += " (CROPPED)"
    st.caption(f" {hint}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Model Paths & Settings**")

        seg_model_nuc = st.text_input(
            "Nuclei Model Path",
            value=get_param(params, "seg_model_nuc", ""),
            key="seg_model_nuc"
        )

        seg_model_cyto = st.text_input(
            "Cytoplasm Model Path",
            value=get_param(params, "seg_model_cyto", ""),
            key="seg_model_cyto"
        )

        seg_method = st.selectbox(
            "Segmentation Method",
            options=["2d_stitched", "3d_flows", "both"],
            index=["2d_stitched", "3d_flows", "both"].index(get_param(params, "seg_method", "2d_stitched")),
            key="seg_method"
        )

        st.markdown("**Cellpose Parameters**")

        seg_flow_threshold = st.number_input(
            "Flow Threshold",
            value=float(get_param(params, "seg_flow_threshold", "0.4")),
            min_value=0.0,
            max_value=5.0,
            step=0.1,
            format="%.2f",
            key="seg_flow_threshold",
            help="Flow error threshold for mask creation (default: 0.4 for 3D, 0.0 for 2D)"
        )

        seg_cellprob_threshold = st.number_input(
            "Cell Probability Threshold",
            value=float(get_param(params, "seg_cellprob_threshold", "0.0")),
            min_value=-6.0,
            max_value=6.0,
            step=0.1,
            format="%.2f",
            key="seg_cellprob_threshold",
            help="Cell probability threshold (default: 0.0 for single-channel, use -1.0 for multichannel)"
        )

        seg_flow3d_smooth = st.number_input(
            "Flow 3D Smooth",
            value=float(get_param(params, "seg_flow3d_smooth", "2.0")),
            min_value=0.0,
            max_value=10.0,
            step=0.5,
            format="%.1f",
            key="seg_flow3d_smooth",
            help="3D flow smoothing factor (default: 2.0 for 3D flows, 1.5 for 2D stitched)"
        )

        seg_min_size = st.number_input(
            "Min Object Size (voxels)",
            value=int(get_param(params, "seg_min_size", "1000")),
            min_value=0,
            step=100,
            key="seg_min_size",
            help="Minimum object size in voxels (default: 1000 for 3D flows, 50 for 2D stitched)"
        )

        seg_anisotropy = st.number_input(
            "Anisotropy Ratio (Z/XY)",
            value=float(get_param(params, "anisotropy_ratio", None) or 0.0),
            min_value=0.0,
            step=0.1,
            format="%.3f",
            key="seg_anisotropy",
            help="Z/XY voxel size ratio - auto-populated from raw file metadata in Load Data step"
        )

        st.markdown("---")

        seg_workers = st.number_input(
            "Workers",
            value=int(get_param(params, "seg_workers", 1)),
            min_value=1,
            key="seg_workers",
            help="Workers for within-file processing"
        )

        seg_batch_workers = st.number_input(
            "Batch Workers",
            value=int(get_param(params, "seg_batch_workers", 1)),
            min_value=1,
            max_value=16,
            key="seg_batch_workers",
            help="Number of files to process in parallel (batch mode only)"
        )

        seg_batch_size = st.number_input(
            "Batch Size",
            value=int(get_param(params, "seg_batch_size", "32")),
            min_value=1,
            max_value=128,
            step=8,
            key="seg_batch_size",
            help="Batch size for cellpose processing (default: 32 for 3D flows, 8 for 2D stitched)"
        )

        seg_downsample = st.number_input(
            "Downsample Factor",
            value=int(get_param(params, "seg_downsample", 2)),
            min_value=1,
            key="seg_downsample"
        )

    with col2:
        st.markdown("**Segmentation Modes**")
        seg_run_nuclei = st.checkbox(
            "Run nuclei segmentation",
            value=get_param(params, "seg_run_nuclei", True),
            key="seg_run_nuclei"
        )

        seg_run_cyto = st.checkbox(
            "Run cytoplasm segmentation",
            value=get_param(params, "seg_run_cyto", True),
            key="seg_run_cyto"
        )

        seg_filter_cyto_by_nuclei = st.checkbox(
            "Filter cytoplasm by nuclei",
            value=get_param(params, "seg_filter_cyto_by_nuclei", True),
            key="seg_filter_cyto_by_nuclei"
        )

        st.markdown("**Detection Features**")
        seg_roi_enable = st.checkbox(
            "ROI Detection",
            value=get_param(params, "seg_roi_enable", True),
            key="seg_roi_enable"
        )

        seg_gpu_roi = st.checkbox(
            "GPU ROI Detection",
            value=get_param(params, "seg_gpu_roi", True),
            key="seg_gpu_roi"
        )

        seg_enable_merged = st.checkbox(
            "Merged Nuclei Detection",
            value=get_param(params, "seg_enable_merged", False),
            key="seg_enable_merged"
        )

        seg_obj_filtering = st.checkbox(
            "Object Filtering",
            value=get_param(params, "seg_obj_filtering", True),
            key="seg_obj_filtering"
        )

    # ROI Detection Configuration
    with st.expander("ROI Detection Configuration"):
        st.markdown("**ROI Detection Parameters**")
        roi_cols = st.columns(4)
        with roi_cols[0]:
            st.number_input("ROI Timeout (s)", value=int(get_param(params, "seg_roi_timeout", 15)), min_value=1, key="seg_roi_timeout")
            st.number_input("ROI Min Size", value=int(get_param(params, "seg_roi_min_size", 5000)), min_value=1, key="seg_roi_min_size")
            st.number_input("ROI Percentile Value", value=float(get_param(params, "seg_roi_percentile_value", 95.0)), min_value=0.0, max_value=100.0, key="seg_roi_percentile_value")
        with roi_cols[1]:
            roi_threshold_options = ["robust", "otsu", "percentile", "manual"]
            saved_roi_method = get_param(params, "seg_roi_threshold_method", "robust")
            roi_method_index = roi_threshold_options.index(saved_roi_method) if saved_roi_method in roi_threshold_options else 0
            st.selectbox("ROI Threshold Method", roi_threshold_options, index=roi_method_index, key="seg_roi_threshold_method", help="'robust' recommended for sparse foreground (<10% nucleus volume)")
            st.text_input("ROI Padding (z,y,x)", value=get_param(params, "seg_roi_padding", "1,10,10"), key="seg_roi_padding")
            st.checkbox("Skip First Slice", value=get_param(params, "seg_roi_skip_first", True), key="seg_roi_skip_first")
        with roi_cols[2]:
            st.number_input("Top Z Include Margin", value=int(get_param(params, "seg_roi_top_z_include_margin", 2)), min_value=0, key="seg_roi_top_z_include_margin")
            st.checkbox("Save ROI Visualization", value=get_param(params, "seg_save_roi_visualization", True), key="seg_save_roi_visualization")
            st.checkbox("Save ROI Binary Mask", value=get_param(params, "seg_save_roi_binary_mask", True), key="seg_save_roi_binary_mask")
        with roi_cols[3]:
            st.number_input("ROI Viz Every N", value=int(get_param(params, "seg_roi_viz_every_n", 1)), min_value=1, key="seg_roi_viz_every_n")
            st.checkbox("Skip ROI If Slow", value=get_param(params, "seg_skip_roi_if_slow", False), key="seg_skip_roi_if_slow")

    # Multi-ROI Configuration
    with st.expander("Multi-ROI (Multi-Colony) Configuration"):
        st.markdown("**Multi-Colony Detection**")
        multi_cols = st.columns(4)
        with multi_cols[0]:
            st.checkbox("Enable Multi-ROI", value=get_param(params, "seg_multi_roi_enable", True), key="seg_multi_roi_enable")
        with multi_cols[1]:
            st.number_input("Max Components", value=int(get_param(params, "seg_multi_roi_max_components", 6)), min_value=1, key="seg_multi_roi_max_components")
        with multi_cols[2]:
            st.number_input("Min Gap Voxels", value=int(get_param(params, "seg_multi_roi_min_gap_vox", 0)), min_value=0, key="seg_multi_roi_min_gap_vox")
        with multi_cols[3]:
            st.number_input("Open Radius", value=int(get_param(params, "seg_multi_roi_open_radius", 1)), min_value=0, key="seg_multi_roi_open_radius")

    # ROI Temporal Smoothing
    with st.expander("ROI Temporal Smoothing"):
        st.markdown("**Temporal Smoothing for ROI Stability**")
        temp_cols = st.columns(2)
        with temp_cols[0]:
            st.checkbox("ROI Temporal Smoothing", value=get_param(params, "seg_roi_temporal_smoothing", True), key="seg_roi_temporal_smoothing")
        with temp_cols[1]:
            st.number_input("Smoothing Window", value=int(get_param(params, "seg_roi_smoothing_window", 5)), min_value=1, key="seg_roi_smoothing_window")

    # Contrast Stretch for 2D Stitched
    with st.expander("Contrast Stretch - 2D Stitched Method"):
        st.markdown("**Preprocessing for 2D Stitched Segmentation**")

        # Stretch method selection
        saved_stretch_method = get_param(params, "seg_stitch_stretch_method", "Percentile Stretch")
        stretch_method_index = 0 if saved_stretch_method == "Percentile Stretch" else 1
        st.radio(
            "Contrast Stretch Method",
            options=["Percentile Stretch", "Min/Max Stretch"],
            index=stretch_method_index,
            key="seg_stitch_stretch_method",
            horizontal=True
        )

        stitch_cols = st.columns(3)

        # Column 1: Stretch-specific controls
        with stitch_cols[0]:
            if st.session_state.get("seg_stitch_stretch_method", "Percentile Stretch") == "Percentile Stretch":
                st.checkbox("Enable Percentile Stretch", value=get_param(params, "seg_stitch_enable_percentile_stretch", True), key="seg_stitch_enable_percentile_stretch")
                st.number_input("Percentile Low", value=float(get_param(params, "seg_stitch_percentile_low", 1.0)), min_value=0.0, max_value=100.0, key="seg_stitch_percentile_low")
                st.number_input("Percentile High", value=float(get_param(params, "seg_stitch_percentile_high", 90.0)), min_value=0.0, max_value=100.0, key="seg_stitch_percentile_high")
                st.checkbox("Auto Noise Floor", value=get_param(params, "seg_stitch_noise_floor_enable", False), key="seg_stitch_noise_floor_enable", help="Clamp low percentile to auto-detected background noise floor (median + scale*MAD)")
                if st.session_state.get("seg_stitch_noise_floor_enable", False):
                    st.number_input("Noise Floor Scale", value=float(get_param(params, "seg_stitch_noise_floor_scale", 2.0)), min_value=1.0, max_value=5.0, step=0.5, key="seg_stitch_noise_floor_scale", help="noise_floor = scale × background_median (2.0 = 2x median)")
                    st.number_input("Noise Floor Minimum", value=float(get_param(params, "seg_stitch_noise_floor_min", 0)), min_value=0.0, max_value=65535.0, step=100.0, key="seg_stitch_noise_floor_min", help="Hard minimum for noise floor (0 = disabled). Use ~1000-1300 for denoised data.")
            else:
                st.checkbox("Use Automatic Min/Max", value=get_param(params, "seg_stitch_minmax_auto", True), key="seg_stitch_minmax_auto")
                if not st.session_state.get("seg_stitch_minmax_auto", True):
                    st.number_input("Fixed Min Value", value=int(get_param(params, "seg_stitch_minmax_min", 0)), min_value=0, key="seg_stitch_minmax_min")
                    st.number_input("Fixed Max Value", value=int(get_param(params, "seg_stitch_minmax_max", 65535)), min_value=0, key="seg_stitch_minmax_max")

        # Column 2: Common controls
        with stitch_cols[1]:
            st.checkbox("Norm 3D", value=get_param(params, "seg_stitch_norm3d", True), key="seg_stitch_norm3d")
            st.checkbox("Invert", value=get_param(params, "seg_stitch_invert", False), key="seg_stitch_invert")
            st.number_input("Smooth Radius", value=int(get_param(params, "seg_stitch_smooth_radius", 0)), min_value=0, key="seg_stitch_smooth_radius")

        # Column 3: Advanced controls
        with stitch_cols[2]:
            st.number_input("Sharpen Radius", value=int(get_param(params, "seg_stitch_sharpen_radius", 0)), min_value=0, key="seg_stitch_sharpen_radius")
            st.number_input("Tile Norm Blocksize", value=int(get_param(params, "seg_stitch_tile_norm_blocksize", 0)), min_value=0, key="seg_stitch_tile_norm_blocksize")
            st.number_input("Tile Norm Smooth 3D", value=int(get_param(params, "seg_stitch_tile_norm_smooth3d", 0)), min_value=0, key="seg_stitch_tile_norm_smooth3d")

    # Contrast Stretch for 3D Flows
    with st.expander("Contrast Stretch - 3D Flows Method"):
        st.markdown("**Preprocessing for 3D Flows Segmentation**")

        # Stretch method selection
        saved_flow_stretch_method = get_param(params, "seg_flow_stretch_method", "Percentile Stretch")
        flow_stretch_method_index = 0 if saved_flow_stretch_method == "Percentile Stretch" else 1
        st.radio(
            "Contrast Stretch Method",
            options=["Percentile Stretch", "Min/Max Stretch"],
            index=flow_stretch_method_index,
            key="seg_flow_stretch_method",
            horizontal=True
        )

        flow_cols = st.columns(3)

        # Column 1: Stretch-specific controls
        with flow_cols[0]:
            if st.session_state.get("seg_flow_stretch_method", "Percentile Stretch") == "Percentile Stretch":
                st.checkbox("Enable Percentile Stretch", value=get_param(params, "seg_flow_enable_percentile_stretch", True), key="seg_flow_enable_percentile_stretch")
                st.number_input("Percentile Low", value=float(get_param(params, "seg_flow_percentile_low", 1.0)), min_value=0.0, max_value=100.0, key="seg_flow_percentile_low")
                st.number_input("Percentile High", value=float(get_param(params, "seg_flow_percentile_high", 90.0)), min_value=0.0, max_value=100.0, key="seg_flow_percentile_high")
                st.checkbox("Auto Noise Floor", value=get_param(params, "seg_flow_noise_floor_enable", False), key="seg_flow_noise_floor_enable", help="Clamp low percentile to auto-detected background noise floor (median + scale*MAD)")
                if st.session_state.get("seg_flow_noise_floor_enable", False):
                    st.number_input("Noise Floor Scale", value=float(get_param(params, "seg_flow_noise_floor_scale", 2.0)), min_value=1.0, max_value=5.0, step=0.5, key="seg_flow_noise_floor_scale", help="noise_floor = scale × background_median (2.0 = 2x median)")
                    st.number_input("Noise Floor Minimum", value=float(get_param(params, "seg_flow_noise_floor_min", 0)), min_value=0.0, max_value=65535.0, step=100.0, key="seg_flow_noise_floor_min", help="Hard minimum for noise floor (0 = disabled). Use ~1000-1300 for denoised data.")
            else:
                st.checkbox("Use Automatic Min/Max", value=get_param(params, "seg_flow_minmax_auto", True), key="seg_flow_minmax_auto")
                if not st.session_state.get("seg_flow_minmax_auto", True):
                    st.number_input("Fixed Min Value", value=int(get_param(params, "seg_flow_minmax_min", 0)), min_value=0, key="seg_flow_minmax_min")
                    st.number_input("Fixed Max Value", value=int(get_param(params, "seg_flow_minmax_max", 65535)), min_value=0, key="seg_flow_minmax_max")

        # Column 2: Common controls
        with flow_cols[1]:
            st.checkbox("Norm 3D", value=get_param(params, "seg_flow_norm3d", True), key="seg_flow_norm3d")
            st.checkbox("Invert", value=get_param(params, "seg_flow_invert", False), key="seg_flow_invert")
            st.number_input("Smooth Radius", value=int(get_param(params, "seg_flow_smooth_radius", 0)), min_value=0, key="seg_flow_smooth_radius")

        # Column 3: Advanced controls
        with flow_cols[2]:
            st.number_input("Sharpen Radius", value=int(get_param(params, "seg_flow_sharpen_radius", 0)), min_value=0, key="seg_flow_sharpen_radius")
            st.number_input("Tile Norm Blocksize", value=int(get_param(params, "seg_flow_tile_norm_blocksize", 0)), min_value=0, key="seg_flow_tile_norm_blocksize")
            st.number_input("Tile Norm Smooth 3D", value=int(get_param(params, "seg_flow_tile_norm_smooth3d", 0)), min_value=0, key="seg_flow_tile_norm_smooth3d")

    # Merged Nuclei Detection
    with st.expander("Merged Nuclei Detection"):
        st.markdown("**Detection and Re-segmentation of Merged Nuclei**")
        merge_cols = st.columns(3)
        with merge_cols[0]:
            st.number_input("Volume Threshold", value=float(get_param(params, "seg_merged_volume_threshold", 2.0)), min_value=0.1, key="seg_merged_volume_threshold")
            st.number_input("Z Peak Threshold", value=int(get_param(params, "seg_merged_z_peak_threshold", 2)), min_value=1, key="seg_merged_z_peak_threshold")
            st.number_input("Score Threshold", value=float(get_param(params, "seg_merged_score_threshold", 0.4)), min_value=0.0, max_value=1.0, key="seg_merged_score_threshold")
            st.number_input("Smoothing Sigma", value=float(get_param(params, "seg_merged_smoothing_sigma", 1.0)), min_value=0.0, key="seg_merged_smoothing_sigma")
        with merge_cols[1]:
            st.number_input("Peak Height Ratio", value=float(get_param(params, "seg_merged_peak_height_ratio", 0.15)), min_value=0.0, max_value=1.0, key="seg_merged_peak_height_ratio")
            st.number_input("Peak Prominence Ratio", value=float(get_param(params, "seg_merged_peak_prominence_ratio", 0.1)), min_value=0.0, max_value=1.0, key="seg_merged_peak_prominence_ratio")
            st.number_input("Peak Distance", value=int(get_param(params, "seg_merged_peak_distance", 4)), min_value=1, key="seg_merged_peak_distance")
            st.text_input("Merged Padding (z,y,x)", value=get_param(params, "seg_merged_padding", "1,1,1"), key="seg_merged_padding")
        with merge_cols[2]:
            st.number_input("Min Overlap Ratio", value=float(get_param(params, "seg_merged_min_overlap_ratio", 0.5)), min_value=0.0, max_value=1.0, key="seg_merged_min_overlap_ratio")
            st.checkbox("Save Merged Analysis", value=get_param(params, "seg_save_merged_analysis", True), key="seg_save_merged_analysis")
            st.checkbox("Save Merged Crops", value=get_param(params, "seg_save_merged_crops", True), key="seg_save_merged_crops")
            st.number_input("Reseg Batch Size", value=int(get_param(params, "seg_reseg_batch_size", 16)), min_value=1, key="seg_reseg_batch_size")

    # Merged Nuclei Preprocessing
    with st.expander("Merged Nuclei Crop Preprocessing"):
        st.markdown("**Preprocessing for Merged Nuclei Crops Before Re-segmentation**")
        crop_cols = st.columns(3)
        with crop_cols[0]:
            st.checkbox("Enable Crop Preprocessing", value=get_param(params, "seg_enable_crop_preprocessing", True), key="seg_enable_crop_preprocessing")
            st.checkbox("Crop Normalize", value=get_param(params, "seg_crop_normalize", True), key="seg_crop_normalize")
            st.checkbox("Crop Norm 3D", value=get_param(params, "seg_crop_norm3d", True), key="seg_crop_norm3d")
        with crop_cols[1]:
            st.checkbox("Crop Invert", value=get_param(params, "seg_crop_invert", False), key="seg_crop_invert")
            st.number_input("Crop Percentile Low", value=float(get_param(params, "seg_crop_percentile_low", 1.0)), min_value=0.0, max_value=100.0, key="seg_crop_percentile_low")
            st.number_input("Crop Percentile High", value=float(get_param(params, "seg_crop_percentile_high", 90.0)), min_value=0.0, max_value=100.0, key="seg_crop_percentile_high")
        with crop_cols[2]:
            st.number_input("Crop Sharpen Radius", value=int(get_param(params, "seg_crop_sharpen_radius", 0)), min_value=0, key="seg_crop_sharpen_radius")
            st.number_input("Crop Smooth Radius", value=int(get_param(params, "seg_crop_smooth_radius", 0)), min_value=0, key="seg_crop_smooth_radius")
            st.number_input("Crop Tile Norm Blocksize", value=int(get_param(params, "seg_crop_tile_norm_blocksize", 0)), min_value=0, key="seg_crop_tile_norm_blocksize")
            st.number_input("Crop Tile Norm Smooth 3D", value=int(get_param(params, "seg_crop_tile_norm_smooth3d", 0)), min_value=0, key="seg_crop_tile_norm_smooth3d")

    # Object Filtering
    with st.expander("Object Filtering"):
        st.markdown("**Post-Segmentation Object Filtering**")
        filter_cols = st.columns(4)
        with filter_cols[0]:
            st.number_input("Min Z Slices", value=int(get_param(params, "seg_min_z_slices", 4)), min_value=1, key="seg_min_z_slices")
        with filter_cols[1]:
            st.number_input("Min Object Volume", value=int(get_param(params, "seg_min_object_volume", 5000)), min_value=1, key="seg_min_object_volume")
        with filter_cols[2]:
            st.checkbox("Use GPU Filtering", value=get_param(params, "seg_use_gpu_filtering", True), key="seg_use_gpu_filtering")

    # Performance Optimization
    with st.expander("Performance Optimization"):
        st.markdown("**Performance and I/O Settings**")
        perf_cols = st.columns(3)
        with perf_cols[0]:
            resize_options = ["nearest", "bilinear", "bicubic"]
            saved_resize = get_param(params, "seg_resize_method", "nearest")
            resize_index = resize_options.index(saved_resize) if saved_resize in resize_options else 0
            st.selectbox("Resize Method", resize_options, index=resize_index, key="seg_resize_method")
            st.checkbox("Save Individual Slices", value=get_param(params, "seg_save_individual_slices", False), key="seg_save_individual_slices")
        with perf_cols[1]:
            st.checkbox("Save 3D Masks", value=get_param(params, "seg_save_3d_masks", True), key="seg_save_3d_masks")
            st.checkbox("Async Write", value=get_param(params, "seg_write_async", True), key="seg_write_async")
        with perf_cols[2]:
            st.number_input("I/O Max Workers", value=int(get_param(params, "seg_io_max_workers", 2)), min_value=1, key="seg_io_max_workers")

    # Debug Configuration
    with st.expander("Debug Configuration"):
        st.markdown("**Logging and Debug Options**")
        debug_cols = st.columns(2)
        with debug_cols[0]:
            st.checkbox("Verbose Logging", value=get_param(params, "seg_verbose_logging", True), key="seg_verbose_logging")
        with debug_cols[1]:
            st.checkbox("Debug Mode", value=get_param(params, "seg_debug_mode", False), key="seg_debug_mode")

        st.markdown("**Debug Output**")
        st.checkbox(
            "Save Preprocessed Crops",
            value=get_param(params, "seg_save_preprocess_crops", False),
            key="seg_save_preprocess_crops",
            help="Save preprocessed image crops (after percentile stretch) to PreprocessCrops subfolder for debugging segmentation threshold issues"
        )
        st.checkbox(
            "Save Preprocessed Segmentation Crops",
            value=get_param(params, "seg_save_preprocess_seg_crops", False),
            key="seg_save_preprocess_seg_crops",
            help="Save segmentation instance masks at the same resolution as preprocessed crops (before upsampling to original FOV)"
        )

    if st.button("Save Segment Settings"):
        # Collect ALL 82+ segmentation parameters from session state
        updates = {
            # Skip if exists
            "seg_skip_if_exists": str(seg_skip_if_exists),
            # Input Selection (NEW: dropdown-based preprocessing selection)
            "seg_input_source": seg_input_source,
            # Core
            "seg_model_nuc": seg_model_nuc,
            "seg_model_cyto": seg_model_cyto,
            "seg_method": seg_method,
            "seg_workers": str(seg_workers),
            "seg_batch_workers": str(seg_batch_workers),
            "seg_batch_size": str(seg_batch_size),
            "seg_downsample": str(seg_downsample),
            # Cellpose Parameters
            "seg_flow_threshold": str(seg_flow_threshold),
            "seg_cellprob_threshold": str(seg_cellprob_threshold),
            "seg_flow3d_smooth": str(seg_flow3d_smooth),
            "seg_min_size": str(seg_min_size),
            "anisotropy_ratio": str(seg_anisotropy),
            # Segmentation Modes
            "seg_run_nuclei": str(seg_run_nuclei),
            "seg_run_cyto": str(seg_run_cyto),
            "seg_filter_cyto_by_nuclei": str(seg_filter_cyto_by_nuclei),
            # Main Features
            "seg_roi_enable": str(seg_roi_enable),
            "seg_gpu_roi": str(seg_gpu_roi),
            "seg_enable_merged": str(seg_enable_merged),
            "seg_obj_filtering": str(seg_obj_filtering),
            # Input format handling
            "seg_multichannel_input": str(st.session_state.get("seg_multichannel_input", True)),
            "seg_input_channel_handling": st.session_state.get("seg_input_channel_handling", "select"),
            "seg_input_channel_axis": str(st.session_state.get("seg_input_channel_axis", 1)),
            "seg_input_channel_index": str(st.session_state.get("seg_input_channel_index", 1)),
            "seg_composite_channel_axis": str(st.session_state.get("seg_composite_channel_axis", 1)),
            "seg_roi_source": st.session_state.get("seg_roi_source", "channel"),
            "seg_roi_source_channel_index": str(st.session_state.get("seg_roi_source_channel_index", 1)),
            "seg_cyto_channel_index": str(st.session_state.get("seg_cyto_channel_index", 0)),
            "seg_nuclei_channel_index": str(st.session_state.get("seg_nuclei_channel_index", 1)),
            # ROI detection
            "seg_roi_timeout": str(st.session_state.get("seg_roi_timeout", 15)),
            "seg_roi_min_size": str(st.session_state.get("seg_roi_min_size", 5000)),
            "seg_roi_threshold_method": st.session_state.get("seg_roi_threshold_method", "robust"),
            "seg_roi_percentile_value": str(st.session_state.get("seg_roi_percentile_value", 95.0)),
            "seg_roi_padding": st.session_state.get("seg_roi_padding", "1,10,10"),
            "seg_roi_skip_first": str(st.session_state.get("seg_roi_skip_first", True)),
            "seg_roi_top_z_include_margin": str(st.session_state.get("seg_roi_top_z_include_margin", 2)),
            "seg_save_roi_visualization": str(st.session_state.get("seg_save_roi_visualization", True)),
            "seg_save_roi_binary_mask": str(st.session_state.get("seg_save_roi_binary_mask", True)),
            "seg_roi_viz_every_n": str(st.session_state.get("seg_roi_viz_every_n", 1)),
            "seg_skip_roi_if_slow": str(st.session_state.get("seg_skip_roi_if_slow", False)),
            # Multi-ROI
            "seg_multi_roi_enable": str(st.session_state.get("seg_multi_roi_enable", True)),
            "seg_multi_roi_max_components": str(st.session_state.get("seg_multi_roi_max_components", 6)),
            "seg_multi_roi_min_gap_vox": str(st.session_state.get("seg_multi_roi_min_gap_vox", 0)),
            "seg_multi_roi_open_radius": str(st.session_state.get("seg_multi_roi_open_radius", 1)),
            # ROI temporal smoothing
            "seg_roi_temporal_smoothing": str(st.session_state.get("seg_roi_temporal_smoothing", True)),
            "seg_roi_smoothing_window": str(st.session_state.get("seg_roi_smoothing_window", 5)),
            # 2D stitched preprocessing
            "seg_stitch_stretch_method": str(st.session_state.get("seg_stitch_stretch_method", "Percentile Stretch")),
            "seg_stitch_enable_percentile_stretch": str(st.session_state.get("seg_stitch_enable_percentile_stretch", True)),
            "seg_stitch_percentile_low": str(st.session_state.get("seg_stitch_percentile_low", 1.0)),
            "seg_stitch_percentile_high": str(st.session_state.get("seg_stitch_percentile_high", 90.0)),
            "seg_stitch_noise_floor_enable": str(st.session_state.get("seg_stitch_noise_floor_enable", False)),
            "seg_stitch_noise_floor_scale": str(st.session_state.get("seg_stitch_noise_floor_scale", 2.0)),
            "seg_stitch_noise_floor_min": str(st.session_state.get("seg_stitch_noise_floor_min", 0)),
            "seg_stitch_minmax_auto": str(st.session_state.get("seg_stitch_minmax_auto", True)),
            "seg_stitch_minmax_min": str(st.session_state.get("seg_stitch_minmax_min", 0)),
            "seg_stitch_minmax_max": str(st.session_state.get("seg_stitch_minmax_max", 65535)),
            "seg_stitch_norm3d": str(st.session_state.get("seg_stitch_norm3d", True)),
            "seg_stitch_invert": str(st.session_state.get("seg_stitch_invert", False)),
            "seg_stitch_smooth_radius": str(st.session_state.get("seg_stitch_smooth_radius", 0)),
            "seg_stitch_sharpen_radius": str(st.session_state.get("seg_stitch_sharpen_radius", 0)),
            "seg_stitch_tile_norm_blocksize": str(st.session_state.get("seg_stitch_tile_norm_blocksize", 0)),
            "seg_stitch_tile_norm_smooth3d": str(st.session_state.get("seg_stitch_tile_norm_smooth3d", 0)),
            # 3D flows preprocessing
            "seg_flow_stretch_method": str(st.session_state.get("seg_flow_stretch_method", "Percentile Stretch")),
            "seg_flow_enable_percentile_stretch": str(st.session_state.get("seg_flow_enable_percentile_stretch", True)),
            "seg_flow_percentile_low": str(st.session_state.get("seg_flow_percentile_low", 1.0)),
            "seg_flow_percentile_high": str(st.session_state.get("seg_flow_percentile_high", 90.0)),
            "seg_flow_noise_floor_enable": str(st.session_state.get("seg_flow_noise_floor_enable", False)),
            "seg_flow_noise_floor_scale": str(st.session_state.get("seg_flow_noise_floor_scale", 2.0)),
            "seg_flow_noise_floor_min": str(st.session_state.get("seg_flow_noise_floor_min", 0)),
            "seg_flow_minmax_auto": str(st.session_state.get("seg_flow_minmax_auto", True)),
            "seg_flow_minmax_min": str(st.session_state.get("seg_flow_minmax_min", 0)),
            "seg_flow_minmax_max": str(st.session_state.get("seg_flow_minmax_max", 65535)),
            "seg_flow_norm3d": str(st.session_state.get("seg_flow_norm3d", True)),
            "seg_flow_invert": str(st.session_state.get("seg_flow_invert", False)),
            "seg_flow_smooth_radius": str(st.session_state.get("seg_flow_smooth_radius", 0)),
            "seg_flow_sharpen_radius": str(st.session_state.get("seg_flow_sharpen_radius", 0)),
            "seg_flow_tile_norm_blocksize": str(st.session_state.get("seg_flow_tile_norm_blocksize", 0)),
            "seg_flow_tile_norm_smooth3d": str(st.session_state.get("seg_flow_tile_norm_smooth3d", 0)),
            # Merged nuclei detection
            "seg_merged_volume_threshold": str(st.session_state.get("seg_merged_volume_threshold", 2.0)),
            "seg_merged_z_peak_threshold": str(st.session_state.get("seg_merged_z_peak_threshold", 2)),
            "seg_merged_score_threshold": str(st.session_state.get("seg_merged_score_threshold", 0.4)),
            "seg_merged_smoothing_sigma": str(st.session_state.get("seg_merged_smoothing_sigma", 1.0)),
            "seg_merged_peak_height_ratio": str(st.session_state.get("seg_merged_peak_height_ratio", 0.15)),
            "seg_merged_peak_prominence_ratio": str(st.session_state.get("seg_merged_peak_prominence_ratio", 0.1)),
            "seg_merged_peak_distance": str(st.session_state.get("seg_merged_peak_distance", 4)),
            "seg_merged_padding": st.session_state.get("seg_merged_padding", "1,1,1"),
            "seg_merged_min_overlap_ratio": str(st.session_state.get("seg_merged_min_overlap_ratio", 0.5)),
            "seg_save_merged_analysis": str(st.session_state.get("seg_save_merged_analysis", True)),
            "seg_save_merged_crops": str(st.session_state.get("seg_save_merged_crops", True)),
            "seg_reseg_batch_size": str(st.session_state.get("seg_reseg_batch_size", 16)),
            # Merged nuclei crop preprocessing
            "seg_enable_crop_preprocessing": str(st.session_state.get("seg_enable_crop_preprocessing", True)),
            "seg_crop_normalize": str(st.session_state.get("seg_crop_normalize", True)),
            "seg_crop_norm3d": str(st.session_state.get("seg_crop_norm3d", True)),
            "seg_crop_invert": str(st.session_state.get("seg_crop_invert", False)),
            "seg_crop_percentile_low": str(st.session_state.get("seg_crop_percentile_low", 1.0)),
            "seg_crop_percentile_high": str(st.session_state.get("seg_crop_percentile_high", 90.0)),
            "seg_crop_sharpen_radius": str(st.session_state.get("seg_crop_sharpen_radius", 0)),
            "seg_crop_smooth_radius": str(st.session_state.get("seg_crop_smooth_radius", 0)),
            "seg_crop_tile_norm_blocksize": str(st.session_state.get("seg_crop_tile_norm_blocksize", 0)),
            "seg_crop_tile_norm_smooth3d": str(st.session_state.get("seg_crop_tile_norm_smooth3d", 0)),
            # Object filtering
            "seg_min_z_slices": str(st.session_state.get("seg_min_z_slices", 4)),
            "seg_min_object_volume": str(st.session_state.get("seg_min_object_volume", 5000)),
            "seg_use_gpu_filtering": str(st.session_state.get("seg_use_gpu_filtering", True)),
            # Performance optimization
            "seg_resize_method": st.session_state.get("seg_resize_method", "nearest"),
            "seg_save_individual_slices": str(st.session_state.get("seg_save_individual_slices", False)),
            "seg_save_3d_masks": str(st.session_state.get("seg_save_3d_masks", True)),
            "seg_write_async": str(st.session_state.get("seg_write_async", True)),
            "seg_io_max_workers": str(st.session_state.get("seg_io_max_workers", 2)),
            # Debug
            "seg_verbose_logging": str(st.session_state.get("seg_verbose_logging", True)),
            "seg_debug_mode": str(st.session_state.get("seg_debug_mode", False)),
            "seg_save_preprocess_crops": str(st.session_state.get("seg_save_preprocess_crops", False)),
            "seg_save_preprocess_seg_crops": str(st.session_state.get("seg_save_preprocess_seg_crops", False)),
        }
        params = update_params_csv(params_csv_path, updates, stage_hint="segment")
        st.success(f"Saved all {len(updates)} segmentation parameters to CSV")

    st.markdown("---")

    # Run Segmentation Button
    col_run, col_info = st.columns([3, 1])
    with col_run:
        if st.button("▶ Run Segmentation", key="run_seg", width='stretch'):
            st.write(" Auto-saving current settings...")

            # Auto-save ALL current UI settings before running (same as "Save Segment Settings" button)
            updates = {
                # Skip if exists
                "seg_skip_if_exists": str(seg_skip_if_exists),
                # Input Selection (NEW: dropdown-based preprocessing selection)
                "seg_input_source": seg_input_source,
                "seg_use_cropped": str(seg_use_cropped),  # NEW: Crop checkbox
                # Core
                "seg_model_nuc": seg_model_nuc,
                "seg_model_cyto": seg_model_cyto,
                "seg_method": seg_method,
                "seg_workers": str(seg_workers),
                "seg_batch_size": str(seg_batch_size),
                "seg_downsample": str(seg_downsample),
                # Cellpose Parameters
                "seg_flow_threshold": str(seg_flow_threshold),
                "seg_cellprob_threshold": str(seg_cellprob_threshold),
                "seg_flow3d_smooth": str(seg_flow3d_smooth),
                "seg_min_size": str(seg_min_size),
                "anisotropy_ratio": str(seg_anisotropy),
                # Segmentation Modes
                "seg_run_nuclei": str(seg_run_nuclei),
                "seg_run_cyto": str(seg_run_cyto),
                "seg_filter_cyto_by_nuclei": str(seg_filter_cyto_by_nuclei),
                # Main Features
                "seg_roi_enable": str(seg_roi_enable),
                "seg_gpu_roi": str(seg_gpu_roi),
                "seg_enable_merged": str(seg_enable_merged),
                "seg_obj_filtering": str(seg_obj_filtering),
                # ROI detection
                "seg_roi_timeout": str(st.session_state.get("seg_roi_timeout", 15)),
                "seg_roi_min_size": str(st.session_state.get("seg_roi_min_size", 5000)),
                "seg_roi_threshold_method": st.session_state.get("seg_roi_threshold_method", "robust"),
                "seg_roi_percentile_value": str(st.session_state.get("seg_roi_percentile_value", 95.0)),
                "seg_roi_padding": st.session_state.get("seg_roi_padding", "1,10,10"),
                "seg_roi_skip_first": str(st.session_state.get("seg_roi_skip_first", True)),
                "seg_roi_top_z_include_margin": str(st.session_state.get("seg_roi_top_z_include_margin", 2)),
                "seg_save_roi_visualization": str(st.session_state.get("seg_save_roi_visualization", True)),
                "seg_save_roi_binary_mask": str(st.session_state.get("seg_save_roi_binary_mask", True)),
                "seg_roi_viz_every_n": str(st.session_state.get("seg_roi_viz_every_n", 1)),
                "seg_skip_roi_if_slow": str(st.session_state.get("seg_skip_roi_if_slow", False)),
                # Multi-ROI
                "seg_multi_roi_enable": str(st.session_state.get("seg_multi_roi_enable", True)),
                "seg_multi_roi_max_components": str(st.session_state.get("seg_multi_roi_max_components", 6)),
                "seg_multi_roi_min_gap_vox": str(st.session_state.get("seg_multi_roi_min_gap_vox", 0)),
                "seg_multi_roi_open_radius": str(st.session_state.get("seg_multi_roi_open_radius", 1)),
                # ROI temporal smoothing
                "seg_roi_temporal_smoothing": str(st.session_state.get("seg_roi_temporal_smoothing", True)),
                "seg_roi_smoothing_window": str(st.session_state.get("seg_roi_smoothing_window", 5)),
                # 2D stitched preprocessing
                "seg_stitch_stretch_method": str(st.session_state.get("seg_stitch_stretch_method", "Percentile Stretch")),
                "seg_stitch_enable_percentile_stretch": str(st.session_state.get("seg_stitch_enable_percentile_stretch", True)),
                "seg_stitch_percentile_low": str(st.session_state.get("seg_stitch_percentile_low", 1.0)),
                "seg_stitch_percentile_high": str(st.session_state.get("seg_stitch_percentile_high", 90.0)),
                "seg_stitch_noise_floor_enable": str(st.session_state.get("seg_stitch_noise_floor_enable", False)),
                "seg_stitch_noise_floor_scale": str(st.session_state.get("seg_stitch_noise_floor_scale", 2.0)),
                "seg_stitch_noise_floor_min": str(st.session_state.get("seg_stitch_noise_floor_min", 0)),
                "seg_stitch_minmax_auto": str(st.session_state.get("seg_stitch_minmax_auto", True)),
                "seg_stitch_minmax_min": str(st.session_state.get("seg_stitch_minmax_min", 0)),
                "seg_stitch_minmax_max": str(st.session_state.get("seg_stitch_minmax_max", 65535)),
                "seg_stitch_norm3d": str(st.session_state.get("seg_stitch_norm3d", True)),
                "seg_stitch_invert": str(st.session_state.get("seg_stitch_invert", False)),
                "seg_stitch_smooth_radius": str(st.session_state.get("seg_stitch_smooth_radius", 0)),
                "seg_stitch_sharpen_radius": str(st.session_state.get("seg_stitch_sharpen_radius", 0)),
                "seg_stitch_tile_norm_blocksize": str(st.session_state.get("seg_stitch_tile_norm_blocksize", 0)),
                "seg_stitch_tile_norm_smooth3d": str(st.session_state.get("seg_stitch_tile_norm_smooth3d", 0)),
                # 3D flows preprocessing
                "seg_flow_stretch_method": str(st.session_state.get("seg_flow_stretch_method", "Percentile Stretch")),
                "seg_flow_enable_percentile_stretch": str(st.session_state.get("seg_flow_enable_percentile_stretch", True)),
                "seg_flow_percentile_low": str(st.session_state.get("seg_flow_percentile_low", 1.0)),
                "seg_flow_percentile_high": str(st.session_state.get("seg_flow_percentile_high", 90.0)),
                "seg_flow_noise_floor_enable": str(st.session_state.get("seg_flow_noise_floor_enable", False)),
                "seg_flow_noise_floor_scale": str(st.session_state.get("seg_flow_noise_floor_scale", 2.0)),
                "seg_flow_noise_floor_min": str(st.session_state.get("seg_flow_noise_floor_min", 0)),
                "seg_flow_minmax_auto": str(st.session_state.get("seg_flow_minmax_auto", True)),
                "seg_flow_minmax_min": str(st.session_state.get("seg_flow_minmax_min", 0)),
                "seg_flow_minmax_max": str(st.session_state.get("seg_flow_minmax_max", 65535)),
                "seg_flow_norm3d": str(st.session_state.get("seg_flow_norm3d", True)),
                "seg_flow_invert": str(st.session_state.get("seg_flow_invert", False)),
                "seg_flow_smooth_radius": str(st.session_state.get("seg_flow_smooth_radius", 0)),
                "seg_flow_sharpen_radius": str(st.session_state.get("seg_flow_sharpen_radius", 0)),
                "seg_flow_tile_norm_blocksize": str(st.session_state.get("seg_flow_tile_norm_blocksize", 0)),
                "seg_flow_tile_norm_smooth3d": str(st.session_state.get("seg_flow_tile_norm_smooth3d", 0)),
                # Merged nuclei detection
                "seg_merged_volume_threshold": str(st.session_state.get("seg_merged_volume_threshold", 2.0)),
                "seg_merged_z_peak_threshold": str(st.session_state.get("seg_merged_z_peak_threshold", 2)),
                "seg_merged_score_threshold": str(st.session_state.get("seg_merged_score_threshold", 0.4)),
                "seg_merged_smoothing_sigma": str(st.session_state.get("seg_merged_smoothing_sigma", 1.0)),
                "seg_merged_peak_height_ratio": str(st.session_state.get("seg_merged_peak_height_ratio", 0.15)),
                "seg_merged_peak_prominence_ratio": str(st.session_state.get("seg_merged_peak_prominence_ratio", 0.1)),
                "seg_merged_peak_distance": str(st.session_state.get("seg_merged_peak_distance", 4)),
                "seg_merged_padding": st.session_state.get("seg_merged_padding", "1,1,1"),
                "seg_merged_min_overlap_ratio": str(st.session_state.get("seg_merged_min_overlap_ratio", 0.5)),
                "seg_save_merged_analysis": str(st.session_state.get("seg_save_merged_analysis", True)),
                "seg_save_merged_crops": str(st.session_state.get("seg_save_merged_crops", True)),
                "seg_reseg_batch_size": str(st.session_state.get("seg_reseg_batch_size", 16)),
                # Merged nuclei crop preprocessing
                "seg_enable_crop_preprocessing": str(st.session_state.get("seg_enable_crop_preprocessing", True)),
                "seg_crop_normalize": str(st.session_state.get("seg_crop_normalize", True)),
                "seg_crop_norm3d": str(st.session_state.get("seg_crop_norm3d", True)),
                "seg_crop_invert": str(st.session_state.get("seg_crop_invert", False)),
                "seg_crop_percentile_low": str(st.session_state.get("seg_crop_percentile_low", 1.0)),
                "seg_crop_percentile_high": str(st.session_state.get("seg_crop_percentile_high", 90.0)),
                "seg_crop_sharpen_radius": str(st.session_state.get("seg_crop_sharpen_radius", 0)),
                "seg_crop_smooth_radius": str(st.session_state.get("seg_crop_smooth_radius", 0)),
                "seg_crop_tile_norm_blocksize": str(st.session_state.get("seg_crop_tile_norm_blocksize", 0)),
                "seg_crop_tile_norm_smooth3d": str(st.session_state.get("seg_crop_tile_norm_smooth3d", 0)),
                # Object filtering
                "seg_min_z_slices": str(st.session_state.get("seg_min_z_slices", 4)),
                "seg_min_object_volume": str(st.session_state.get("seg_min_object_volume", 5000)),
                "seg_use_gpu_filtering": str(st.session_state.get("seg_use_gpu_filtering", True)),
                # Performance optimization
                "seg_resize_method": st.session_state.get("seg_resize_method", "nearest"),
                "seg_save_individual_slices": str(st.session_state.get("seg_save_individual_slices", False)),
                "seg_save_3d_masks": str(st.session_state.get("seg_save_3d_masks", True)),
                "seg_write_async": str(st.session_state.get("seg_write_async", True)),
                "seg_io_max_workers": str(st.session_state.get("seg_io_max_workers", 2)),
                # Debug
                "seg_verbose_logging": str(st.session_state.get("seg_verbose_logging", True)),
                "seg_debug_mode": str(st.session_state.get("seg_debug_mode", False)),
                "seg_save_preprocess_crops": str(st.session_state.get("seg_save_preprocess_crops", False)),
                "seg_save_preprocess_seg_crops": str(st.session_state.get("seg_save_preprocess_seg_crops", False)),
            }
            params = update_params_csv(params_csv_path, updates, stage_hint="segment")
            st.write(f" Saved {len(updates)} parameters")

            st.write(" Starting segmentation...")

            try:
                # Get parameters (now with updated values from CSV)
                input_mode = st.session_state.get('input_mode', 'Single Path')
                dataset_paths = st.session_state.get('dataset_paths', None)

                raw_path = get_param(params, "raw", "")
                project_root = Path(get_param(params, "project_root", ""))
                nuclei_ch = int(get_param(params, "nuclei_channel_index", "0"))
                cyto_ch = int(get_param(params, "cyto_channel_index", "1"))

                # Validation based on mode
                if input_mode == "Single Path":
                    if not raw_path:
                        st.error(" Please set raw image path in Load Data tab")
                        st.stop()
                elif input_mode == "CSV File of Paths":
                    if dataset_paths is None or len(dataset_paths) == 0:
                        st.error(" No dataset paths loaded. Please upload CSV in Load Data tab")
                        st.stop()

                # Map seg_input_source dropdown to actual input directory
                seg_input_source_value = get_param(params, "seg_input_source", "Raw Denoised")
                seg_use_cropped_value = get_param(params, "seg_use_cropped", False)

                # Validate: cropped volumes only available if crop was enabled
                if seg_use_cropped_value and not get_param(params, "crop_enabled", False):
                    st.warning(" Crop volumes not available. Crop was not enabled in Load Data tab. Using full FOV.")
                    seg_use_cropped_value = False

                # Determine base folder name based on selected preprocessing
                if seg_input_source_value == "Raw (no preprocessing)":
                    base_folder = "Raw"
                elif seg_input_source_value == "Raw Denoised":
                    base_folder = "Raw_Denoised"
                elif seg_input_source_value == "Fixed Offset Corrected":
                    base_folder = "FixedOffsetCorrected"
                elif seg_input_source_value == "Fixed Offset Corrected Denoised":
                    base_folder = "FixedOffsetCorrected_Denoised"
                elif seg_input_source_value == "Fixed Offset + Attenuation Corrected":
                    base_folder = "FixedOffsetCorrected_AttenuationCorrected"
                elif seg_input_source_value == "Fixed Offset + Attenuation + Denoised":
                    base_folder = "FixedOffsetCorrected_AttenuationCorrected_Denoised"
                elif seg_input_source_value == "Black Ref Subtracted":
                    base_folder = "BROffsetCorrected"
                elif seg_input_source_value == "Black Ref Subtracted Denoised":
                    base_folder = "BROffsetCorrected_Denoised"
                elif seg_input_source_value == "Black Ref + Attenuation Corrected":
                    base_folder = "BROffsetCorrected_AttenuationCorrected"
                elif seg_input_source_value == "Black Ref + Attenuation + Denoised":
                    base_folder = "BROffsetCorrected_AttenuationCorrected_Denoised"
                else:
                    st.error(f" Unknown input source: {seg_input_source_value}")
                    st.stop()

                # Apply crop suffix if checkbox enabled
                if seg_use_cropped_value:
                    folder_name = f"{base_folder}_Crop"
                else:
                    folder_name = base_folder

                # Construct final path
                seg_input_path = str(Path(project_root) / folder_name)

                st.info(f" Using input: {seg_input_path}")

                # For batch mode, disable default input lookups
                # The scene folder paths are passed correctly via raw_path argument
                if input_mode == "CSV File of Paths" or (dataset_paths is not None and len(dataset_paths) > 0):
                    params["seg_use_denoised"] = "False"
                    params["seg_use_raw"] = "False"
                    # Don't set seg_custom_input_path - let raw_path argument work as fallback

                # Force reload ALL segmentation modules to avoid cache issues
                import sys

                # Remove all bfs2.segmentation modules from cache
                modules_to_remove = [key for key in sys.modules.keys() if key.startswith('bfs2.segmentation')]
                for module in modules_to_remove:
                    del sys.modules[module]

                # Use batch mode if CSV or if folder path was scanned (dataset_paths populated)
                if input_mode == "CSV File of Paths" or (dataset_paths is not None and len(dataset_paths) > 0):
                    # Batch mode - process all files
                    from bfs2.segmentation.orchestrator import segment_batch_from_csv

                    # Create progress tracking
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    output_container = st.container()

                    def progress_callback(current, total, filename):
                        try:
                            progress_bar.progress(current / total)
                            status_text.markdown(f"**Segmenting {current}/{total} - {Path(filename).name}...**")
                        except Exception:
                            # Silently ignore Streamlit threading errors when using parallel workers
                            # (UI updates from background threads are not supported)
                            pass

                    def output_callback(message):
                        try:
                            with output_container:
                                st.text(message)
                        except Exception:
                            # Silently ignore Streamlit threading errors when using parallel workers
                            pass

                    batch_logger = segment_batch_from_csv(
                        dataset_paths=dataset_paths,
                        output_base_dir=project_root / "segment",
                        input_base_dir=Path(seg_input_path),
                        params=params,
                        nuclei_channel=nuclei_ch,
                        cyto_channel=cyto_ch,
                        progress_callback=progress_callback,
                        output_callback=output_callback,
                    )

                    progress_bar.progress(1.0)
                    status_text.markdown("**Batch Segmentation Complete!**")
                    st.success(f"[DONE] Processed {batch_logger.successful} files successfully")

                    # Show batch summary
                    st.code(batch_logger.get_summary())

                    # Offer log download
                    if batch_logger.log_file.exists():
                        with open(batch_logger.log_file) as f:
                            log_data = f.read()
                        st.download_button(
                            label="Download Batch Processing Log",
                            data=log_data,
                            file_name=batch_logger.log_file.name,
                            mime="text/csv"
                        )

                else:
                    # Single path mode - use selected preprocessing input
                    # Now import fresh
                    from bfs2.segmentation import run_segmentation_batch

                    # Run batch segmentation (processes ALL timepoints)
                    # Use seg_input_path from dropdown selection
                    num_processed = run_segmentation_batch(
                        raw_path=seg_input_path,
                        project_root=project_root,
                        params=params,
                        nuclei_channel=nuclei_ch,
                        cyto_channel=cyto_ch,
                    )

                    st.success(f"[DONE] Segmentation completed successfully! Processed {num_processed} file(s)")
                    st.write(f"   Output saved to: {Path(project_root) / 'segment'}")

            except Exception as e:
                st.error(f"[ERROR] Segmentation failed: {str(e)}")
                import traceback
                st.code(traceback.format_exc())

    with col_info:
        st.caption(" Auto-saves all settings before running")

# ==================== TAB: TRACK ====================

with tabs[5]:
    st.subheader("Track")

    # Debug mode toggle
    debug_mode_track = st.checkbox(
        "🐛 Debug Mode (Verbose Console Logging)",
        value=get_param(params, "debug_mode", False),
        key="debug_mode_track",
        help="Enable verbose debug output to console for troubleshooting"
    )

    # Skip if exists checkbox
    track_skip_if_exists = st.checkbox(
        "Skip Tracking if Output Already Exists ",
        value=get_param(params, "track_skip_if_exists", False),
        key="track_skip_if_exists",
        help="Skip processing files that already have tracking output"
    )

    # ========== TRACK INPUT SELECTION ==========
    st.markdown("**Segmentation Input Source**")
    st.caption("Select which segmentation output to track")

    # Scan for existing segment directories
    available_segment_dirs = scan_segment_directories(project_root)

    if not available_segment_dirs:
        st.warning(" No segmentation output directories found in project folder. Please run segmentation first.")
        # Provide default fallback
        track_input_source_options = ["Raw_Denoised_2d_stitched"]
        track_input_source_display = ["Raw Denoised → 2d_stitched (not found)"]
    else:
        track_input_source_display = [display for display, _ in available_segment_dirs]
        track_input_source_options = [dir_name for _, dir_name in available_segment_dirs]

    # Get current selection from params
    current_track_input = get_param(params, "track_input_source", "")

    # Find index of current selection, default to 0 if not found
    try:
        current_index = track_input_source_options.index(current_track_input) if current_track_input in track_input_source_options else 0
    except (ValueError, IndexError):
        current_index = 0

    # Dropdown selector
    track_input_source_selected_display = st.selectbox(
        "Track Input Source",
        options=track_input_source_display,
        index=current_index,
        key="track_input_source_display",
        help="Select which segmentation output directory to use for tracking"
    )

    # Get actual directory name from selection
    if available_segment_dirs:
        selected_idx = track_input_source_display.index(track_input_source_selected_display)
        track_input_source = track_input_source_options[selected_idx]
    else:
        track_input_source = "Raw_Denoised_2d_stitched"

    # Show selected directory info
    st.caption(f" Using directory: `{track_input_source}/`")

    # Cytoplasm mask relabeling checkbox
    track_relabel_cyto = st.checkbox(
        "Relabel Cytoplasm Masks with Tracked Nuclei IDs",
        value=get_param(params, "track_relabel_cyto", False),
        key="track_relabel_cyto",
        help="After tracking completes, relabel cytoplasm masks to match tracked nuclei IDs. Required for multi-compartment feature extraction."
    )

    # Show enforcement option if relabeling is enabled
    if track_relabel_cyto:
        nuc_cell_enforcement = st.selectbox(
            "Nuclei-Cell Boundary Enforcement",
            options=["none", "shave", "expand"],
            index=["none", "shave", "expand"].index(get_param(params, "track_nuc_cell_enforcement", "shave")),
            key="track_nuc_cell_enforcement",
            help=(
                "Enforce biological constraint that nuclei must be contained within cells:\n"
                "- none: Allow nuclei to extend outside cells\n"
                "- shave: Trim nuclei voxels extending outside their cell masks\n"
                "- expand: Grow cell masks to contain all nuclei voxels"
            )
        )
    else:
        nuc_cell_enforcement = "none"

    st.markdown("---")

    # Basic Tracking Parameters
    st.markdown("### Basic Tracking")
    col1, col2 = st.columns(2)

    with col1:
        track_method = st.selectbox(
            "Tracking Method",
            options=["overlap", "hungarian", "hybrid"],
            index=["overlap", "hungarian", "hybrid"].index(get_param(params, "track_method", "hybrid")),
            key="track_method",
            help="Tracking algorithm: overlap (IoU), hungarian (bipartite matching), or hybrid"
        )

        track_search_radius = st.text_input(
            "Search Radius",
            value=str(get_param(params, "track_search_radius", "auto")),
            key="track_search_radius",
            help="Search radius in pixels (auto or number)"
        )

        track_max_tracking_distance = st.number_input(
            "Max Tracking Distance",
            value=float(get_param(params, "track_max_tracking_distance", "50.0")),
            min_value=0.0,
            step=5.0,
            key="track_max_tracking_distance",
            help="Maximum distance for tracking (pixels)"
        )

        track_cost_weights = st.text_input(
            "Cost Weights [dist,area,shape]",
            value=str(get_param(params, "track_cost_weights", "0.7,0.2,0.1")),
            key="track_cost_weights",
            help="Comma-separated weights for distance, area, shape"
        )

    with col2:
        track_mitosis_detection = st.checkbox(
            "Mitosis Detection",
            value=get_param(params, "track_mitosis_detection", "True").lower() == "true",
            key="track_mitosis_detection",
            help="Enable mitosis detection"
        )

        track_gap_closing = st.checkbox(
            "Gap Closing",
            value=get_param(params, "track_gap_closing", "True").lower() == "true",
            key="track_gap_closing",
            help="Enable gap closing for missing detections"
        )

        track_max_gap = st.number_input(
            "Max Gap Length",
            value=int(get_param(params, "track_max_gap", "3")),
            min_value=0,
            key="track_max_gap",
            help="Maximum gap length to close (frames)"
        )

        track_min_track_length = st.number_input(
            "Min Track Length",
            value=int(get_param(params, "track_min_track_length", "2")),
            min_value=1,
            key="track_min_track_length",
            help="Minimum track length to keep (frames)"
        )

    # Output/Visualization Settings
    with st.expander("Output & Visualization Settings"):
        col1, col2 = st.columns(2)
        with col1:
            track_save_visualization = st.checkbox(
                "Save Tracking Visualization",
                value=get_param(params, "track_save_visualization", "True").lower() == "true",
                key="track_save_visualization"
            )
            track_save_data = st.checkbox(
                "Save Tracking Data (JSON/Pickle)",
                value=get_param(params, "track_save_data", "True").lower() == "true",
                key="track_save_data"
            )
        with col2:
            track_save_csv = st.checkbox(
                "Save Tracking CSV",
                value=get_param(params, "track_save_csv", "True").lower() == "true",
                key="track_save_csv"
            )

    # Processing Configuration
    with st.expander("Processing Configuration"):
        col1, col2 = st.columns(2)
        with col1:
            track_max_workers = st.number_input(
                "Max Workers",
                value=int(get_param(params, "track_max_workers", "4")),
                min_value=1,
                key="track_max_workers",
                help="Concurrent worker threads for position processing"
            )
            track_verbose_logging = st.checkbox(
                "Verbose Logging",
                value=get_param(params, "track_verbose_logging", "True").lower() == "true",
                key="track_verbose_logging"
            )
        with col2:
            track_debug_mode = st.checkbox(
                "Debug Mode",
                value=get_param(params, "track_debug_mode", "False").lower() == "true",
                key="track_debug_mode"
            )

    # I/O and Solver Configuration
    with st.expander("I/O & Solver Configuration"):
        col1, col2 = st.columns(2)
        with col1:
            track_async_io = st.checkbox(
                "Async I/O",
                value=get_param(params, "track_async_io", "True").lower() == "true",
                key="track_async_io",
                help="Overlap file I/O with compute"
            )
            track_io_workers = st.number_input(
                "I/O Workers",
                value=int(get_param(params, "track_io_workers", "2")),
                min_value=1,
                key="track_io_workers",
                help="Threads for async I/O"
            )
        with col2:
            track_solver_time_limit = st.number_input(
                "Solver Time Limit (s)",
                value=float(get_param(params, "track_solver_time_limit", "0.1")),
                min_value=0.0,
                step=0.05,
                format="%.2f",
                key="track_solver_time_limit",
                help="CP-SAT solver time limit in seconds"
            )
            track_global_window = st.number_input(
                "Global Window Size",
                value=int(get_param(params, "track_global_window", "0")),
                min_value=0,
                key="track_global_window",
                help="K-frame global optimization window (0=disabled)"
            )

    # Plausibility and Distance Gating
    with st.expander("Plausibility & Distance Gating"):
        col1, col2 = st.columns(2)
        with col1:
            track_max_jump_factor = st.number_input(
                "Max Jump Factor",
                value=float(get_param(params, "track_max_jump_factor", "1.8")),
                min_value=0.0,
                step=0.1,
                format="%.2f",
                key="track_max_jump_factor",
                help="Max 3D jump factor × avg diameter"
            )
            track_max_z_step = st.text_input(
                "Max Z Step",
                value=str(get_param(params, "track_max_z_step", "None")),
                key="track_max_z_step",
                help="Max Z step per frame (None=disabled, or number)"
            )
            track_z_scale = st.number_input(
                "Z Scale (Anisotropy)",
                value=float(get_param(params, "anisotropy_ratio", None) or 1.0),
                min_value=0.0,
                step=0.1,
                format="%.2f",
                key="track_z_scale",
                help="Anisotropy ratio (Z/XY) - auto-populated from raw file metadata"
            )
        with col2:
            track_dist_weight_in_cost = st.number_input(
                "Distance Weight in Cost",
                value=float(get_param(params, "track_dist_weight_in_cost", "0.02")),
                min_value=0.0,
                max_value=1.0,
                step=0.01,
                format="%.3f",
                key="track_dist_weight_in_cost",
                help="Distance weight in (1-IoU+w*d/R) cost"
            )
            track_min_overlap_fraction = st.number_input(
                "Min Overlap Fraction",
                value=float(get_param(params, "track_min_overlap_fraction", "0.20")),
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                format="%.2f",
                key="track_min_overlap_fraction",
                help="Min overlap fraction for match consideration"
            )

    # Outlier Splitter
    with st.expander("Outlier Step Splitter"):
        col1, col2 = st.columns(2)
        with col1:
            track_split_on_outlier_step = st.checkbox(
                "Split on Outlier Steps",
                value=get_param(params, "track_split_on_outlier_step", "False").lower() == "true",
                key="track_split_on_outlier_step",
                help="Split tracks on outlier teleport steps"
            )
        with col2:
            track_outlier_k_sigma = st.number_input(
                "Outlier K-Sigma",
                value=float(get_param(params, "track_outlier_k_sigma", "4.0")),
                min_value=0.0,
                step=0.5,
                key="track_outlier_k_sigma",
                help="K-sigma threshold for outlier detection"
            )

    # Post-Filter Configuration
    with st.expander("Post-Filter Configuration"):
        track_post_filter = st.checkbox(
            "Enable Post-Filtering",
            value=get_param(params, "track_post_filter", "False").lower() == "true",
            key="track_post_filter",
            help="Enable GPU/CPU post-filtering of tracks"
        )

        col1, col2 = st.columns(2)
        with col1:
            track_post_filter_batch_size = st.number_input(
                "Batch Size",
                value=int(get_param(params, "track_post_filter_batch_size", "1000")),
                min_value=1,
                key="track_post_filter_batch_size"
            )
            track_post_filter_min_track_len = st.number_input(
                "Min Track Length",
                value=int(get_param(params, "track_post_filter_min_track_len", "3")),
                min_value=1,
                key="track_post_filter_min_track_len"
            )
            track_post_filter_early_tp = st.number_input(
                "Early Timepoint Threshold",
                value=int(get_param(params, "track_post_filter_early_tp", "10")),
                min_value=0,
                key="track_post_filter_early_tp"
            )
            track_post_filter_max_dpf = st.number_input(
                "Max Displacement Per Frame",
                value=float(get_param(params, "track_post_filter_max_dpf", "30.0")),
                min_value=0.0,
                step=5.0,
                key="track_post_filter_max_dpf"
            )
        with col2:
            track_post_filter_max_total = st.number_input(
                "Max Total Displacement",
                value=float(get_param(params, "track_post_filter_max_total", "150.0")),
                min_value=0.0,
                step=10.0,
                key="track_post_filter_max_total"
            )
            track_post_filter_max_area_cv = st.number_input(
                "Max Area CV",
                value=float(get_param(params, "track_post_filter_max_area_cv", "0.5")),
                min_value=0.0,
                step=0.1,
                format="%.2f",
                key="track_post_filter_max_area_cv"
            )
            track_post_filter_max_disp_cv = st.number_input(
                "Max Displacement CV",
                value=float(get_param(params, "track_post_filter_max_disp_cv", "2.5")),
                min_value=0.0,
                step=0.5,
                format="%.2f",
                key="track_post_filter_max_disp_cv"
            )

    if st.button("Save Track Settings"):
        updates = {
            # Skip if exists
            "track_skip_if_exists": str(track_skip_if_exists),
            # Input Source
            "track_input_source": track_input_source,
            # Basic Tracking
            "track_method": track_method,
            "track_search_radius": track_search_radius,
            "track_max_tracking_distance": str(track_max_tracking_distance),
            "track_cost_weights": track_cost_weights,
            "track_mitosis_detection": str(track_mitosis_detection),
            "track_gap_closing": str(track_gap_closing),
            "track_max_gap": str(track_max_gap),
            "track_min_track_length": str(track_min_track_length),
            # Output/Visualization
            "track_save_visualization": str(track_save_visualization),
            "track_save_data": str(track_save_data),
            "track_save_csv": str(track_save_csv),
            # Processing
            "track_max_workers": str(track_max_workers),
            "track_verbose_logging": str(track_verbose_logging),
            "track_debug_mode": str(track_debug_mode),
            # I/O and Solver
            "track_async_io": str(track_async_io),
            "track_io_workers": str(track_io_workers),
            "track_solver_time_limit": str(track_solver_time_limit),
            "track_global_window": str(track_global_window),
            # Plausibility and Distance Gating
            "track_max_jump_factor": str(track_max_jump_factor),
            "track_max_z_step": track_max_z_step,
            "anisotropy_ratio": str(track_z_scale),  # Single source of truth for anisotropy
            "track_dist_weight_in_cost": str(track_dist_weight_in_cost),
            "track_min_overlap_fraction": str(track_min_overlap_fraction),
            # Outlier Splitter
            "track_split_on_outlier_step": str(track_split_on_outlier_step),
            "track_outlier_k_sigma": str(track_outlier_k_sigma),
            # Post-Filter
            "track_post_filter": str(track_post_filter),
            "track_post_filter_batch_size": str(track_post_filter_batch_size),
            "track_post_filter_min_track_len": str(track_post_filter_min_track_len),
            "track_post_filter_early_tp": str(track_post_filter_early_tp),
            "track_post_filter_max_dpf": str(track_post_filter_max_dpf),
            "track_post_filter_max_total": str(track_post_filter_max_total),
            "track_post_filter_max_area_cv": str(track_post_filter_max_area_cv),
            "track_post_filter_max_disp_cv": str(track_post_filter_max_disp_cv),
            # Cytoplasm Relabeling
            "track_relabel_cyto": str(track_relabel_cyto),
            "track_nuc_cell_enforcement": nuc_cell_enforcement if track_relabel_cyto else "none",
        }
        params = update_params_csv(params_csv_path, updates, stage_hint="track")
        st.success(f"Saved all {len(updates)} tracking parameters to CSV")

    # Interval Optimization (Optional)
    st.markdown("---")
    st.markdown("### Interval Optimization (Optional)")
    st.caption("Evaluate tracking quality at different frame sampling intervals to optimize acquisition parameters")

    with st.expander(" Time Interval Evaluation"):
        st.markdown("""
        This feature tests tracking quality when using different frame skip intervals (e.g., every frame, every 2nd frame, etc.).
        It helps you determine the maximum time interval for acquisition while maintaining good tracking quality.
        """)

        col1, col2 = st.columns(2)
        with col1:
            eval_base_interval = st.number_input(
                "Base Interval (minutes)",
                value=1.0,
                min_value=0.1,
                step=0.1,
                help="Physical time between consecutive frames in your acquisition"
            )
            eval_max_skip = st.number_input(
                "Max Skip to Test",
                value=10,
                min_value=1,
                max_value=50,
                help="Test up to every (skip+1)th frame. E.g., skip=10 tests every 11th frame"
            )
        with col2:
            eval_quality_threshold = st.number_input(
                "Quality Threshold",
                value=0.95,
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                help="Minimum acceptable quality for continuity and linked fraction"
            )

        if st.button(" Evaluate Intervals", key="eval_intervals"):
            input_mode = st.session_state.get('input_mode', 'Single Path')
            raw_filepath = st.session_state.get('raw_filepath', '')

            if input_mode != "Single Path" or not raw_filepath:
                st.error(" Interval evaluation only works with Single Path mode. Please select a file in Load Data tab.")
            else:
                try:
                    st.info("Running interval evaluation... This may take several minutes.")
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    # Import required modules
                    from pathlib import Path

                    from bfs2.tracking import NucleusTracker, evaluate_time_intervals

                    # Get segment output directory
                    project_root = Path(st.session_state.get('project_root', Path.cwd() / 'project'))
                    seg_output = project_root / "SEG"

                    if not seg_output.exists():
                        st.error(f" Segmentation output not found: {seg_output}")
                        st.stop()

                    # Find mask files
                    mask_files = sorted(seg_output.glob("*_mask_3d.tif*"))
                    if not mask_files:
                        st.error(f" No mask files found in {seg_output}")
                        st.stop()

                    st.write(f"Found {len(mask_files)} mask files")

                    # Create tracker factory
                    def make_tracker():
                        return NucleusTracker(
                            search_radius=float(params.get("track_search_radius", "auto")) if params.get("track_search_radius", "auto") != "auto" else 50.0,
                            enable_mitosis=params.get("track_mitosis_detection", "True").lower() == "true",
                            enable_gap_closing=params.get("track_gap_closing", "True").lower() == "true",
                            max_gap_length=int(params.get("track_max_gap", 3)),
                            max_jump_factor=float(params.get("track_max_jump_factor", 1.8)),
                            z_scale=float(params.get("anisotropy_ratio") or 1.0),
                        )

                    # Progress callback
                    def progress_cb(current, total, message):
                        progress_bar.progress(current / total)
                        status_text.text(f"Evaluating: {message}")

                    # Run evaluation
                    output_dir = project_root / "interval_eval"
                    results = evaluate_time_intervals(
                        mask_files=mask_files,
                        tracker_factory=make_tracker,
                        output_dir=output_dir,
                        base_interval_minutes=eval_base_interval,
                        max_skip=eval_max_skip,
                        quality_threshold=eval_quality_threshold,
                        progress_callback=progress_cb
                    )

                    progress_bar.progress(1.0)
                    status_text.text("Evaluation complete!")

                    # Display results
                    st.success(" Evaluation complete!")
                    st.write(f"**Optimal skip**: {results['optimal_skip']}")
                    st.write(f"**Optimal interval**: {results['optimal_interval_minutes']:.2f} minutes")
                    st.write(f"**Results saved to**: {results['csv_path']}")

                    # Show plot if available
                    if results['plot_path'] and Path(results['plot_path']).exists():
                        st.image(results['plot_path'], caption="Tracking Quality vs. Time Interval")

                    # Show results table
                    import pandas as pd
                    results_df = pd.DataFrame(results['results'])
                    st.dataframe(results_df)

                except Exception as e:
                    st.error(f" Interval evaluation failed: {e}")
                    import traceback
                    st.code(traceback.format_exc())

    # Run Track Button
    st.markdown("---")
    st.markdown("### Run Tracking")

    if st.button("▶ Run Track", key="run_track", width='stretch', type="primary"):
        # Auto-save track_input_source parameter before running
        st.write(" Auto-saving track input source...")
        updates = {
            "track_input_source": track_input_source,
        }
        params = update_params_csv(params_csv_path, updates, stage_hint="track")

        # Check if we're in CSV batch mode
        input_mode = st.session_state.get('input_mode', 'Single Path')
        dataset_paths = st.session_state.get('dataset_paths', None)

        # Create progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        output_container = st.container()

        try:
            if input_mode == "CSV File of Paths":
                if dataset_paths is None or len(dataset_paths) == 0:
                    st.error(" No dataset paths loaded. Please upload CSV in Load Data tab")
                    st.stop()

                # Batch mode - process all files
                from bfs2.tracking.batch_tracking import track_batch_from_csv

                def progress_callback(current, total, filename):
                    try:
                        progress_bar.progress(current / total)
                        status_text.markdown(f"**Tracking {current}/{total} - {Path(filename).name}...**")
                    except Exception:
                        # Silently ignore Streamlit threading errors when using parallel workers
                        pass

                def output_callback(message):
                    try:
                        with output_container:
                            st.text(message)
                    except Exception:
                        # Silently ignore Streamlit threading errors when using parallel workers
                        pass

                # Construct output directory based on track_input_source
                track_input_source = params.get("track_input_source", "segment")
                track_output_name = f"{track_input_source}_tracked"

                batch_logger = track_batch_from_csv(
                    dataset_paths=dataset_paths,
                    output_base_dir=project_root / track_output_name,
                    params=params,
                    track_function=run_tracking,
                    max_workers=int(params.get("track_max_workers", 1)),
                    progress_callback=progress_callback,
                    output_callback=output_callback,
                )

                progress_bar.progress(1.0)
                status_text.markdown("**Batch Tracking Complete!**")
                st.success(f"Processed {batch_logger.successful} files successfully")

                # Show batch summary
                st.code(batch_logger.get_summary())

                # Offer log download
                if batch_logger.log_file.exists():
                    with open(batch_logger.log_file) as f:
                        log_data = f.read()
                    st.download_button(
                        label="Download Batch Processing Log",
                        data=log_data,
                        file_name=batch_logger.log_file.name,
                        mime="text/csv"
                    )

            else:
                # Single path mode - use selected track input source
                track_input_source_value = get_param(params, "track_input_source", track_input_source)
                seg_dir = str(project_root / track_input_source_value)

                if not Path(seg_dir).exists():
                    st.error(f" Segmentation output directory not found: {seg_dir}")
                    st.error(" Please run segmentation first or select a different input source.")
                    st.stop()

                track_output = run_tracking(seg_dir, project_root, params)
                progress_bar.progress(1.0)
                status_text.markdown("**Tracking Complete!**")
                st.success(f"Tracking output: {track_output}")

        except Exception as e:
            st.error(f"Tracking failed: {e}")
            import traceback
            st.code(traceback.format_exc())

# ==================== TAB: FEATURES ====================

with tabs[3]:
    st.subheader("Features")

    # Debug mode toggle
    debug_mode_features = st.checkbox(
        "🐛 Debug Mode (Verbose Console Logging)",
        value=get_param(params, "debug_mode", False),
        key="debug_mode_features",
        help="Enable verbose debug output to console for troubleshooting"
    )

    # Skip if exists checkbox
    feat_skip_if_exists = st.checkbox(
        "Skip Feature Extraction if Output Already Exists ",
        value=get_param(params, "feat_skip_if_exists", False),
        key="feat_skip_if_exists",
        help="Skip processing files that already have feature extraction output"
    )

    # Input Source Selection
    st.markdown("### Input Source")
    st.caption("Select which preprocessing output to use as input for feature extraction")

    available_preproc_dirs = scan_preprocessing_directories(project_root)

    if not available_preproc_dirs:
        st.warning("⚠ No preprocessing output directories found in project folder. Please run preprocessing first.")
        # Provide default fallback
        feat_input_source_options = ["Raw"]
        feat_input_source_display = ["Raw (no preprocessing) - not found"]
    else:
        feat_input_source_display = [display for display, _ in available_preproc_dirs]
        feat_input_source_options = [dir_name for _, dir_name in available_preproc_dirs]

    # Get current selection from params
    current_feat_input = get_param(params, "feat_input_source", "Auto (use latest preprocessing)")

    # Handle "Auto" selection - use the last (most processed) directory
    if current_feat_input == "Auto (use latest preprocessing)" and available_preproc_dirs:
        current_feat_input = feat_input_source_options[-1]  # Last one is typically most processed

    # Find index of current selection, default to last (most processed) if not found
    try:
        if current_feat_input in feat_input_source_options:
            current_index = feat_input_source_options.index(current_feat_input)
        else:
            current_index = len(feat_input_source_options) - 1 if feat_input_source_options else 0
    except (ValueError, IndexError):
        current_index = 0

    # Dropdown selector
    feat_input_source_selected_display = st.selectbox(
        "Feature Extraction Input Source",
        options=feat_input_source_display,
        index=current_index,
        key="feat_input_source_display",
        help="Select which preprocessing output directory to use for feature extraction"
    )

    # Get actual directory name from selection
    if available_preproc_dirs:
        selected_idx = feat_input_source_display.index(feat_input_source_selected_display)
        feat_input_source = feat_input_source_options[selected_idx]
    else:
        feat_input_source = "Raw"

    # Show selected directory info
    st.caption(f"📁 Using directory: `{feat_input_source}/`")

    st.markdown("---")

    st.markdown("### Basic Configuration")

    col1, col2 = st.columns(2)

    with col1:
        # GPU Metrics Selection
        available_metrics = [
            "gpu_volume",  # Renamed from "voxels"
            "int_mean",
            "int_std",
            "int_median",
            "int_sum",
            "int_min",
            "int_max",
        ]

        # Parse current metrics string
        current_metrics_str = str(get_param(params, "feat_gpu_metrics", "gpu_volume,int_mean"))
        current_metrics = [m.strip() for m in current_metrics_str.split(",") if m.strip()]

        feat_gpu_metrics = st.multiselect(
            "GPU Metrics",
            options=available_metrics,
            default=[m for m in current_metrics if m in available_metrics],
            key="feat_gpu_metrics",
            help="Select metrics to measure. 'gpu_volume' provides calibrated volume in µm³ (replaces 'voxels')"
        )

        # Channel selection with metadata support
        # Read channel names from params (ch0_name, ch1_name, etc.)
        channel_count = int(get_param(params, "channel_count", "1"))
        channel_names = []
        channel_indices = []

        for ch_idx in range(channel_count):
            ch_name_param = f"ch{ch_idx}_name"
            ch_name = get_param(params, ch_name_param, None)
            if ch_name and ch_name != "":
                # Use metadata name
                channel_names.append(f"Ch{ch_idx}: {ch_name}")
            else:
                # Fallback to index only
                channel_names.append(f"Ch{ch_idx}")
            channel_indices.append(ch_idx)

        # Parse current selection from feat_channels param
        current_channels_str = str(get_param(params, "feat_channels", "0"))
        current_channel_indices = [int(c.strip()) for c in current_channels_str.split(",") if c.strip().isdigit()]

        # Build default selection
        default_channel_selection = []
        for idx in current_channel_indices:
            if idx < len(channel_names):
                default_channel_selection.append(channel_names[idx])

        # If no valid defaults, use first channel
        if not default_channel_selection and channel_names:
            default_channel_selection = [channel_names[0]]

        feat_channels_selected = st.multiselect(
            "Channels to Measure",
            options=channel_names,
            default=default_channel_selection,
            key="feat_channels_multiselect",
            help="Select channels to extract features from. Channel names loaded from metadata when available."
        )

        # Convert selection back to indices for legacy compatibility
        feat_channels_indices = []
        for selected_name in feat_channels_selected:
            if selected_name in channel_names:
                idx = channel_names.index(selected_name)
                feat_channels_indices.append(channel_indices[idx])

        # Store as comma-separated string
        feat_channels = ",".join(str(i) for i in feat_channels_indices) if feat_channels_indices else "0"

    with col2:
        # Voxel Calibration - values extracted from raw file metadata in Load Data step
        st.markdown("**Voxel Calibration**")

        # Get XY voxel size - from metadata extraction (no hardcoded defaults)
        voxel_xy_val = get_param(params, "voxel_xy_um", None)
        voxel_xy_um = st.number_input(
            "XY Voxel Size (µm)",
            value=float(voxel_xy_val) if voxel_xy_val else 0.0,
            format="%.3f",
            key="voxel_xy_um",
            help="Auto-populated from raw file metadata in Load Data step"
        )

        # Get Z voxel size - from metadata extraction (no hardcoded defaults)
        voxel_z_val = get_param(params, "voxel_z_um", None)
        voxel_z_um = st.number_input(
            "Z Voxel Size (µm)",
            value=float(voxel_z_val) if voxel_z_val else 0.0,
            format="%.3f",
            key="voxel_z_um",
            help="Auto-populated from raw file metadata in Load Data step"
        )

        st.caption(" Voxel sizes are used to calibrate gpu_volume measurements (µm³)")

    # Compartment Selection
    st.markdown("### Compartment Selection")
    st.caption("Select which cellular compartments to measure. Features will be extracted for each compartment.")

    col3, col4 = st.columns(2)

    with col3:
        # Parse current compartments selection
        current_compartments_str = str(get_param(params, "feat_compartments", "nuclei"))
        current_compartments = [c.strip() for c in current_compartments_str.split(",") if c.strip()]

        # Compartment options - support both tracked and segmentation masks
        compartment_options = {
            "nuclei": "Nuclei (tracked masks)",
            "nuclei_seg": "Nuclei (segmentation masks)",
            "whole_cell": "Whole Cell (relabeled cell masks)",
            "whole_cell_seg": "Whole Cell (segmentation masks)",
            "cytoplasm": "Cytoplasm (cell - nuclei, computed)"
        }

        compartment_display = list(compartment_options.values())
        compartment_keys = list(compartment_options.keys())

        # Build default selection
        default_compartment_selection = []
        for comp in current_compartments:
            if comp in compartment_keys:
                idx = compartment_keys.index(comp)
                default_compartment_selection.append(compartment_display[idx])

        # If no valid defaults, use nuclei
        if not default_compartment_selection:
            default_compartment_selection = [compartment_display[0]]  # Nuclei

        feat_compartments_selected = st.multiselect(
            "Compartments to Measure",
            options=compartment_display,
            default=default_compartment_selection,
            key="feat_compartments_multiselect",
            help="Select compartments for feature extraction. Use 'segmentation masks' options for untracked masks from the Segment step."
        )

        # Convert back to keys
        feat_compartments = []
        for selected_display in feat_compartments_selected:
            if selected_display in compartment_display:
                idx = compartment_display.index(selected_display)
                feat_compartments.append(compartment_keys[idx])

        # Store as comma-separated string
        feat_compartments_str = ",".join(feat_compartments) if feat_compartments else "nuclei"

        st.caption("💡 Use 'segmentation masks' options to measure features on untracked masks")

    with col4:
        # Automatically set mask patterns based on compartments (no longer shown to user)
        # These use standard naming conventions
        feat_mask_pattern_nuclei = str(get_param(params, "feat_mask_pattern_nuclei", "*_tracked.tif"))
        feat_mask_pattern_nuclei_seg = str(get_param(params, "feat_mask_pattern_nuclei_seg", "*_cp_masks.tif"))
        feat_mask_pattern_cyto = str(get_param(params, "feat_mask_pattern_cyto", "*_cyto.tif"))
        feat_mask_pattern_cyto_seg = str(get_param(params, "feat_mask_pattern_cyto_seg", "*_cyto.tif"))

        st.markdown("**Selected Compartments**")
        st.caption(f"✓ {len(feat_compartments)} compartment(s) selected")
        for comp in feat_compartments:
            if comp == "nuclei":
                st.caption("  • Nuclei → tracked masks")
            elif comp == "nuclei_seg":
                st.caption("  • Nuclei → segmentation masks")
            elif comp == "whole_cell":
                st.caption("  • Whole Cell → relabeled cell masks")
            elif comp == "whole_cell_seg":
                st.caption("  • Whole Cell → segmentation masks")
            elif comp == "cytoplasm":
                st.caption("  • Cytoplasm → computed (cell - nuclei)")

        st.caption("")
        st.caption("ℹ️ Mask patterns:")
        st.caption(f"  Nuclei tracked: `{feat_mask_pattern_nuclei}`")
        st.caption(f"  Nuclei seg: `{feat_mask_pattern_nuclei_seg}`")
        enforcement_mode = get_param(params, "track_nuc_cell_enforcement", "shave")
        st.caption(f"  Cell relabeled: `*_cyto_tracked.tif` (enforcement: {enforcement_mode})")
        st.caption("💡 Cytoplasm is computed from base masks")

    # Timepoint Range
    st.markdown("### Timepoint Range")
    col3, col4 = st.columns(2)

    with col3:
        feat_t_start = st.number_input(
            "Start Timepoint",
            value=int(get_param(params, "feat_t_start", 0)),
            min_value=0,
            key="feat_t_start",
            help="First timepoint to process (0-based index)"
        )

    with col4:
        feat_t_stop_str = str(get_param(params, "feat_t_stop", "auto"))
        if feat_t_stop_str == "auto":
            feat_t_stop_default = -1
        else:
            try:
                feat_t_stop_default = int(feat_t_stop_str)
            except (ValueError, TypeError):
                feat_t_stop_default = -1

        feat_t_stop = st.number_input(
            "Stop Timepoint",
            value=feat_t_stop_default,
            min_value=-1,
            key="feat_t_stop",
            help="Last timepoint to process (-1 or 0 = auto/all)"
        )

    # Performance & Parallelism Expander
    with st.expander(" Performance & Parallelism Settings"):
        col5, col6 = st.columns(2)

        with col5:
            feat_workers = st.number_input(
                "CPU Workers",
                value=int(get_param(params, "feat_workers", 2)),
                min_value=1,
                max_value=16,
                key="feat_workers",
                help="Number of CPU worker processes"
            )

            feat_gpu_slots = st.number_input(
                "GPU Slots",
                value=int(get_param(params, "feat_gpu_slots", 2)),
                min_value=1,
                max_value=8,
                key="feat_gpu_slots",
                help="Concurrent GPU computation slots"
            )

        with col6:
            feat_prefetch = st.number_input(
                "Prefetch Queue Size",
                value=int(get_param(params, "feat_prefetch", 16)),
                min_value=1,
                max_value=128,
                key="feat_prefetch",
                help="Number of timepoints to prefetch"
            )

            feat_channels_threads = st.number_input(
                "Channel Threads",
                value=int(get_param(params, "feat_channels_threads", 1)),
                min_value=1,
                max_value=4,
                key="feat_channels_threads",
                help="Threads per channel for parallel processing"
            )

    # GPU Configuration Expander
    with st.expander(" GPU Configuration"):
        feat_gpu_mode = st.text_input(
            "GPU Mode",
            value=str(get_param(params, "feat_gpu_mode", "auto")),
            key="feat_gpu_mode",
            help="GPU selection: 'auto', '0,1,2', or 'none'"
        )

        feat_require_gpu = st.checkbox(
            "Require GPU",
            value=str(get_param(params, "feat_require_gpu", "True")) == "True",
            key="feat_require_gpu",
            help="Fail if GPU is not available"
        )

    # Normalization Options Expander
    with st.expander(" Normalization Options"):
        feat_norm = st.selectbox(
            "Normalization Method",
            options=["none", "minmax", "percentile"],
            index=["none", "minmax", "percentile"].index(
                str(get_param(params, "feat_norm", "none"))
            ),
            key="feat_norm",
            help="Normalization applied before measurement"
        )

    # Output Options Expander
    with st.expander(" Output Options"):
        feat_out_csv_name = st.text_input(
            "Output CSV Filename",
            value=str(get_param(params, "feat_out_csv_name", "features.csv")),
            key="feat_out_csv_name",
            help="Name of output CSV file"
        )

    # ==================== CellProfiler Measurements Section ====================
    st.markdown("---")
    st.markdown("### CellProfiler Measurements (cp_measure)")
    st.caption("Advanced morphological measurements from CellProfiler. Requires `pip install cp_measure`")

    # Check if cp_measure is available
    try:
        from bfs2.features.cp_measure_wrapper import check_cp_measure_available
        cp_measure_available = check_cp_measure_available()
    except Exception:
        cp_measure_available = False

    if not cp_measure_available:
        st.warning("cp_measure package not installed. Install with: `pip install cp_measure`")

    # Note about shared settings
    st.info("CellProfiler measurements use the **Channels to Measure** and **Compartments** settings from above. "
            "First channel = primary, second = colocalization. First compartment = primary mask, second = secondary mask.")

    # GPU acceleration option
    cp_use_gpu = st.checkbox(
        "Use GPU Acceleration (CuPy)",
        value=str(get_param(params, "cp_use_gpu", "True")) == "True",
        key="cp_use_gpu",
        help="Use GPU-accelerated cp_measure functions. Disable if GPU memory issues occur."
    )

    # Core Measurements (Type 1: 1 image + 1 mask)
    with st.expander("Core Measurements (Single Channel + Mask)", expanded=False):
        st.markdown("**Basic Measurements**")
        cp_core_col1, cp_core_col2, cp_core_col3 = st.columns(3)

        with cp_core_col1:
            cp_enable_intensity = st.checkbox(
                "Intensity",
                value=str(get_param(params, "cp_enable_intensity", "False")) == "True",
                key="cp_enable_intensity",
                help="Mean, std, min, max, integrated intensity, edge intensity, quartiles, MAD"
            )

            cp_enable_sizeshape = st.checkbox(
                "Size & Shape",
                value=str(get_param(params, "cp_enable_sizeshape", "False")) == "True",
                key="cp_enable_sizeshape",
                help="Area, perimeter, eccentricity, solidity, form factor, moments"
            )

            cp_enable_ferret = st.checkbox(
                "Feret Diameter",
                value=str(get_param(params, "cp_enable_ferret", "False")) == "True",
                key="cp_enable_ferret",
                help="Min/max Feret diameters via convex hull"
            )

        with cp_core_col2:
            cp_enable_texture = st.checkbox(
                "Texture (Haralick)",
                value=str(get_param(params, "cp_enable_texture", "False")) == "True",
                key="cp_enable_texture",
                help="13 Haralick texture features from co-occurrence matrix"
            )

            cp_enable_granularity = st.checkbox(
                "Granularity",
                value=str(get_param(params, "cp_enable_granularity", "False")) == "True",
                key="cp_enable_granularity",
                help="Granular spectrum for texture size distribution"
            )

        with cp_core_col3:
            cp_enable_radial_distribution = st.checkbox(
                "Radial Distribution",
                value=str(get_param(params, "cp_enable_radial_distribution", "False")) == "True",
                key="cp_enable_radial_distribution",
                help="Intensity distribution in radial bins"
            )

            cp_enable_zernike = st.checkbox(
                "Zernike Shape",
                value=str(get_param(params, "cp_enable_zernike", "False")) == "True",
                key="cp_enable_zernike",
                help="Zernike polynomial shape descriptors"
            )

            cp_enable_radial_zernikes = st.checkbox(
                "Radial Zernikes",
                value=str(get_param(params, "cp_enable_radial_zernikes", "False")) == "True",
                key="cp_enable_radial_zernikes",
                help="Zernike moments of intensity distribution"
            )

        # Size/Shape Parameters
        if cp_enable_sizeshape:
            st.markdown("**Size/Shape Options**")
            ss_col1, ss_col2 = st.columns(2)
            with ss_col1:
                cp_sizeshape_advanced = st.checkbox(
                    "Calculate Advanced Features",
                    value=str(get_param(params, "cp_sizeshape_advanced", "True")) == "True",
                    key="cp_sizeshape_advanced",
                    help="Include moment-based features (Hu moments, inertia tensor)"
                )
            with ss_col2:
                cp_sizeshape_new_features = st.checkbox(
                    "Include New Features",
                    value=str(get_param(params, "cp_sizeshape_new_features", "True")) == "True",
                    key="cp_sizeshape_new_features",
                    help="Include features not in CellProfiler 4 (e.g., Crofton perimeter)"
                )
        else:
            cp_sizeshape_advanced = True
            cp_sizeshape_new_features = True

        # Texture Parameters
        if cp_enable_texture:
            st.markdown("**Texture Parameters**")
            tex_col1, tex_col2 = st.columns(2)
            with tex_col1:
                cp_texture_scale = st.number_input(
                    "Texture Scale (pixels)",
                    value=int(get_param(params, "cp_texture_scale", 3)),
                    min_value=1,
                    max_value=20,
                    key="cp_texture_scale",
                    help="Distance scale for co-occurrence matrix"
                )
            with tex_col2:
                cp_texture_gray_levels = st.number_input(
                    "Gray Levels",
                    value=int(get_param(params, "cp_texture_gray_levels", 256)),
                    min_value=2,
                    max_value=256,
                    key="cp_texture_gray_levels",
                    help="Gray level quantization (2-256)"
                )
        else:
            cp_texture_scale = 3
            cp_texture_gray_levels = 256

        # Granularity Parameters
        if cp_enable_granularity:
            st.markdown("**Granularity Parameters**")
            gran_col1, gran_col2 = st.columns(2)
            with gran_col1:
                cp_granularity_subsample = st.number_input(
                    "Subsample Size",
                    value=float(get_param(params, "cp_granularity_subsample", 0.25)),
                    min_value=0.1,
                    max_value=1.0,
                    format="%.2f",
                    key="cp_granularity_subsample",
                    help="Subsampling factor for measurements"
                )
                cp_granularity_element_size = st.number_input(
                    "Element Size",
                    value=int(get_param(params, "cp_granularity_element_size", 10)),
                    min_value=1,
                    max_value=50,
                    key="cp_granularity_element_size",
                    help="Structuring element radius"
                )
            with gran_col2:
                cp_granularity_image_sample = st.number_input(
                    "Image Sample Size",
                    value=float(get_param(params, "cp_granularity_image_sample", 0.25)),
                    min_value=0.1,
                    max_value=1.0,
                    format="%.2f",
                    key="cp_granularity_image_sample",
                    help="Background subsampling factor"
                )
                cp_granularity_spectrum_length = st.number_input(
                    "Spectrum Length",
                    value=int(get_param(params, "cp_granularity_spectrum_length", 16)),
                    min_value=1,
                    max_value=64,
                    key="cp_granularity_spectrum_length",
                    help="Number of granularity bins"
                )
        else:
            cp_granularity_subsample = 0.25
            cp_granularity_image_sample = 0.25
            cp_granularity_element_size = 10
            cp_granularity_spectrum_length = 16

        # Radial Distribution Parameters
        if cp_enable_radial_distribution:
            st.markdown("**Radial Distribution Parameters**")
            rad_col1, rad_col2, rad_col3 = st.columns(3)
            with rad_col1:
                cp_radial_scaled = st.checkbox(
                    "Scaled Bins",
                    value=str(get_param(params, "cp_radial_scaled", "True")) == "True",
                    key="cp_radial_scaled",
                    help="Scale bins to object size"
                )
            with rad_col2:
                cp_radial_bin_count = st.number_input(
                    "Bin Count",
                    value=int(get_param(params, "cp_radial_bin_count", 4)),
                    min_value=2,
                    max_value=20,
                    key="cp_radial_bin_count",
                    help="Number of radial bins"
                )
            with rad_col3:
                cp_radial_max_radius = st.number_input(
                    "Max Radius (unscaled)",
                    value=int(get_param(params, "cp_radial_max_radius", 100)),
                    min_value=10,
                    max_value=500,
                    key="cp_radial_max_radius",
                    help="Maximum radius in pixels"
                )
        else:
            cp_radial_scaled = True
            cp_radial_bin_count = 4
            cp_radial_max_radius = 100

        # Zernike Parameters
        if cp_enable_zernike or cp_enable_radial_zernikes:
            st.markdown("**Zernike Parameters**")
            cp_zernike_degree = st.number_input(
                "Zernike Degree",
                value=int(get_param(params, "cp_zernike_degree", 9)),
                min_value=1,
                max_value=20,
                key="cp_zernike_degree",
                help="Maximum Zernike polynomial degree (higher = more features, slower)"
            )
        else:
            cp_zernike_degree = 9

    # Colocalization Measurements (Type 2: 2 images + 1 mask)
    with st.expander("Colocalization Measurements (Two Channels)", expanded=False):
        st.markdown("Requires two channels - uses Primary and Secondary channels configured above")

        coloc_col1, coloc_col2 = st.columns(2)

        with coloc_col1:
            cp_enable_pearson = st.checkbox(
                "Pearson Correlation",
                value=str(get_param(params, "cp_enable_pearson", "False")) == "True",
                key="cp_enable_pearson",
                help="Pearson correlation coefficient and regression slope"
            )

            cp_enable_manders = st.checkbox(
                "Manders Coefficients",
                value=str(get_param(params, "cp_enable_manders", "False")) == "True",
                key="cp_enable_manders",
                help="Manders colocalization coefficients M1/M2"
            )

        with coloc_col2:
            cp_enable_costes = st.checkbox(
                "Costes Correlation",
                value=str(get_param(params, "cp_enable_costes", "False")) == "True",
                key="cp_enable_costes",
                help="Costes automatic threshold correlation"
            )

            cp_enable_rwc = st.checkbox(
                "Rank Weighted Coloc (RWC)",
                value=str(get_param(params, "cp_enable_rwc", "False")) == "True",
                key="cp_enable_rwc",
                help="Rank-weighted colocalization with intensity weighting"
            )

        # Colocalization threshold parameter
        if cp_enable_pearson or cp_enable_manders or cp_enable_costes or cp_enable_rwc:
            cp_coloc_threshold = st.number_input(
                "Threshold Percentile",
                value=int(get_param(params, "cp_coloc_threshold", 15)),
                min_value=0,
                max_value=100,
                key="cp_coloc_threshold",
                help="Threshold percentile for colocalization calculations"
            )
        else:
            cp_coloc_threshold = 15

    # Multi-mask Measurements (Type 3: 2 masks)
    with st.expander("Multi-Mask Measurements (Two Mask Types)", expanded=False):
        st.markdown("Requires two mask types - uses Primary and Secondary masks configured above")

        multi_col1, multi_col2 = st.columns(2)

        with multi_col1:
            cp_enable_overlap = st.checkbox(
                "Object Overlap",
                value=str(get_param(params, "cp_enable_overlap", "False")) == "True",
                key="cp_enable_overlap",
                help="Overlap metrics between two mask sets"
            )

        with multi_col2:
            cp_enable_neighbors = st.checkbox(
                "Object Neighbors",
                value=str(get_param(params, "cp_enable_neighbors", "False")) == "True",
                key="cp_enable_neighbors",
                help="Neighbor relationships between objects"
            )

    # Save Button
    st.markdown("---")
    if st.button("Save Feature Settings", width='stretch'):

        # Convert gpu_metrics list to comma-separated string
        feat_gpu_metrics_str = ",".join(feat_gpu_metrics) if feat_gpu_metrics else "gpu_volume,int_mean"

        # Convert t_stop to string (handle auto case)
        feat_t_stop_str = "auto" if feat_t_stop <= 0 else str(feat_t_stop)

        updates = {
            # GPU Features
            "feat_skip_if_exists": str(feat_skip_if_exists),
            "feat_input_source": feat_input_source,
            "feat_gpu_metrics": feat_gpu_metrics_str,
            "voxel_xy_um": str(voxel_xy_um),
            "voxel_z_um": str(voxel_z_um),
            "feat_channels": feat_channels,
            "feat_compartments": feat_compartments_str,
            "feat_mask_pattern_nuclei": feat_mask_pattern_nuclei,
            "feat_mask_pattern_nuclei_seg": feat_mask_pattern_nuclei_seg,
            "feat_mask_pattern_cyto": feat_mask_pattern_cyto,
            "feat_mask_pattern_cyto_seg": feat_mask_pattern_cyto_seg,
            "feat_t_start": str(feat_t_start),
            "feat_t_stop": feat_t_stop_str,
            "feat_workers": str(feat_workers),
            "feat_gpu_slots": str(feat_gpu_slots),
            "feat_prefetch": str(feat_prefetch),
            "feat_channels_threads": str(feat_channels_threads),
            "feat_gpu_mode": feat_gpu_mode,
            "feat_require_gpu": str(feat_require_gpu),
            "feat_norm": feat_norm,
            "feat_out_csv_name": feat_out_csv_name,
            # CellProfiler Core Measurements (channels/masks use feat_channels and feat_compartments)
            "cp_enable_intensity": str(cp_enable_intensity),
            "cp_enable_sizeshape": str(cp_enable_sizeshape),
            "cp_enable_texture": str(cp_enable_texture),
            "cp_enable_granularity": str(cp_enable_granularity),
            "cp_enable_radial_distribution": str(cp_enable_radial_distribution),
            "cp_enable_radial_zernikes": str(cp_enable_radial_zernikes),
            "cp_enable_zernike": str(cp_enable_zernike),
            "cp_enable_ferret": str(cp_enable_ferret),
            # CellProfiler Colocalization
            "cp_enable_pearson": str(cp_enable_pearson),
            "cp_enable_manders": str(cp_enable_manders),
            "cp_enable_costes": str(cp_enable_costes),
            "cp_enable_rwc": str(cp_enable_rwc),
            # CellProfiler Multi-mask
            "cp_enable_overlap": str(cp_enable_overlap),
            "cp_enable_neighbors": str(cp_enable_neighbors),
            # CellProfiler Parameters
            "cp_sizeshape_advanced": str(cp_sizeshape_advanced),
            "cp_sizeshape_new_features": str(cp_sizeshape_new_features),
            "cp_texture_scale": str(cp_texture_scale),
            "cp_texture_gray_levels": str(cp_texture_gray_levels),
            "cp_granularity_subsample": str(cp_granularity_subsample),
            "cp_granularity_image_sample": str(cp_granularity_image_sample),
            "cp_granularity_element_size": str(cp_granularity_element_size),
            "cp_granularity_spectrum_length": str(cp_granularity_spectrum_length),
            "cp_radial_scaled": str(cp_radial_scaled),
            "cp_radial_bin_count": str(cp_radial_bin_count),
            "cp_radial_max_radius": str(cp_radial_max_radius),
            "cp_zernike_degree": str(cp_zernike_degree),
            "cp_coloc_threshold": str(cp_coloc_threshold),
            "cp_use_gpu": str(cp_use_gpu),  # GPU acceleration for cp_measure
        }
        params = update_params_csv(params_csv_path, updates, stage_hint="features")
        st.success("Feature settings saved (including CellProfiler measurements)")

    # Run Features Button
    st.markdown("---")
    st.markdown("### Run Feature Extraction")

    if st.button("▶ Run Features", key="run_features", width='stretch', type="primary"):
        # Check if we're in CSV batch mode
        input_mode = st.session_state.get('input_mode', 'Single Path')
        dataset_paths = st.session_state.get('dataset_paths', None)

        # Create progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        output_container = st.container()

        # Create a copy of params with ALL current UI selections
        # This ensures the current UI values are used, not just the saved CSV values
        run_params = dict(params)

        # GPU Feature settings
        run_params['feat_input_source'] = feat_input_source
        run_params['feat_channels'] = feat_channels
        run_params['feat_compartments'] = feat_compartments_str
        run_params['feat_gpu_metrics'] = ",".join(feat_gpu_metrics) if feat_gpu_metrics else "gpu_volume,int_mean"
        run_params['voxel_xy_um'] = str(voxel_xy_um)
        run_params['voxel_z_um'] = str(voxel_z_um)
        run_params['feat_mask_pattern_nuclei'] = feat_mask_pattern_nuclei
        run_params['feat_mask_pattern_nuclei_seg'] = feat_mask_pattern_nuclei_seg
        run_params['feat_mask_pattern_cyto'] = feat_mask_pattern_cyto
        run_params['feat_mask_pattern_cyto_seg'] = feat_mask_pattern_cyto_seg
        run_params['feat_t_start'] = str(feat_t_start)
        run_params['feat_t_stop'] = "auto" if feat_t_stop <= 0 else str(feat_t_stop)
        run_params['feat_workers'] = str(feat_workers)
        run_params['feat_gpu_slots'] = str(feat_gpu_slots)
        run_params['feat_prefetch'] = str(feat_prefetch)
        run_params['feat_channels_threads'] = str(feat_channels_threads)
        run_params['feat_gpu_mode'] = feat_gpu_mode
        run_params['feat_require_gpu'] = str(feat_require_gpu)
        run_params['feat_norm'] = feat_norm
        run_params['feat_out_csv_name'] = feat_out_csv_name
        run_params['feat_skip_if_exists'] = str(feat_skip_if_exists)

        # CellProfiler enable flags - use current checkbox states
        run_params['cp_enable_intensity'] = str(cp_enable_intensity)
        run_params['cp_enable_sizeshape'] = str(cp_enable_sizeshape)
        run_params['cp_enable_texture'] = str(cp_enable_texture)
        run_params['cp_enable_granularity'] = str(cp_enable_granularity)
        run_params['cp_enable_radial_distribution'] = str(cp_enable_radial_distribution)
        run_params['cp_enable_radial_zernikes'] = str(cp_enable_radial_zernikes)
        run_params['cp_enable_zernike'] = str(cp_enable_zernike)
        run_params['cp_enable_ferret'] = str(cp_enable_ferret)
        run_params['cp_enable_pearson'] = str(cp_enable_pearson)
        run_params['cp_enable_manders'] = str(cp_enable_manders)
        run_params['cp_enable_costes'] = str(cp_enable_costes)
        run_params['cp_enable_rwc'] = str(cp_enable_rwc)
        run_params['cp_enable_overlap'] = str(cp_enable_overlap)
        run_params['cp_enable_neighbors'] = str(cp_enable_neighbors)

        # CellProfiler parameters
        run_params['cp_sizeshape_advanced'] = str(cp_sizeshape_advanced)
        run_params['cp_sizeshape_new_features'] = str(cp_sizeshape_new_features)
        run_params['cp_texture_scale'] = str(cp_texture_scale)
        run_params['cp_texture_gray_levels'] = str(cp_texture_gray_levels)
        run_params['cp_granularity_subsample'] = str(cp_granularity_subsample)
        run_params['cp_granularity_image_sample'] = str(cp_granularity_image_sample)
        run_params['cp_granularity_element_size'] = str(cp_granularity_element_size)
        run_params['cp_granularity_spectrum_length'] = str(cp_granularity_spectrum_length)
        run_params['cp_radial_scaled'] = str(cp_radial_scaled)
        run_params['cp_radial_bin_count'] = str(cp_radial_bin_count)
        run_params['cp_radial_max_radius'] = str(cp_radial_max_radius)
        run_params['cp_zernike_degree'] = str(cp_zernike_degree)
        run_params['cp_coloc_threshold'] = str(cp_coloc_threshold)
        run_params['cp_use_gpu'] = str(cp_use_gpu)  # GPU acceleration for cp_measure

        try:
            if input_mode == "CSV File of Paths":
                if dataset_paths is None or len(dataset_paths) == 0:
                    st.error(" No dataset paths loaded. Please upload CSV in Load Data tab")
                    st.stop()

                # Batch mode - process all files
                from bfs2.features.batch_features import features_batch_from_csv

                def progress_callback(current, total, filename):
                    try:
                        progress_bar.progress(current / total)
                        status_text.markdown(f"**Extracting features {current}/{total} - {Path(filename).name}...**")
                    except Exception:
                        # Silently ignore Streamlit threading errors when using parallel workers
                        pass

                def output_callback(message):
                    try:
                        with output_container:
                            st.text(message)
                    except Exception:
                        # Silently ignore Streamlit threading errors when using parallel workers
                        pass

                batch_logger = features_batch_from_csv(
                    dataset_paths=dataset_paths,
                    output_base_dir=project_root / "FEATURES",
                    params=run_params,
                    features_function=run_features,
                    progress_callback=progress_callback,
                    output_callback=output_callback,
                )

                progress_bar.progress(1.0)
                status_text.markdown("**Batch Feature Extraction Complete!**")
                st.success(f"Processed {batch_logger.successful} files successfully")

                # Show batch summary
                st.code(batch_logger.get_summary())

                # Offer log download
                if batch_logger.log_file.exists():
                    with open(batch_logger.log_file) as f:
                        log_data = f.read()
                    st.download_button(
                        label="Download Batch Processing Log",
                        data=log_data,
                        file_name=batch_logger.log_file.name,
                        mime="text/csv"
                    )

            else:
                # Single path mode - use correct track directory based on track_input_source
                raw = get_param(params, "raw", "")

                # Get track input source to determine correct track directory
                track_input_source = get_param(params, "track_input_source", "Raw_Denoised_2d_stitched")
                track_dir_name = f"{track_input_source}_tracked"
                track_dir = str(project_root / track_dir_name)

                if not Path(track_dir).exists():
                    st.error(f"⚠ Tracking output directory not found: {track_dir}")
                    st.error("Please run tracking first or check track_input_source parameter.")
                    st.stop()

                features_output = run_features(raw, track_dir, project_root, params)
                progress_bar.progress(1.0)
                status_text.markdown("**Feature Extraction Complete!**")
                st.success(f"Features output: {features_output}")

        except Exception as e:
            st.error(f"Feature extraction failed: {e}")
            import traceback
            st.code(traceback.format_exc())

# ==================== TAB: CLASSIFICATION ====================

with tabs[4]:
    st.subheader("Classification")
    st.markdown("Train classifiers and predict cell phenotypes using extracted features.")

    # Import classification modules
    try:
        from bfs2.classification import (
            AVAILABLE_CLASSIFIERS,
            AnnotationTemplate,
            CellAnnotationManager,
            ClassifierTrainer,
            FeatureLoader,
            LabelClassifier,
            ReportGenerator,
            check_cuml_available,
            check_gpu_ridge_available,
            check_sklearn_available,
        )
        CLASSIFICATION_AVAILABLE = True
        CUML_AVAILABLE = check_cuml_available()
        SKLEARN_AVAILABLE = check_sklearn_available()
        GPU_RIDGE_AVAILABLE = check_gpu_ridge_available()
    except ImportError as e:
        CLASSIFICATION_AVAILABLE = False
        CUML_AVAILABLE = False
        SKLEARN_AVAILABLE = False
        GPU_RIDGE_AVAILABLE = False
        st.error(f"Classification modules not available: {e}")

    # Show availability status
    if CLASSIFICATION_AVAILABLE:
        col_status1, col_status2, col_status3 = st.columns(3)
        with col_status1:
            if CUML_AVAILABLE:
                st.success("✓ GPU RandomForest (cuML)")
            else:
                st.info("GPU RandomForest unavailable (cuML - Linux only)")
        with col_status2:
            if GPU_RIDGE_AVAILABLE:
                st.success("✓ GPU Ridge (sklearn 1.8 + CuPy)")
            else:
                st.info("GPU Ridge unavailable (needs sklearn 1.8 + CuPy)")
        with col_status3:
            if SKLEARN_AVAILABLE:
                st.success("✓ CPU classifiers (sklearn)")
            else:
                st.warning("CPU classifiers unavailable (sklearn not installed)")

    if CLASSIFICATION_AVAILABLE:
        # Ensure project_root is a Path object
        proj_root_cls = Path(project_root) if not isinstance(project_root, Path) else project_root

        # ========== ANNOTATION TEMPLATE SELECTION ==========
        st.markdown("### Annotation Template")
        st.caption("Select or customize the annotation classes for classification")

        # Helper function to generate shortcuts for class names
        def generate_shortcuts(class_names_list):
            """Generate keyboard shortcuts for class names (letters only, no numbers).

            Uses only keys that don't conflict with napari's default shortcuts.
            Reserved by napari: 1-7 (tools), A, B, D, E, F, I, L, M, O, P, R, S, T, V, X, Y, Z
            Safe keys: C, G, H, J, K, N, Q, U, W
            """
            # Safe keys that don't conflict with napari defaults
            fallback_keys = list("cghjknquw")
            # Keys reserved by napari (don't use as first-letter shortcuts)
            napari_reserved = set("1234567abdefilmoprstuvxyz")
            used_shortcuts = set()
            shortcuts = {}

            for name in class_names_list:
                # Try first letter of class name
                first_letter = name[0].lower() if name else None

                # Only use first letter if it's not reserved by napari
                if first_letter and first_letter not in napari_reserved and first_letter not in used_shortcuts:
                    shortcut = first_letter
                else:
                    # Find alternative from fallback keys
                    shortcut = None
                    for key in fallback_keys:
                        if key not in used_shortcuts:
                            shortcut = key
                            break

                if shortcut:
                    used_shortcuts.add(shortcut)
                    shortcuts[name] = shortcut
                else:
                    shortcuts[name] = ""

            return shortcuts

        # Helper function to load classes from annotation file
        def load_classes_from_annotation_file(file_path):
            """Load class names from an existing annotation JSON file."""
            try:
                import json
                with open(file_path) as f:
                    data = json.load(f)
                # Check for template in the annotation file
                if "template" in data and "classes" in data["template"]:
                    return [c["name"] for c in data["template"]["classes"]]
                return None
            except Exception:
                return None

        # Check for existing annotation files to load classes from
        annotations_dir_check = proj_root_cls / "annotations"
        existing_annotation_files = []
        if annotations_dir_check.exists():
            existing_annotation_files = list(annotations_dir_check.glob("*.json"))

        # Template source selection
        template_source_options = ["Mitotic Stages (Default)", "Custom Classes"]
        if existing_annotation_files:
            template_source_options.append("Load from Annotation File")

        template_source = st.radio(
            "Template Source",
            options=template_source_options,
            index=0,
            key="cls_template_source",
            horizontal=True,
            help="Choose where to get class definitions from"
        )

        # Initialize class_names based on source
        if template_source == "Mitotic Stages (Default)":
            annotation_template = AnnotationTemplate()
            class_names = annotation_template.class_names
            shortcuts = annotation_template.shortcuts
            # Invert shortcuts dict: {shortcut: name} -> {name: shortcut}
            shortcuts = {v: k for k, v in shortcuts.items()}

        elif template_source == "Load from Annotation File":
            # Let user select which annotation file to load from
            ann_file_names = [f.name for f in existing_annotation_files]
            selected_ann_file = st.selectbox(
                "Select Annotation File",
                options=ann_file_names,
                key="cls_load_ann_file",
                help="Load class definitions from an existing annotation file"
            )
            loaded_classes = load_classes_from_annotation_file(
                annotations_dir_check / selected_ann_file
            )
            if loaded_classes:
                class_names = loaded_classes
                shortcuts = generate_shortcuts(class_names)
                st.success(f"Loaded {len(class_names)} classes from {selected_ann_file}")
            else:
                st.warning("Could not load classes from file, using defaults")
                annotation_template = AnnotationTemplate()
                class_names = annotation_template.class_names
                shortcuts = {v: k for k, v in annotation_template.shortcuts.items()}

        else:  # Custom Classes
            # Initialize session state for custom classes if not exists
            if "cls_custom_class_list" not in st.session_state:
                st.session_state.cls_custom_class_list = ["healthy", "apoptotic", "mitotic", "other"]

            # Generate shortcuts for all classes first
            current_shortcuts = generate_shortcuts(st.session_state.cls_custom_class_list)

            # Display current classes with ability to remove
            st.markdown("**Edit Classes:**")

            # Show classes with remove buttons
            classes_to_remove = []
            for i, cls_name in enumerate(st.session_state.cls_custom_class_list):
                col_cls, col_rm = st.columns([4, 1])
                with col_cls:
                    shortcut = current_shortcuts.get(cls_name, "")
                    st.text(f"  [{shortcut}] {cls_name}" if shortcut else f"  [ ] {cls_name}")
                with col_rm:
                    if st.button("✕", key=f"cls_remove_{i}", help=f"Remove {cls_name}"):
                        classes_to_remove.append(cls_name)

            # Remove marked classes
            for cls in classes_to_remove:
                st.session_state.cls_custom_class_list.remove(cls)
                st.rerun()

            # Add new class
            col_add1, col_add2 = st.columns([3, 1])
            with col_add1:
                new_class_name = st.text_input(
                    "New Class Name",
                    value="",
                    key="cls_new_class_input",
                    placeholder="Enter new class name...",
                    label_visibility="collapsed"
                )
            with col_add2:
                if st.button("➕ Add", key="cls_add_class"):
                    if new_class_name.strip():
                        if new_class_name.strip() not in st.session_state.cls_custom_class_list:
                            st.session_state.cls_custom_class_list.append(new_class_name.strip())
                            st.rerun()
                        else:
                            st.warning("Class already exists")

            class_names = st.session_state.cls_custom_class_list
            shortcuts = current_shortcuts

        # Display all classes with shortcuts in a nice format
        st.markdown("---")
        st.markdown("**Annotation Classes & Keyboard Shortcuts:**")

        # Create columns for displaying classes
        num_cols = min(3, len(class_names)) if class_names else 1
        cols = st.columns(num_cols)

        for i, cls_name in enumerate(class_names):
            col_idx = i % num_cols
            shortcut = shortcuts.get(cls_name, "")
            with cols[col_idx]:
                if shortcut:
                    st.markdown(f"**`[{shortcut}]`** {cls_name}")
                else:
                    st.markdown(f"**`[ ]`** {cls_name}")

        st.caption(f"Total: {len(class_names)} classes. Press the shortcut key in Napari to quickly assign a class.")

        # Launch Napari Annotation Tool
        st.markdown("#### Annotate Cells in Napari")
        st.caption("Launch Napari with the annotation widget to interactively label cells for training")

        col_ann1, col_ann2 = st.columns([2, 1])
        with col_ann1:
            # Get available mask directories for annotation using the centralized scanner
            # This finds all segmentation and tracked directories
            available_mask_dirs_cls = scan_segment_directories(proj_root_cls)

            # Also check for TRACK directory (standard output from Track stage)
            track_path_cls = proj_root_cls / "TRACK"
            if track_path_cls.exists():
                available_mask_dirs_cls.insert(0, ("Tracked Masks (TRACK)", "TRACK"))

            # Also check for generic Masks directory
            masks_path_cls = proj_root_cls / "Masks"
            if masks_path_cls.exists():
                available_mask_dirs_cls.append(("Masks", "Masks"))

            if available_mask_dirs_cls:
                mask_options_cls = dict(available_mask_dirs_cls)
                selected_mask_cls = st.selectbox(
                    "Mask Source for Annotation",
                    options=list(mask_options_cls.keys()),
                    key="cls_annotation_mask_source",
                    help="Select mask directory for cell annotation. Tracked masks have object continuity; segmentation masks are per-timepoint."
                )
            else:
                selected_mask_cls = None
                st.warning("No mask directories found. Run segmentation or tracking first.")

        with col_ann2:
            annotations_save_name = st.text_input(
                "Annotation File Name",
                value="annotations",
                key="cls_annotation_save_name",
                help="Base name for saving annotations (timestamp will be added)"
            )
            # Option to add timestamp
            add_timestamp_ann = st.checkbox(
                "Add timestamp to filename",
                value=True,
                key="cls_ann_add_timestamp",
                help="Append datetime to prevent overwriting existing files"
            )

        # Option to load predictions for viewing
        col_pred1, col_pred2 = st.columns([2, 1])
        predictions_file_path = None  # Initialize outside the column context
        predictions_dir = proj_root_cls / "classifier_predictions"  # Define outside column context
        with col_pred1:
            # Find prediction files in classifier_predictions folder
            prediction_files = []
            if predictions_dir.exists():
                # Find all predictions.csv files in subdirectories
                for subdir in predictions_dir.iterdir():
                    if subdir.is_dir():
                        pred_csv = subdir / "predictions.csv"
                        if pred_csv.exists():
                            prediction_files.append(pred_csv)

            if prediction_files:
                prediction_options = ["None"] + [f.parent.name for f in prediction_files]
                selected_predictions = st.selectbox(
                    "View Predictions (optional)",
                    options=prediction_options,
                    key="cls_view_predictions",
                    help="Optionally load classifier predictions to view in napari"
                )
                if selected_predictions != "None":
                    predictions_file_path = predictions_dir / selected_predictions / "predictions.csv"
                    st.caption(f"Selected: {predictions_file_path}")
            else:
                st.caption(f"No prediction files found in {predictions_dir}")

        # Also check session state for predictions selection (ensures state persists across re-runs)
        if predictions_file_path is None and "cls_view_predictions" in st.session_state:
            selected_from_state = st.session_state.cls_view_predictions
            if selected_from_state and selected_from_state != "None":
                candidate_path = predictions_dir / selected_from_state / "predictions.csv"
                if candidate_path.exists():
                    predictions_file_path = candidate_path
                    print(f"[DEBUG BFS.py] Restored predictions_file_path from session state: {predictions_file_path}")

        if st.button("Launch Napari Annotator", key="launch_napari_annotator"):
            if selected_mask_cls is None:
                st.error("No mask directory available for annotation")
            else:
                try:
                    # Determine paths
                    mask_dir_name = mask_options_cls[selected_mask_cls]
                    mask_dir_cls = proj_root_cls / mask_dir_name

                    # Find raw/image directory
                    raw_dir_cls = None
                    for candidate in ["FixedOffsetCorrected", "Raw", "BROffsetCorrected"]:
                        if (proj_root_cls / candidate).exists():
                            raw_dir_cls = proj_root_cls / candidate
                            break

                    if raw_dir_cls is None:
                        st.error("No image directory found (Raw, FixedOffsetCorrected, etc.)")
                    else:
                        # Create annotations directory
                        annotations_dir_cls = proj_root_cls / "annotations"
                        annotations_dir_cls.mkdir(exist_ok=True)

                        # Generate filename with optional timestamp
                        from datetime import datetime
                        if add_timestamp_ann:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            annotations_file = annotations_dir_cls / f"{annotations_save_name}_{timestamp}.json"
                        else:
                            annotations_file = annotations_dir_cls / f"{annotations_save_name}.json"

                        # Use the standalone launch_annotator.py script (like visualize_tracks.py)
                        annotator_script = Path(__file__).parent / "scripts" / "launch_annotator.py"
                        if not annotator_script.exists():
                            st.error(f"Annotator script not found: {annotator_script}")
                        else:
                            import subprocess
                            import sys

                            # Read voxel size from processing_parameters.csv
                            params_csv_cls = proj_root_cls / "configs" / "processing_parameters.csv"
                            voxel_z = 0.50  # Default
                            voxel_xy = 0.16  # Default
                            if params_csv_cls.exists():
                                try:
                                    params_cls = load_params_csv(params_csv_cls)
                                    voxel_z = get_param(params_cls, "voxel_z_um", None) or 0.50
                                    voxel_xy = get_param(params_cls, "voxel_xy_um", None) or 0.16
                                    print(f"[DEBUG BFS.py] Read voxel size from CSV: Z={voxel_z}, XY={voxel_xy}")
                                except Exception as e:
                                    print(f"[WARN BFS.py] Could not read voxel size from CSV: {e}")

                            # Build command with arguments
                            cmd = [
                                sys.executable,
                                str(annotator_script),
                                "--raw_dir", str(raw_dir_cls),
                                "--mask_dir", str(mask_dir_cls),
                                "--annotations_file", str(annotations_file),
                                "--classes", ",".join(class_names),
                                "--voxel_z", str(voxel_z),
                                "--voxel_xy", str(voxel_xy),
                            ]

                            # Add predictions file if selected
                            print(f"[DEBUG BFS.py] predictions_file_path = {predictions_file_path}")
                            print(f"[DEBUG BFS.py] cls_view_predictions in session_state = {st.session_state.get('cls_view_predictions', 'NOT_SET')}")
                            if predictions_file_path is not None and predictions_file_path.exists():
                                cmd.extend(["--predictions_file", str(predictions_file_path)])
                                print(f"[DEBUG BFS.py] Adding predictions file: {predictions_file_path}")
                            else:
                                print(f"[DEBUG BFS.py] NOT adding predictions file (path={predictions_file_path}, exists={predictions_file_path.exists() if predictions_file_path else 'N/A'})")

                            # Debug: print command
                            print("[DEBUG BFS.py] Launching annotator with command:")
                            print(f"  {' '.join(cmd)}")
                            print(f"  cwd: {proj_root_cls}")

                            # Launch in background with visible console on Windows
                            # This ensures errors are visible to the user
                            import platform
                            if platform.system() == "Windows":
                                # CREATE_NEW_CONSOLE = 0x10 - creates a new console window
                                subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE)
                            else:
                                subprocess.Popen(cmd)
                            st.success(f"Launched Napari annotator with classes: {', '.join(class_names)}")
                            st.info(f"Annotations will be saved to: {annotations_file}")
                            if predictions_file_path is not None:
                                st.info(f"Predictions loaded from: {predictions_file_path}")

                except Exception as e:
                    st.error(f"Failed to launch Napari annotator: {e}")
                    import traceback
                    st.code(traceback.format_exc())

        st.markdown("---")

        # ========== TRAINING DATA LOADING ==========
        st.markdown("### Training Data")

        col1, col2 = st.columns(2)

        with col1:
            # Features file
            features_dir = proj_root_cls / "FEATURES"
            if features_dir.exists():
                feature_files = list(features_dir.glob("*.csv"))
                if feature_files:
                    feature_file_options = [f.name for f in feature_files]
                    selected_feature_file = st.selectbox(
                        "Features CSV",
                        options=feature_file_options,
                        key="cls_features_file",
                        help="Select the features CSV file from feature extraction"
                    )
                    features_path = features_dir / selected_feature_file
                else:
                    st.warning("No CSV files found in FEATURES directory")
                    features_path = None
            else:
                st.warning("FEATURES directory not found. Run feature extraction first.")
                features_path = None

        with col2:
            # Annotations file
            annotations_dir = proj_root_cls / "annotations"
            annotations_dir.mkdir(exist_ok=True)

            annotation_files = list(annotations_dir.glob("*.json")) + list(annotations_dir.glob("*.csv"))
            if annotation_files:
                annotation_file_options = ["Create New"] + [f.name for f in annotation_files]
            else:
                annotation_file_options = ["Create New"]

            selected_annotation = st.selectbox(
                "Annotations File",
                options=annotation_file_options,
                key="cls_annotations_file",
                help="Select existing annotations or create new"
            )

            if selected_annotation == "Create New":
                annotations_path = None
                new_annotation_name = st.text_input(
                    "New Annotation File Name",
                    value="annotations",
                    key="cls_new_annotation_name"
                )
            else:
                annotations_path = annotations_dir / selected_annotation

        st.markdown("---")

        # ========== MODEL CONFIGURATION ==========
        st.markdown("### Model Configuration")

        # Build list of available classifier options
        classifier_options = []
        if CUML_AVAILABLE:
            classifier_options.append("gpu_random_forest")
        if SKLEARN_AVAILABLE and AVAILABLE_CLASSIFIERS:
            classifier_options.extend(list(AVAILABLE_CLASSIFIERS.keys()))

        if not classifier_options:
            st.error("No classifiers available. Install sklearn (pip install scikit-learn) or cuML for GPU support.")
            model_type = None
        else:
            col1, col2, col3 = st.columns(3)

            with col1:
                model_type = st.selectbox(
                    "Model Type",
                    options=classifier_options,
                    index=0,
                    key="cls_model_type",
                    help="Select classifier algorithm. GPU option uses cuML for faster training."
                )

            with col2:
                cv_folds = st.number_input(
                    "Cross-Validation Folds",
                    min_value=2,
                    max_value=20,
                    value=5,
                    key="cls_cv_folds",
                    help="Number of folds for cross-validation"
                )

            with col3:
                normalize_method = st.selectbox(
                    "Feature Normalization",
                    options=["none", "standard", "robust", "minmax"],
                    index=1,
                    key="cls_normalize",
                    help="Feature normalization method"
                )

            # Show model description
            if model_type == "gpu_random_forest":
                st.caption("ℹ GPU Random Forest - Fast GPU-accelerated classifier using cuML")
            elif model_type in AVAILABLE_CLASSIFIERS:
                st.caption(f"ℹ {AVAILABLE_CLASSIFIERS[model_type]['description']}")

        # ========== SAVE CLASSIFICATION SETTINGS ==========
        if st.button("💾 Save Classification Settings", key="cls_save_settings", help="Save current classification settings to processing_parameters.csv"):
            cls_settings = {
                "cls_model_type": model_type if model_type else "random_forest",
                "cls_cv_folds": str(cv_folds) if 'cv_folds' in locals() else "5",
                "cls_normalize": normalize_method if 'normalize_method' in locals() else "standard",
                "cls_template_type": locals().get('template_selection', "Mitotic Stages (Default)"),
                "cls_custom_classes": ",".join(class_names) if class_names else "",
                "cls_min_confidence": str(locals().get('min_confidence', 0.5)),
                "cls_generate_report": str(locals().get('generate_report', True)),
            }
            # Add model path if a model is selected
            model_path_pred_val = locals().get('model_path_pred')
            if model_path_pred_val is not None:
                cls_settings["cls_model_path"] = str(model_path_pred_val.name)
            # Add annotations path if set
            annotations_path_val = locals().get('annotations_path')
            if annotations_path_val is not None:
                cls_settings["cls_annotations_file"] = str(annotations_path_val.name)
            update_params_in_csv(params_csv_path, cls_settings)
            st.success("Classification settings saved to processing_parameters.csv")

        st.markdown("---")

        # ========== TRAINING ==========
        st.markdown("### Train Classifier")

        col1, col2, col3 = st.columns(3)

        with col1:
            train_button = st.button("🚀 Train Classifier", type="primary", key="cls_train_button")

        with col2:
            generate_report = st.checkbox(
                "Generate Diagnostic Report",
                value=True,
                key="cls_generate_report",
                help="Generate HTML report with confusion matrix and feature importance"
            )

        with col3:
            add_timestamp_model = st.checkbox(
                "Add timestamp to model",
                value=True,
                key="cls_model_add_timestamp",
                help="Append datetime to model filename to prevent overwriting"
            )

        if train_button and model_type is not None:
            if features_path is None or not features_path.exists():
                st.error("Please select a valid features file")
            elif annotations_path is None or not annotations_path.exists():
                st.error("Please select or create annotations first. Use Napari visualization to annotate cells.")
            else:
                with st.spinner("Training classifier..."):
                    try:
                        # Load features - handle case where FeatureLoader may not be available
                        if FeatureLoader is None:
                            st.error("Feature loading requires sklearn. Please install: pip install scikit-learn")
                        else:
                            loader = FeatureLoader.from_csv(features_path)
                            st.write(f"Loaded {len(loader)} samples with {len(loader.feature_columns)} features")

                            # Apply normalization (only if sklearn is available)
                            if normalize_method != "none" and SKLEARN_AVAILABLE:
                                loader.normalize(method=normalize_method)
                            elif normalize_method != "none":
                                st.warning("Normalization requires sklearn - skipping")

                            # Load annotations
                            if str(annotations_path).endswith(".csv"):
                                ann_manager = CellAnnotationManager.load_csv(annotations_path)
                            else:
                                ann_manager = CellAnnotationManager.load(annotations_path)

                            st.write(f"Loaded {len(ann_manager)} annotations")
                            st.write(f"Class distribution: {ann_manager.get_class_counts()}")

                            # Get training data
                            # Show timepoint ranges to help debug
                            ann_df_debug = ann_manager.to_dataframe()
                            feat_min_tp = loader.data['timepoint'].min()
                            feat_max_tp = loader.data['timepoint'].max()
                            ann_min_tp = ann_df_debug['timepoint'].min()
                            ann_max_tp = ann_df_debug['timepoint'].max()
                            if feat_min_tp == 1 and ann_min_tp == 0:
                                st.info(f"Timepoint offset detected: features are 1-based ({feat_min_tp}-{feat_max_tp}), annotations are 0-based ({ann_min_tp}-{ann_max_tp}). Auto-adjusting...")

                            # Show sample of data to help debug join
                            with st.expander("Debug: Sample data for join"):
                                st.write("**Sample features (first 3 rows):**")
                                st.dataframe(loader.data[['track_id', 'timepoint', 'scene_id']].head(3))
                                st.write("**Sample annotations (first 3 rows):**")
                                st.dataframe(ann_df_debug[['track_id', 'timepoint', 'scene_id']].head(3))

                            X, y, sample_ids = loader.get_training_data(ann_manager)

                            if len(X) == 0:
                                st.error("No matching samples found between features and annotations")
                                # Show debug info to help diagnose
                                ann_df = ann_manager.to_dataframe()
                                st.write(f"Features track_id range: {loader.data['track_id'].min()}-{loader.data['track_id'].max()}")
                                st.write(f"Features timepoint range: {loader.data['timepoint'].min()}-{loader.data['timepoint'].max()}")
                                if 'scene_id' in loader.data.columns:
                                    st.write(f"Features scene_ids: {loader.data['scene_id'].unique().tolist()}")
                                if len(ann_df) > 0:
                                    st.write(f"Annotations track_id range: {ann_df['track_id'].min()}-{ann_df['track_id'].max()}")
                                    st.write(f"Annotations timepoint range: {ann_df['timepoint'].min()}-{ann_df['timepoint'].max()}")
                                    if 'scene_id' in ann_df.columns:
                                        st.write(f"Annotations scene_ids: {ann_df['scene_id'].unique().tolist()}")
                            else:
                                # Get class names from loader (in class_id order matching y values)
                                class_names_filtered = loader.get_training_class_names()

                                # Train classifier - GPU or sklearn
                                if model_type == "gpu_random_forest":
                                    # Use cuML GPU classifier
                                    gpu_classifier = LabelClassifier(use_gpu=True, class_names=class_names_filtered)
                                    gpu_classifier.fit(X, y)
                                    y_pred = gpu_classifier.predict(X)

                                    # Calculate metrics manually
                                    import numpy as np
                                    from sklearn.metrics import (
                                        accuracy_score,
                                        balanced_accuracy_score,
                                        f1_score,
                                        precision_score,
                                        recall_score,
                                    )
                                    accuracy = accuracy_score(y, y_pred)
                                    balanced_acc = balanced_accuracy_score(y, y_pred)
                                    # Get unique labels to ensure class names match metrics arrays
                                    unique_labels = np.unique(np.concatenate([y, y_pred]))
                                    precision = precision_score(y, y_pred, labels=unique_labels, average=None, zero_division=0)
                                    recall = recall_score(y, y_pred, labels=unique_labels, average=None, zero_division=0)
                                    f1 = f1_score(y, y_pred, labels=unique_labels, average=None, zero_division=0)
                                    # Map label indices to class names
                                    actual_class_names = [class_names_filtered[i] if i < len(class_names_filtered) else f"Class_{i}" for i in unique_labels]

                                    # Display results
                                    st.success("GPU Training complete!")

                                    col1, col2 = st.columns(2)
                                    with col1:
                                        st.metric("Accuracy", f"{accuracy:.1%}")
                                    with col2:
                                        st.metric("Balanced Accuracy", f"{balanced_acc:.1%}")

                                    # Per-class metrics
                                    st.markdown("#### Per-Class Metrics")
                                    import pandas as pd
                                    metrics_df = pd.DataFrame({
                                        "Class": actual_class_names,
                                        "Precision": precision,
                                        "Recall": recall,
                                        "F1 Score": f1,
                                    })
                                    st.dataframe(metrics_df, hide_index=True)

                                    # Save model with optional timestamp
                                    models_dir = proj_root_cls / "models"
                                    models_dir.mkdir(exist_ok=True)
                                    from datetime import datetime
                                    if add_timestamp_model:
                                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                        model_path = models_dir / f"{model_type}_classifier_{timestamp}.pkl"
                                    else:
                                        model_path = models_dir / f"{model_type}_classifier.pkl"
                                    gpu_classifier.save(model_path)
                                    st.success(f"Model saved to: {model_path}")
                                else:
                                    # Use sklearn ClassifierTrainer
                                    if ClassifierTrainer is None:
                                        st.error("sklearn classifiers require sklearn. Please install: pip install scikit-learn")
                                    else:
                                        trainer = ClassifierTrainer(model_type=model_type)
                                        result = trainer.fit(
                                            X, y,
                                            class_names=class_names_filtered,
                                            feature_names=loader.feature_columns,
                                            cv_folds=cv_folds,
                                        )
                                        # Add source file info to result
                                        result.annotations_file = str(annotations_path)
                                        result.features_file = str(features_path)

                                        # Display results
                                        st.success("Training complete!")

                                        col1, col2, col3 = st.columns(3)
                                        with col1:
                                            st.metric("Accuracy", f"{result.accuracy:.1%}")
                                        with col2:
                                            st.metric("Balanced Accuracy", f"{result.balanced_accuracy:.1%}")
                                        with col3:
                                            if result.cv_scores is not None:
                                                st.metric("CV Accuracy", f"{result.cv_scores.mean():.1%} ± {result.cv_scores.std():.1%}")

                                        # Per-class metrics
                                        st.markdown("#### Per-Class Metrics")
                                        import pandas as pd
                                        # Ensure arrays match - use min length as safety
                                        n_classes = min(
                                            len(result.class_names) if result.class_names else 0,
                                            len(result.precision) if result.precision is not None else 0,
                                            len(result.recall) if result.recall is not None else 0,
                                            len(result.f1) if result.f1 is not None else 0,
                                        )
                                        if n_classes > 0:
                                            metrics_df = pd.DataFrame({
                                                "Class": result.class_names[:n_classes],
                                                "Precision": result.precision[:n_classes],
                                                "Recall": result.recall[:n_classes],
                                                "F1 Score": result.f1[:n_classes],
                                            })
                                            st.dataframe(metrics_df, hide_index=True)
                                        else:
                                            st.warning("No per-class metrics available")

                                        # Save model with optional timestamp
                                        models_dir = proj_root_cls / "models"
                                        models_dir.mkdir(exist_ok=True)
                                        from datetime import datetime
                                        if add_timestamp_model:
                                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                            model_path = models_dir / f"{model_type}_classifier_{timestamp}.pkl"
                                        else:
                                            model_path = models_dir / f"{model_type}_classifier.pkl"
                                        trainer.save(model_path)
                                        st.success(f"Model saved to: {model_path}")

                                        # Generate report
                                        if generate_report and ReportGenerator is not None:
                                            st.markdown("#### Generating Diagnostic Report...")
                                            # Save reports to subfolder named after model file
                                            model_name = model_path.stem  # e.g., "ridge_gpu_classifier_20251218_144628"
                                            reports_dir = proj_root_cls / "reports" / model_name
                                            reports_dir.mkdir(parents=True, exist_ok=True)

                                            generator = ReportGenerator()
                                            report = generator.generate(result)
                                            saved_files = report.save(reports_dir, prefix="report")

                                            st.success(f"Report saved to: {reports_dir}")
                                            for f in saved_files:
                                                st.write(f"  - {f.name}")
                                        elif generate_report:
                                            st.warning("Report generation requires sklearn - skipping")

                    except Exception as e:
                        st.error(f"Training failed: {e}")
                        import traceback
                        st.code(traceback.format_exc())

        st.markdown("---")

        # ========== MODEL MANAGEMENT ==========
        st.markdown("### Model Management")
        st.caption("Save trained models for reuse or load models from other projects")

        models_dir = proj_root_cls / "models"
        models_dir.mkdir(exist_ok=True)

        col_save, col_load = st.columns(2)

        with col_save:
            st.markdown("**Export Model**")
            # List available models to export
            model_files_export = list(models_dir.glob("*.pkl"))
            if model_files_export:
                export_options = [f.name for f in model_files_export]
                model_to_export = st.selectbox(
                    "Select Model to Export",
                    options=export_options,
                    key="cls_export_model_select",
                    help="Choose a trained model to export"
                )

                # Export button with download
                if st.button("📤 Export Model", key="cls_export_model"):
                    export_path = models_dir / model_to_export
                    if export_path.exists():
                        with open(export_path, "rb") as f:
                            model_bytes = f.read()
                        st.download_button(
                            label="💾 Download Model File",
                            data=model_bytes,
                            file_name=model_to_export,
                            mime="application/octet-stream",
                            key="cls_download_model"
                        )
                        st.success(f"Model ready for download: {model_to_export}")
            else:
                st.info("No trained models available to export. Train a classifier first.")

        with col_load:
            st.markdown("**Import Model**")
            uploaded_model = st.file_uploader(
                "Upload Model File (.pkl)",
                type=["pkl"],
                key="cls_import_model_upload",
                help="Upload a previously exported classifier model"
            )

            if uploaded_model is not None:
                import_name = st.text_input(
                    "Save As",
                    value=uploaded_model.name,
                    key="cls_import_model_name",
                    help="Name for the imported model file"
                )

                if st.button("📥 Import Model", key="cls_import_model"):
                    try:
                        import_path = models_dir / import_name
                        with open(import_path, "wb") as f:
                            f.write(uploaded_model.getbuffer())
                        st.success(f"Model imported successfully: {import_path.name}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to import model: {e}")

        st.markdown("---")

        # ========== PREDICTION ==========
        st.markdown("### Apply Predictions")

        # Model selection for prediction - refresh the list
        model_files = list(models_dir.glob("*.pkl"))
        if model_files:
            model_file_options = [f.name for f in model_files]
            selected_model = st.selectbox(
                "Trained Model",
                options=model_file_options,
                key="cls_model_file",
                help="Select a trained model for prediction"
            )
            model_path_pred = models_dir / selected_model
        else:
            st.info("No trained models found. Train a classifier first or import an existing model.")
            model_path_pred = None

        col1, col2 = st.columns(2)

        with col1:
            min_confidence = st.slider(
                "Minimum Confidence",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05,
                key="cls_min_confidence",
                help="Predictions below this threshold are marked as 'uncertain'"
            )

        with col2:
            predict_button = st.button("🔮 Predict All Cells", key="cls_predict_button")

        if predict_button:
            if model_path_pred is None or not model_path_pred.exists():
                st.error("Please select a valid model file")
            elif not features_dir.exists():
                st.error("FEATURES directory not found. Run feature extraction first.")
            else:
                with st.spinner("Generating predictions for all scenes..."):
                    try:
                        from bfs2.classification import BatchClassifier
                        from bfs2.classification.feature_loader import FeatureLoader

                        # Find all feature CSV files in the FEATURES directory
                        all_feature_files = list(features_dir.glob("*.csv"))
                        if not all_feature_files:
                            st.error("No feature CSV files found in FEATURES directory")
                        else:
                            st.info(f"Found {len(all_feature_files)} feature file(s) to process")

                            # Load all feature files together
                            if len(all_feature_files) == 1:
                                # Single file - load directly
                                loader = FeatureLoader.from_csv(all_feature_files[0])
                            else:
                                # Multiple files - use from_multiple_csv to combine with position/scene_id
                                loader = FeatureLoader.from_multiple_csv(
                                    all_feature_files,
                                    position_column="scene_id"  # Add scene_id from filename
                                )

                            st.info(f"Loaded {len(loader.data)} total cells from {len(all_feature_files)} scene(s)")

                            # Check for scene_id column
                            if "scene_id" in loader.data.columns:
                                unique_scenes = loader.data["scene_id"].nunique()
                                st.info(f"Scenes: {unique_scenes}")
                            elif "position" in loader.data.columns:
                                unique_scenes = loader.data["position"].nunique()
                                st.info(f"Positions: {unique_scenes}")

                            trainer = ClassifierTrainer.load(model_path_pred)
                            batch = BatchClassifier(trainer)
                            predictions = batch.predict(loader, min_confidence=min_confidence)

                            # Display summary
                            st.success(f"Generated {len(predictions)} predictions")
                            st.write(f"Mean confidence: {predictions['confidence'].mean():.1%}")

                            # Show scene distribution if available
                            if "scene_id" in predictions.columns:
                                st.markdown("#### Predictions by Scene")
                                scene_counts = predictions.groupby("scene_id").size()
                                st.dataframe(scene_counts.reset_index(name="count"))

                            # Class distribution
                            st.markdown("#### Predicted Class Distribution")
                            class_counts = predictions["predicted_class"].value_counts()
                            st.bar_chart(class_counts)

                            # Save predictions to classifier-named subfolder
                            model_name = model_path_pred.stem  # e.g., "ridge_gpu_classifier_20251218_150610"
                            predictions_dir = proj_root_cls / "classifier_predictions" / model_name
                            predictions_dir.mkdir(parents=True, exist_ok=True)
                            predictions_path = predictions_dir / "predictions.csv"
                            predictions.to_csv(predictions_path, index=False)
                            st.success(f"Predictions saved to: {predictions_path}")

                    except Exception as e:
                        st.error(f"Prediction failed: {e}")
                        import traceback
                        st.code(traceback.format_exc())

# ==================== TAB: POSTPROCESSING ====================

with tabs[6]:
    st.subheader("Postprocessing")
    st.markdown("Convert TIFF folders to OME-Zarr format and copy to network drives.")

    # Import postprocessing modules
    try:
        from bfs2.postprocessing import convert_folder, copy_to_network, generate_manifest
        from bfs2.postprocessing.manifest_generator import scan_zarr_outputs
        POSTPROC_AVAILABLE = True
    except ImportError as e:
        POSTPROC_AVAILABLE = False
        st.error(f"Postprocessing modules not available: {e}")

    if POSTPROC_AVAILABLE:
        # Ensure project_root is a Path object
        proj_root_pp = Path(project_root) if not isinstance(project_root, Path) else project_root

        # Find processing_parameters.csv file with timestamp
        config_dir = proj_root_pp / "configs"
        pp_params_file = None
        if config_dir.exists():
            # Look for timestamped processing_parameters file
            pp_files = sorted(config_dir.glob("processing_parameters_*.csv"), reverse=True)
            if pp_files:
                pp_params_file = str(pp_files[0])  # Most recent
            elif (config_dir / "processing_parameters.csv").exists():
                pp_params_file = str(config_dir / "processing_parameters.csv")

        # ========== Scan for ALL workflow output folders ==========
        # Known workflow output folder patterns
        workflow_folder_patterns = [
            "Raw", "FixedOffsetCorrected", "FixedOffsetCorrected_2d_stitched",
            "FixedOffsetCorrected_2d_stitched_tracked", "Masks", "masks",
            "Segmented", "Tracked", "Features", "roi_viz"
        ]

        tiff_folders = []
        if proj_root_pp.exists():
            for d in proj_root_pp.iterdir():
                if not d.is_dir():
                    continue
                # Skip output directories and special folders
                if d.name in ("ZarrOut", "configs", "logs", "manifests", ".git", "__pycache__"):
                    continue
                if d.name.endswith("_zarr"):  # Skip already converted
                    continue

                # Check if it contains TIFF files directly or in subdirectories
                has_tiffs = (
                    any(d.glob("*.tif")) or
                    any(d.glob("*.tiff")) or
                    any(d.glob("**/*.tif")) or
                    any(d.glob("**/*.tiff"))
                )

                if has_tiffs:
                    # Count files for display
                    tiff_count = len(list(d.glob("**/*.tif"))) + len(list(d.glob("**/*.tiff")))
                    # Determine if it's an image or mask folder
                    is_mask = any(x in d.name.lower() for x in ["mask", "segmented", "tracked"])
                    tiff_folders.append((d.name, tiff_count, is_mask))

        # ========== OME-Zarr Conversion Section ==========
        st.markdown("### OME-Zarr Conversion")

        # Initialize variables with defaults (needed for Run All button even when UI is hidden)
        selected_folders = []
        xy_chunk = int(get_param(params, "pp_xy_chunk", 1024))
        z_chunk = int(get_param(params, "pp_z_chunk", 64))
        compression_level = int(get_param(params, "pp_clevel", 1))
        n_workers = int(get_param(params, "pp_workers", 8))
        n_threads = int(get_param(params, "pp_threads", 8))
        zarr_format_choice = "v2 (napari compatible)"
        # Use voxel_xy_um/voxel_z_um from metadata extraction (no hardcoded defaults)
        voxel_xy_val = get_param(params, "voxel_xy_um", None)
        voxel_z_val = get_param(params, "voxel_z_um", None)
        voxel_xy = float(voxel_xy_val) if voxel_xy_val else None
        voxel_z = float(voxel_z_val) if voxel_z_val else None
        channel_pattern = get_param(params, "pp_channel_pattern", r"_C(\d+)_")
        time_pattern = get_param(params, "pp_time_pattern", r"_T(\d+)")
        overwrite_zarr = False
        output_dir = get_param(params, "pp_output_dir", "ZarrOut")

        if not tiff_folders:
            st.info("No TIFF folders found in project. Load data and run processing first.")
        else:
            # Show available folders with file counts
            st.markdown("**Available TIFF Folders:**")
            for folder_name, count, is_mask in tiff_folders:
                folder_type = "🎭 mask" if is_mask else "🖼️ image"
                st.caption(f"  • {folder_name} ({count} files) - {folder_type}")

            # Folder selection with filtering
            col_filter1, col_filter2 = st.columns(2)
            with col_filter1:
                include_images_conv = st.checkbox("Include image folders", value=True, key="pp_include_images_conv")
            with col_filter2:
                include_masks_conv = st.checkbox("Include mask folders", value=True, key="pp_include_masks_conv")

            # Filter folders based on checkboxes
            filtered_folders = []
            for name, _count, is_mask in tiff_folders:
                if is_mask and include_masks_conv:
                    filtered_folders.append(name)
                elif not is_mask and include_images_conv:
                    filtered_folders.append(name)

            selected_folders = st.multiselect(
                "Select folders to convert",
                options=filtered_folders,
                default=[],
                key="pp_selected_tiff_folders",
                help="Select one or more folders. Each position subfolder will become a separate OME-Zarr file."
            )

            # Conversion parameters
            st.markdown("**Conversion Parameters**")
            col1, col2, col3 = st.columns(3)
            with col1:
                xy_chunk = st.number_input("XY Chunk Size", value=int(get_param(params, "pp_xy_chunk", 1024)),
                                          min_value=64, max_value=4096, step=64, key="pp_xy_chunk")
                z_chunk = st.number_input("Z Chunk Size", value=int(get_param(params, "pp_z_chunk", 64)),
                                         min_value=1, max_value=512, step=1, key="pp_z_chunk")
            with col2:
                compression_level = st.slider("Compression Level", min_value=1, max_value=9,
                                             value=int(get_param(params, "pp_clevel", 1)), key="pp_clevel")
                n_workers = st.number_input("Parallel Workers", value=int(get_param(params, "pp_workers", 8)),
                                           min_value=1, max_value=16, key="pp_workers")
            with col3:
                n_threads = st.number_input("Threads per Worker", value=int(get_param(params, "pp_threads", 8)),
                                           min_value=1, max_value=16, key="pp_threads")
                zarr_format_choice = st.selectbox("Zarr Format", options=["v2 (napari compatible)", "v3 (newer spec)"],
                                                 index=0, key="pp_zarr_format",
                                                 help="v2 uses .zattrs files (napari-ome-zarr compatible). v3 uses zarr.json files (newer spec, limited tool support).")

            # Voxel size parameters - from raw file metadata extraction (no hardcoded defaults)
            st.markdown("**Voxel Size (microns)** — *from raw file metadata*")
            vox_col1, vox_col2 = st.columns(2)
            with vox_col1:
                # Use voxel_xy_um from metadata extraction (no hardcoded defaults)
                pp_voxel_xy_val = get_param(params, "voxel_xy_um", None)
                voxel_xy = st.number_input("XY Voxel Size (µm)",
                                          value=float(pp_voxel_xy_val) if pp_voxel_xy_val else 0.0,
                                          min_value=0.0, max_value=10.0, step=0.01, key="pp_voxel_xy",
                                          help="Auto-populated from raw file metadata in Load Data step")
            with vox_col2:
                # Use voxel_z_um from metadata extraction (no hardcoded defaults)
                pp_voxel_z_val = get_param(params, "voxel_z_um", None)
                voxel_z = st.number_input("Z Voxel Size (µm)",
                                         value=float(pp_voxel_z_val) if pp_voxel_z_val else 0.0,
                                         min_value=0.0, max_value=50.0, step=0.1, key="pp_voxel_z",
                                         help="Auto-populated from raw file metadata in Load Data step")

            # Advanced options
            with st.expander("Advanced Options"):
                channel_pattern = st.text_input("Channel Pattern", value=get_param(params, "pp_channel_pattern", r"_C(\d+)_"),
                                               key="pp_channel_pattern",
                                               help="Regex pattern to extract channel index from filename")
                time_pattern = st.text_input("Timepoint Pattern", value=get_param(params, "pp_time_pattern", r"_T(\d+)"),
                                            key="pp_time_pattern",
                                            help="Regex pattern to extract timepoint from filename")
                overwrite_zarr = st.checkbox("Overwrite existing zarr files", value=False, key="pp_overwrite_zarr")

            # Output directory
            output_dir = st.text_input(
                "Output Directory Name",
                value=get_param(params, "pp_output_dir", "ZarrOut"),
                key="pp_output_dir",
                help="Directory name within project for zarr outputs"
            )

            # Convert button
            if st.button("Convert to OME-Zarr", key="pp_convert_btn", disabled=not selected_folders):
                zarr_output_path = proj_root_pp / output_dir
                zarr_output_path.mkdir(parents=True, exist_ok=True)

                # Determine zarr format version from user selection
                zarr_fmt = 2 if "v2" in zarr_format_choice else 3

                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                output_area = st.empty()
                output_lines = []

                def update_progress(current, total, message):
                    progress_bar.progress(current / total if total > 0 else 0)
                    status_text.text(message)

                def output_callback(msg):
                    output_lines.append(msg)
                    output_area.code("\n".join(output_lines[-20:]))  # Show last 20 lines

                total_folders = len(selected_folders)
                for idx, folder_name in enumerate(selected_folders, 1):
                    input_path = proj_root_pp / folder_name
                    folder_output = zarr_output_path / folder_name

                    status_text.text(f"Converting {folder_name} ({idx}/{total_folders})...")
                    output_callback(f"\n=== Converting: {folder_name} ===")

                    try:
                        result = convert_folder(
                            input_dir=str(input_path),
                            output_dir=str(folder_output),
                            xy_chunk=xy_chunk,
                            z_chunk=z_chunk,
                            clevel=compression_level,
                            threads=n_threads,
                            workers=n_workers,
                            channel_regex=channel_pattern,
                            time_regex=time_pattern,
                            overwrite=overwrite_zarr,
                            preserve_structure=True,
                            voxel_xy_um=voxel_xy,
                            voxel_z_um=voxel_z,
                            zarr_format=zarr_fmt,
                            progress_callback=lambda c, t, m, idx=idx: update_progress((idx-1)/total_folders + c/(t*total_folders), 1, m),
                            output_callback=output_callback,
                        )
                        output_callback(f"Converted {result.get('success', 0)} positions")
                    except Exception as e:
                        output_callback(f"ERROR: {e}")
                        st.error(f"Failed to convert {folder_name}: {e}")

                progress_bar.progress(1.0)
                status_text.text("Conversion complete!")
                st.success(f"OME-Zarr files saved to: {zarr_output_path}")

        st.markdown("---")

        # ========== Network Copy & Manifest Section ==========
        st.markdown("### Network Copy & Manifest Generation")

        # Scan for existing zarr outputs - look in ZarrOut and its subdirectories
        available_zarr_dirs = []
        zarr_out_root = proj_root_pp / "ZarrOut"

        if zarr_out_root.exists():
            # Check ZarrOut subdirectories (e.g., ZarrOut/Raw, ZarrOut/FixedOffsetCorrected)
            for subdir in zarr_out_root.iterdir():
                if subdir.is_dir() and not subdir.name.startswith("."):
                    zarr_files = list(subdir.glob("*.zarr"))
                    if zarr_files:
                        # Determine if it's a mask folder
                        is_mask = any(x in subdir.name.lower() for x in ["mask", "segmented", "tracked"])
                        available_zarr_dirs.append((subdir.name, len(zarr_files), is_mask))

        # Show existing zarr outputs if any
        selected_zarr_dirs = []
        if available_zarr_dirs:
            st.markdown("**Available Zarr Directories:**")
            for dir_name, count, is_mask in available_zarr_dirs:
                folder_type = "🎭 mask" if is_mask else "🖼️ image"
                st.caption(f"  • {dir_name}: {count} zarr file(s) - {folder_type}")

            # Filter checkboxes
            col_filt1, col_filt2 = st.columns(2)
            with col_filt1:
                include_images_net = st.checkbox("Include image zarrs", value=True, key="pp_include_images")
            with col_filt2:
                include_masks_net = st.checkbox("Include mask zarrs", value=True, key="pp_include_masks")

            # Filter based on checkboxes
            filtered_zarr_dirs = []
            for name, _count, is_mask in available_zarr_dirs:
                if is_mask and include_masks_net:
                    filtered_zarr_dirs.append(name)
                elif not is_mask and include_images_net:
                    filtered_zarr_dirs.append(name)

            # Select directories
            selected_zarr_dirs = st.multiselect(
                "Select directories to copy/manifest",
                options=filtered_zarr_dirs,
                default=[],
                key="pp_selected_zarr_dirs"
            )
        else:
            st.info("No OME-Zarr outputs found yet. Use 'Convert to OME-Zarr' or 'Run All Postprocessing' to create them.")

        st.markdown("---")

        # Network path configuration (always visible)
        st.markdown("**Network Destination**")
        network_path = st.text_input(
            "Network Base Path",
            value=get_param(params, "pp_network_path", ""),
            key="pp_network_path",
            placeholder="//allen/aics/lumenoid/bfs_workflow_outputs/converted_zarrs",
            help="UNC path for zarr destination. Subfolders will be preserved (e.g., .../converted_zarrs/Raw)"
        )

        manifest_output_base = st.text_input(
            "Manifest Output Path",
            value=get_param(params, "pp_manifest_output_path", "//allen/aics/lumenoid/bfs_workflow_outputs/manifests"),
            key="pp_manifest_output_path",
            placeholder="//allen/aics/lumenoid/bfs_workflow_outputs/manifests",
            help="Path where manifest files will be saved"
        )

        col_net1, col_net2 = st.columns(2)
        with col_net1:
            overwrite_existing = st.checkbox("Overwrite existing files", value=False, key="pp_overwrite")
            copy_workers = st.number_input(
                "Copy Workers (threads)",
                value=int(get_param(params, "pp_copy_workers", 8)),
                min_value=1,
                max_value=32,
                key="pp_copy_workers",
                help="Parallel threads for network copy. 8-16 for 10Gbit, 4-8 for 1Gbit"
            )
        with col_net2:
            manifest_format = st.selectbox("Manifest Format", ["yaml", "csv"], key="pp_manifest_format")
            manifest_name = st.text_input("Manifest Name (short descriptor)",
                                         value=get_param(params, "pp_manifest_name", proj_root_pp.name),
                                         key="pp_manifest_name",
                                         help="Short descriptive name for the output data type")

        # Action buttons - always visible
        col_btn1, col_btn2, col_btn3 = st.columns(3)

        with col_btn1:
            # Copy to Network - requires existing zarrs
            copy_enabled = bool(selected_zarr_dirs and network_path)
            if st.button("📤 Copy to Network", key="pp_copy_btn", disabled=not copy_enabled,
                        help="Copy existing zarr outputs to network (requires zarr outputs)"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                output_area = st.empty()
                output_lines = []

                def output_cb(msg):
                    output_lines.append(msg)
                    output_area.code("\n".join(output_lines[-15:]))

                total_dirs = len(selected_zarr_dirs)
                for idx, dir_name in enumerate(selected_zarr_dirs, 1):
                    source_dir = zarr_out_root / dir_name
                    # Preserve folder structure in network path
                    dest_dir = Path(network_path) / dir_name

                    output_cb(f"\n=== Copying {dir_name} to {dest_dir} ===")

                    try:
                        result = copy_to_network(
                            source_dir=str(source_dir),
                            network_path=str(dest_dir),
                            overwrite=overwrite_existing,
                            n_workers=copy_workers,
                            progress_callback=lambda c, t, m, idx=idx: progress_bar.progress((idx-1+c/t)/total_dirs if t > 0 else 0),
                            output_callback=output_cb,
                        )
                        if result["status"] == "completed":
                            output_cb(f"Copied {result['success']}/{result['total']} files")
                    except Exception as e:
                        output_cb(f"ERROR: {e}")
                        st.error(f"Copy failed: {e}")

                progress_bar.progress(1.0)
                status_text.text("Copy complete!")
                st.success("Network copy complete!")

        with col_btn2:
            # Generate Manifest - requires existing zarrs
            manifest_enabled = bool(selected_zarr_dirs)
            if st.button("📋 Generate Manifest", key="pp_gen_manifest_btn", disabled=not manifest_enabled,
                        help="Generate manifests for existing zarr outputs"):
                try:
                    # Build pixel metadata from params
                    pixel_metadata = {
                        "voxel_xy_um": float(get_param(params, "voxel_xy_um", voxel_xy)),
                        "voxel_z_um": float(get_param(params, "voxel_z_um", voxel_z)),
                    }

                    # Build conversion parameters
                    conv_params = {
                        "xy_chunk": xy_chunk,
                        "z_chunk": z_chunk,
                        "clevel": compression_level,
                        "workers": n_workers,
                        "threads": n_threads,
                    }

                    # Generate manifest for each selected directory
                    for dir_name in selected_zarr_dirs:
                        dir_path = zarr_out_root / dir_name
                        items = scan_zarr_outputs(str(dir_path), recursive=True)

                        if items:
                            # Use network path if provided, otherwise local
                            network_base = f"{network_path}/{dir_name}" if network_path else None

                            # Output path with manifest name + folder name
                            output_file = Path(manifest_output_base) / f"{manifest_name}_{dir_name}"

                            manifest_path = generate_manifest(
                                zarr_items=items,
                                output_path=str(output_file),
                                format=manifest_format,
                                network_base_path=network_base,
                                manifest_name=f"{manifest_name}_{dir_name}",
                                workflow_name="BFS2 Pipeline",
                                parameters=conv_params,
                                pixel_metadata=pixel_metadata,
                                processing_params_file=pp_params_file,
                                add_timestamp=True,
                            )
                            st.success(f"Manifest generated: {manifest_path}")

                            # Show preview
                            with open(manifest_path) as f:
                                content = f.read()
                            st.code(content[:2000] + ("..." if len(content) > 2000 else ""), language=manifest_format)

                except Exception as e:
                    st.error(f"Manifest generation failed: {e}")
                    import traceback
                    st.code(traceback.format_exc())

        with col_btn3:
            # Run All Postprocessing - only requires TIFF folders selected
            # Network copy and manifest steps are optional (skipped if paths not provided)
            run_all_enabled = bool(selected_folders)
            if st.button("🚀 Run All Postprocessing", key="pp_run_all_btn", disabled=not run_all_enabled,
                        help="Convert TIFF folders to OME-Zarr, then optionally copy to network and generate manifests"):
                progress_bar = st.progress(0)
                status_text = st.empty()
                output_area = st.empty()
                output_lines = []

                def output_cb(msg):
                    output_lines.append(msg)
                    output_area.code("\n".join(output_lines[-20:]))

                total_folders = len(selected_folders)

                # ========== STEP 1: Convert TIFF folders to OME-Zarr ==========
                output_cb("=" * 50)
                output_cb("STEP 1: Converting to OME-Zarr")
                output_cb("=" * 50)

                zarr_output_path = proj_root_pp / output_dir
                zarr_output_path.mkdir(parents=True, exist_ok=True)

                # Determine zarr format version from user selection
                zarr_fmt = 2 if "v2" in zarr_format_choice else 3

                for idx, folder_name in enumerate(selected_folders, 1):
                    input_path = proj_root_pp / folder_name
                    folder_output = zarr_output_path / folder_name

                    status_text.text(f"Converting {folder_name} ({idx}/{total_folders})...")
                    output_cb(f"\n=== Converting: {folder_name} ===")

                    try:
                        result = convert_folder(
                            input_dir=str(input_path),
                            output_dir=str(folder_output),
                            xy_chunk=xy_chunk,
                            z_chunk=z_chunk,
                            clevel=compression_level,
                            threads=n_threads,
                            workers=n_workers,
                            channel_regex=channel_pattern,
                            time_regex=time_pattern,
                            overwrite=overwrite_zarr,
                            preserve_structure=True,
                            voxel_xy_um=voxel_xy,
                            voxel_z_um=voxel_z,
                            zarr_format=zarr_fmt,
                            progress_callback=lambda c, t, m, idx=idx: progress_bar.progress((idx-1+c/t)/(total_folders*3) if t > 0 else 0),
                            output_callback=output_cb,
                        )
                        output_cb(f"Converted {result.get('success', 0)} positions")
                    except Exception as e:
                        output_cb(f"ERROR converting {folder_name}: {e}")

                # Use the newly created output path for subsequent steps
                run_all_zarr_root = zarr_output_path

                # Determine which optional steps to run
                do_network_copy = bool(network_path)
                do_manifest = bool(manifest_output_base)

                # Calculate progress steps (conversion always runs)
                n_steps = 1 + (1 if do_network_copy else 0) + (1 if do_manifest else 0)

                # ========== STEP 2: Copy all to network (optional) ==========
                if do_network_copy:
                    output_cb("\n" + "=" * 50)
                    output_cb("STEP 2: Copying to Network")
                    output_cb("=" * 50)

                    for idx, folder_name in enumerate(selected_folders, 1):
                        source_dir = run_all_zarr_root / folder_name
                        dest_dir = Path(network_path) / folder_name

                        status_text.text(f"Copying {folder_name} ({idx}/{total_folders})...")
                        output_cb(f"\n=== Copying {folder_name} ===")

                        try:
                            result = copy_to_network(
                                source_dir=str(source_dir),
                                network_path=str(dest_dir),
                                overwrite=overwrite_existing,
                                n_workers=copy_workers,
                                progress_callback=lambda c, t, m, idx=idx: progress_bar.progress((1/n_steps) + (idx-1+c/t)/(total_folders*n_steps) if t > 0 else 0),
                                output_callback=output_cb,
                            )
                            if result["status"] == "completed":
                                output_cb(f"Copied {result['success']}/{result['total']} files")
                        except Exception as e:
                            output_cb(f"ERROR copying {folder_name}: {e}")
                else:
                    output_cb("\n" + "=" * 50)
                    output_cb("STEP 2: Skipping network copy (no network path provided)")
                    output_cb("=" * 50)

                # ========== STEP 3: Generate manifests (optional) ==========
                if do_manifest:
                    output_cb("\n" + "=" * 50)
                    output_cb(f"STEP {2 if not do_network_copy else 3}: Generating Manifests")
                    output_cb("=" * 50)

                    pixel_metadata = {
                        "voxel_xy_um": float(get_param(params, "voxel_xy_um", voxel_xy)),
                        "voxel_z_um": float(get_param(params, "voxel_z_um", voxel_z)),
                    }
                    conv_params = {
                        "xy_chunk": xy_chunk,
                        "z_chunk": z_chunk,
                        "clevel": compression_level,
                        "workers": n_workers,
                        "threads": n_threads,
                        "zarr_format": zarr_fmt,
                    }

                    for idx, folder_name in enumerate(selected_folders, 1):
                        status_text.text(f"Generating manifest for {folder_name} ({idx}/{total_folders})...")
                        step_offset = (1 + (1 if do_network_copy else 0)) / n_steps
                        progress_bar.progress(step_offset + idx/(total_folders*n_steps))

                        try:
                            dir_path = run_all_zarr_root / folder_name
                            items = scan_zarr_outputs(str(dir_path), recursive=True)

                            if items:
                                network_base = f"{network_path}/{folder_name}" if network_path else None
                                output_file = Path(manifest_output_base) / f"{manifest_name}_{folder_name}"

                                manifest_path = generate_manifest(
                                    zarr_items=items,
                                    output_path=str(output_file),
                                    format=manifest_format,
                                    network_base_path=network_base,
                                    manifest_name=f"{manifest_name}_{folder_name}",
                                    workflow_name="BFS2 Pipeline",
                                    parameters=conv_params,
                                    pixel_metadata=pixel_metadata,
                                    processing_params_file=pp_params_file,
                                    add_timestamp=True,
                                )
                                output_cb(f"Generated: {manifest_path}")
                        except Exception as e:
                            output_cb(f"ERROR generating manifest for {folder_name}: {e}")
                else:
                    output_cb("\n" + "=" * 50)
                    output_cb("Skipping manifest generation (no manifest output path provided)")
                    output_cb("=" * 50)

                progress_bar.progress(1.0)
                status_text.text("All postprocessing complete!")

                # Build completion message based on what was done
                completed_steps = ["Converted to OME-Zarr"]
                if do_network_copy:
                    completed_steps.append("copied to network")
                if do_manifest:
                    completed_steps.append("manifests generated")
                st.success(f"Postprocessing complete! {', '.join(completed_steps)}.")

        st.markdown("---")

        # ========== Save Postprocessing Settings ==========
        st.markdown("### Save Settings")

        if st.button("💾 Save Postprocessing Settings", key="pp_save_settings_btn"):
            pp_updates = {
                "pp_xy_chunk": str(xy_chunk) if 'xy_chunk' in dir() else "1024",
                "pp_z_chunk": str(z_chunk) if 'z_chunk' in dir() else "64",
                "pp_clevel": str(compression_level) if 'compression_level' in dir() else "1",
                "pp_workers": str(n_workers) if 'n_workers' in dir() else "8",
                "pp_threads": str(n_threads) if 'n_threads' in dir() else "8",
                "pp_output_dir": output_dir if 'output_dir' in dir() else "ZarrOut",
                "pp_channel_pattern": channel_pattern if 'channel_pattern' in dir() else r"_C(\d+)_",
                "pp_time_pattern": time_pattern if 'time_pattern' in dir() else r"_T(\d+)",
                "pp_network_path": network_path if 'network_path' in dir() else "",
                "pp_manifest_output_path": manifest_output_base if 'manifest_output_base' in dir() else "",
                "pp_manifest_name": manifest_name if 'manifest_name' in dir() else "",
                "pp_copy_workers": str(copy_workers) if 'copy_workers' in dir() else "8",
            }
            params = update_params_csv(params_csv_path, pp_updates, stage_hint="postprocessing")
            st.success("Postprocessing settings saved to processing_parameters.csv")


# ==================== TAB: VISUALIZE ====================

with tabs[7]:
    st.subheader("Visualize")

    # Handle select all/clear all flags BEFORE any widgets are created
    if st.session_state.get('_select_all_positions'):
        del st.session_state['_select_all_positions']
        st.session_state['selected_positions_view'] = st.session_state.get('discovered_positions', [])
    if st.session_state.get('_clear_all_positions'):
        del st.session_state['_clear_all_positions']
        st.session_state['selected_positions_view'] = []

    # Ensure project_root is a Path object for this tab
    proj_root_path = Path(project_root) if not isinstance(project_root, Path) else project_root

    # Scan for all available preprocessing directories (image sources)
    available_preproc_dirs = scan_preprocessing_directories(proj_root_path)
    # Also check for Raw directory
    raw_path = proj_root_path / "Raw"
    if raw_path.exists() and ("Raw (no preprocessing)", "Raw") not in available_preproc_dirs:
        available_preproc_dirs.insert(0, ("Raw (no preprocessing)", "Raw"))

    # Scan for all available mask directories (segmentation outputs)
    available_mask_dirs = scan_segment_directories(proj_root_path)
    # Also check for TRACK directory
    track_path = proj_root_path / "TRACK"
    if track_path.exists():
        available_mask_dirs.insert(0, ("Tracked Masks", "TRACK"))
    # Also check for legacy "segment" directory
    seg_path = proj_root_path / "segment"
    if seg_path.exists():
        available_mask_dirs.append(("Legacy Segment", "segment"))

    # Display detected directories with selection
    st.markdown("### Directory Selection")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Image Source**")
        if available_preproc_dirs:
            # Create options dict for selectbox
            preproc_options = dict(available_preproc_dirs)
            selected_preproc_display = st.selectbox(
                "Select image directory",
                options=list(preproc_options.keys()),
                key="viz_preproc_select",
                help="Select which preprocessing output to use for images"
            )
            default_raw_dir = str(proj_root_path / preproc_options[selected_preproc_display])
            st.success(f"✓ `{preproc_options[selected_preproc_display]}`")
        else:
            st.error("✗ No image directories found")
            st.caption("Expected directories like: Raw, FixedOffsetCorrected, BROffsetCorrected, etc.")
            default_raw_dir = get_param(params, "raw", "")

    with col2:
        st.markdown("**Mask Source**")
        if available_mask_dirs:
            # Create options dict for selectbox
            mask_options = dict(available_mask_dirs)
            selected_mask_display = st.selectbox(
                "Select mask directory",
                options=list(mask_options.keys()),
                key="viz_mask_select",
                help="Select which segmentation/tracking output to use for masks"
            )
            default_mask_dir = str(proj_root_path / mask_options[selected_mask_display])
            st.success(f"✓ `{mask_options[selected_mask_display]}`")
        else:
            st.error("✗ No mask directories found")
            st.caption("Expected directories like: TRACK, *_2d_stitched, *_3d_flows, etc.")
            default_mask_dir = ""

    st.markdown("---")
    st.markdown("### Position Selection")

    col1, col2 = st.columns([1, 3])

    with col1:
        if st.button("Discover Positions", key="discover_positions_btn"):
            if os.path.exists(default_mask_dir):
                try:
                    discovered_positions = discover_positions(default_mask_dir)
                    st.session_state['discovered_positions'] = discovered_positions
                    st.success(f"Found {len(discovered_positions)} position(s)")
                except Exception as e:
                    st.error(f"Failed to discover positions: {e}")
            else:
                st.error("Mask directory does not exist")

    with col2:
        # Initialize discovered positions in session state if not present
        if 'discovered_positions' not in st.session_state:
            st.session_state['discovered_positions'] = []

        if st.session_state['discovered_positions']:
            st.info(f"Available: {', '.join(st.session_state['discovered_positions'][:3])}" +
                   (f" ... ({len(st.session_state['discovered_positions'])} total)"
                    if len(st.session_state['discovered_positions']) > 3 else ""))

    # Initialize selected positions if not set (default to all discovered)
    if 'selected_positions_view' not in st.session_state:
        st.session_state['selected_positions_view'] = st.session_state.get('discovered_positions', [])

    # Position multiselect (without default - Streamlit manages via key)
    selected_positions = st.multiselect(
        "Select Positions to Load",
        options=st.session_state.get('discovered_positions', []),
        key="selected_positions_view",
        help="Select which positions to load into Napari. Use the position selector in Napari to toggle between them."
    )

    # Quick select buttons - AFTER multiselect, use callback pattern
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Select All Positions", key="select_all_pos"):
            # Set a flag to select all on next rerun
            st.session_state['_select_all_positions'] = True
            st.rerun()
    with col2:
        if st.button("Clear All Positions", key="clear_all_pos"):
            # Set a flag to clear all on next rerun
            st.session_state['_clear_all_positions'] = True
            st.rerun()

    st.markdown("---")
    st.markdown("### Channel Selection")

    col1, col2 = st.columns([1, 3])

    with col1:
        if st.button("Discover Channels", key="discover_channels_btn"):
            if os.path.exists(default_raw_dir) and os.path.exists(default_mask_dir):
                try:
                    # Use first selected position or None for all
                    sample_pos = selected_positions[0] if selected_positions else None
                    img_channels, mask_channels = discover_channels(default_raw_dir, default_mask_dir, sample_pos)
                    st.session_state['discovered_img_channels'] = img_channels
                    st.session_state['discovered_mask_channels'] = mask_channels
                    st.success(f"Found {len(img_channels)} image channel(s), {len(mask_channels)} mask channel(s)")
                except Exception as e:
                    st.error(f"Failed to discover channels: {e}")
            else:
                st.error("Raw or mask directory does not exist")

    with col2:
        # Display discovered channels
        if 'discovered_img_channels' in st.session_state:
            st.info(f"Image channels: {st.session_state['discovered_img_channels']}, "
                   f"Mask channels: {st.session_state['discovered_mask_channels']}")

    # Channel multiselects
    col1, col2 = st.columns(2)

    with col1:
        selected_img_channels = st.multiselect(
            "Image Channels",
            options=st.session_state.get('discovered_img_channels', []),
            default=st.session_state.get('discovered_img_channels', []),
            key="selected_img_channels_view",
            help="Select which image channels to load as separate layers in Napari"
        )

    with col2:
        selected_mask_channels = st.multiselect(
            "Mask Channels",
            options=st.session_state.get('discovered_mask_channels', []),
            default=st.session_state.get('discovered_mask_channels', []),
            key="selected_mask_channels_view",
            help="Select which mask channels to load as separate layers in Napari"
        )

    # Manual override
    with st.expander("Manual Channel Override"):
        manual_img_channels = st.text_input(
            "Manual Image Channels (comma-separated)",
            value="",
            key="manual_img_channels",
            help="e.g., 0,1,2"
        )
        manual_mask_channels = st.text_input(
            "Manual Mask Channels (comma-separated)",
            value="",
            key="manual_mask_channels",
            help="e.g., 0,1"
        )

    st.markdown("---")

    # Determine final channel selections
    final_img_channels = selected_img_channels
    final_mask_channels = selected_mask_channels

    # Override with manual input if provided
    if manual_img_channels.strip():
        try:
            final_img_channels = [int(c.strip()) for c in manual_img_channels.split(',')]
            st.info(f"Using manual image channels: {final_img_channels}")
        except ValueError:
            st.error("Invalid manual image channels format")

    if manual_mask_channels.strip():
        try:
            final_mask_channels = [int(c.strip()) for c in manual_mask_channels.split(',')]
            st.info(f"Using manual mask channels: {final_mask_channels}")
        except ValueError:
            st.error("Invalid manual mask channels format")

    # Display summary
    st.markdown("### Launch Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Positions:** {len(selected_positions)}")
        st.write(f"**Image Channels:** {final_img_channels if final_img_channels else 'All'}")
    with col2:
        st.write(f"**Mask Channels:** {final_mask_channels if final_mask_channels else 'All'}")

    if st.button("Launch Napari Viewer", type="primary"):
        if not os.path.exists(default_raw_dir) or not os.path.exists(default_mask_dir):
            st.error("Cannot launch Napari: Required directories not found")
        elif not selected_positions:
            st.warning("No positions selected. Launching with all available positions.")
            launch_napari_viewer(
                default_raw_dir,
                default_mask_dir,
                positions=None,
                image_channels=final_img_channels if final_img_channels else None,
                mask_channels=final_mask_channels if final_mask_channels else None
            )
        else:
            launch_napari_viewer(
                default_raw_dir,
                default_mask_dir,
                positions=selected_positions,
                image_channels=final_img_channels if final_img_channels else None,
                mask_channels=final_mask_channels if final_mask_channels else None
            )

# ==================== TAB: PIPELINE ====================

with tabs[8]:
    st.subheader("Sequential Pipeline Execution")

    st.markdown("Select stages to run:")

    col1, col2, col3 = st.columns(3)

    with col1:
        run_preprocess = st.checkbox(
            "Preprocess (BR → Atten → Denoise)",
            value=get_param(params, "pipeline_run_preprocess", True),
            key="pipeline_preprocess"
        )
        run_segment = st.checkbox(
            "Segment",
            value=get_param(params, "pipeline_run_segment", True),
            key="pipeline_segment"
        )

    with col2:
        # Pipeline order: Features → Classify → Track
        # Classification runs before tracking to enable classification-assisted tracking
        run_features = st.checkbox(
            "Features",
            value=get_param(params, "pipeline_run_features", True),
            key="pipeline_features"
        )
        run_classify = st.checkbox(
            "Classify",
            value=get_param(params, "pipeline_run_classify", False),
            key="pipeline_classify",
            help="Apply trained classifier to all cells (requires trained model). Runs before Track."
        )
        run_track = st.checkbox(
            "Track",
            value=get_param(params, "pipeline_run_track", True),
            key="pipeline_track",
            help="Track objects across timepoints. Can use classification output."
        )

    with col3:
        run_postprocess = st.checkbox(
            "Postprocess (OME-Zarr)",
            value=get_param(params, "pipeline_run_postprocess", False),
            key="pipeline_postprocess"
        )
        # Sub-options for postprocessing (indented under main checkbox)
        if run_postprocess:
            with st.container():
                st.caption("Postprocess options:")
                # Initialize session state with defaults from params (only if not already set)
                st.session_state.setdefault("pipeline_pp_convert", get_param(params, "pipeline_postprocess_convert", True))
                st.session_state.setdefault("pipeline_pp_network_copy", get_param(params, "pipeline_postprocess_network_copy", False))
                st.session_state.setdefault("pipeline_pp_manifest", get_param(params, "pipeline_postprocess_manifest", False))

                pp_convert = st.checkbox(
                    "Convert to OME-Zarr",
                    key="pipeline_pp_convert"
                )
                pp_network_copy = st.checkbox(
                    "Copy to network",
                    key="pipeline_pp_network_copy"
                )
                pp_manifest = st.checkbox(
                    "Generate manifest",
                    key="pipeline_pp_manifest"
                )
        else:
            # Default values when postprocess is unchecked
            pp_convert = get_param(params, "pipeline_postprocess_convert", True)
            pp_network_copy = get_param(params, "pipeline_postprocess_network_copy", False)
            pp_manifest = get_param(params, "pipeline_postprocess_manifest", False)
        run_visualize = st.checkbox(
            "Visualize",
            value=get_param(params, "pipeline_run_visualize", False),
            key="pipeline_visualize"
        )

    # Save Pipeline Settings button
    if st.button("💾 Save Pipeline Settings"):
        pipeline_updates = {
            "pipeline_run_preprocess": str(run_preprocess),
            "pipeline_run_segment": str(run_segment),
            "pipeline_run_track": str(run_track),
            "pipeline_run_features": str(run_features),
            "pipeline_run_classify": str(run_classify),
            "pipeline_run_postprocess": str(run_postprocess),
            "pipeline_postprocess_convert": str(pp_convert),
            "pipeline_postprocess_network_copy": str(pp_network_copy),
            "pipeline_postprocess_manifest": str(pp_manifest),
            "pipeline_run_visualize": str(run_visualize),
        }
        params = update_params_csv(params_csv_path, pipeline_updates, stage_hint="pipeline")
        st.success(f"Saved pipeline settings to {params_csv_path}")

    st.markdown("---")

    if st.button("▶ Run Pipeline", type="primary", width='stretch'):
        # Auto-save pipeline settings to CSV before running
        st.write("Auto-saving pipeline settings...")
        pipeline_updates = {
            "pipeline_run_preprocess": str(run_preprocess),
            "pipeline_run_segment": str(run_segment),
            "pipeline_run_track": str(run_track),
            "pipeline_run_features": str(run_features),
            "pipeline_run_classify": str(run_classify),
            "pipeline_run_postprocess": str(run_postprocess),
            "pipeline_postprocess_convert": str(pp_convert),
            "pipeline_postprocess_network_copy": str(pp_network_copy),
            "pipeline_postprocess_manifest": str(pp_manifest),
            "pipeline_run_visualize": str(run_visualize),
        }
        params = update_params_csv(params_csv_path, pipeline_updates, stage_hint="pipeline")

        # Use updated params for pipeline execution
        temp_params = params.copy()

        # Check if we're in CSV batch mode
        input_mode = st.session_state.get('input_mode', 'Single Path')
        dataset_paths = st.session_state.get('dataset_paths', None)

        # Validate inputs based on mode
        raw = None
        if input_mode == "Single Path":
            raw = get_param(params, "raw", "")
            # Check if path exists locally or is a URL
            if not raw or not (is_url_path(raw) or safe_path_exists(raw)):
                st.error("Valid raw input path required")
                st.stop()
        elif input_mode == "CSV File of Paths":
            if dataset_paths is None or len(dataset_paths) == 0:
                st.error("No dataset paths loaded. Please upload a CSV file in the Load Data tab.")
                st.stop()
        else:
            st.error("Invalid input mode")
            st.stop()

        # Create progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        output_container = st.container()

        # Streamlit callbacks for progress and status
        def progress_callback(stage, total_stages, message):
            progress_bar.progress((stage + 1) / total_stages)
            status_text.markdown(f"**Stage {stage + 1}/{total_stages}: {message}**")

        def output_callback(message):
            # Suppress detailed output in GUI (handled by underlying functions)
            pass

        # Run pipeline using shared headless function
        try:
            result = run_pipeline_headless(
                params=temp_params,
                project_root=project_root,
                dataset_paths=dataset_paths if input_mode == "CSV File of Paths" else None,
                raw_path=raw if input_mode == "Single Path" else None,
                progress_callback=progress_callback,
                output_callback=output_callback,
                log_file=None
            )

            # Extract outputs from result
            denoise_output = result['outputs'].get('denoise_output')
            seg_output = result['outputs'].get('seg_output')
            track_output = result['outputs'].get('track_output')
            feat_output = result['outputs'].get('feat_output')
            batch_logger = result.get('batch_logger')

            # Check if pipeline succeeded
            if result['success']:
                status_text.markdown("**Pipeline Complete!**")
                st.balloons()

                # Summary
                st.success("All selected stages completed successfully")
                st.markdown("### Output Summary")

                # Show batch processing results if applicable
                if batch_logger is not None:
                    st.markdown("#### Batch Processing Results")
                    st.code(batch_logger.get_summary())

                    # Offer log download
                    if batch_logger.log_file.exists():
                        with open(batch_logger.log_file) as f:
                            log_data = f.read()
                        st.download_button(
                            label="Download Batch Processing Log",
                            data=log_data,
                            file_name=batch_logger.log_file.name,
                            mime="text/csv"
                        )

                if denoise_output:
                    st.markdown(f"- **Denoise**: `{denoise_output}`")
                if seg_output:
                    st.markdown(f"- **Segment**: `{seg_output}`")
                if track_output:
                    st.markdown(f"- **Track**: `{track_output}`")
                if feat_output:
                    st.markdown(f"- **Features**: `{feat_output}`")
            else:
                # Pipeline failed
                status_text.markdown("**Pipeline Failed!**")
                st.error("Pipeline execution failed. See errors below:")
                for error in result['errors']:
                    st.error(f"  - {error}")

        except Exception as e:
            status_text.markdown("**Unexpected Error!**")
            st.error(f"Pipeline failed with unexpected error: {e}")
            import traceback
            st.code(traceback.format_exc())

# ==================== FOOTER ====================

st.markdown("---")
st.caption(f"BFS 2.0 Pipeline | Project: {project_root}")


# ==================== CLI ENTRY POINT ====================

if __name__ == "__main__":
    """
    Entry point that supports both CLI and Streamlit modes.

    - CLI mode: python BFS.py <params.csv> <paths.csv> [--log-file <path>]
    - GUI mode: streamlit run BFS.py
    """
    import sys

    # Check if arguments provided (CLI mode)
    # Streamlit passes special arguments starting with '--'
    if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
        # CLI mode detected - delegate to CLI handler
        try:
            from BFS_cli import main
            main()
        except ImportError:
            print("ERROR: BFS_cli.py not found. Please ensure it's in the same directory as BFS.py")
            sys.exit(1)
    else:
        # Streamlit mode - execution handled by Streamlit itself
        # This block is reached when run via: streamlit run BFS.py
        pass
