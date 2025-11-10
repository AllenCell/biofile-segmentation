#!/usr/bin/env python
"""
BFS 2.0: Refactored Streamlit Application

Complete 3D nuclei segmentation pipeline with all stages:
- Load Data (file selection, scene/timepoint selection)
- Denoise (Cellpose 3 subprocess in separate conda env)
- Segment (Cellpose 4 with full parameter support)
- Track (GPU-accelerated nucleus tracking)
- Features (GPU measurements)
- Visualize (Napari viewer)

Sequential pipeline execution with progress tracking and error handling.
"""

import os
import sys
import subprocess
import importlib
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, Dict, List, Any

import streamlit as st
import pandas as pd
import numpy as np

# Refactored BFS2 modules
from bfs2.preprocessing import denoise_cp3, parse_timepoint_range

# Optional imports
try:
    from bioio import BioImage
    BIOIO_AVAILABLE = True
except ImportError:
    BIOIO_AVAILABLE = False

# ==================== PARAMETER MANAGEMENT ====================

PARAMS_COLUMNS = ["Parameter", "Value", "Stage", "Description"]


def load_params_csv(csv_path: Path) -> Dict[str, str]:
    """Load parameters from CSV file."""
    params = {}
    if not csv_path.exists():
        return params
    df = pd.read_csv(csv_path)
    for _, row in df.iterrows():
        params[str(row["Parameter"]).strip()] = str(row["Value"]).strip()
    return params


def save_params_csv(csv_path: Path, params_rows: List[Dict[str, str]]) -> None:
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


def get_param(params: Dict[str, str], name: str, default: Any) -> Any:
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


def default_params_rows() -> List[Dict[str, str]]:
    """Create default parameter rows organized by processing execution order."""
    return [
        # ==================== 1. LOAD DATA ====================
        {"Parameter": "raw", "Value": "", "Stage": "io", "Description": "Path to raw image file or directory"},
        {"Parameter": "project_root", "Value": str((Path.cwd() / "project").resolve()), "Stage": "io", "Description": "Root folder for outputs"},
        {"Parameter": "scene", "Value": "", "Stage": "io", "Description": "Scene selection (name, index, range, or 'all')"},
        {"Parameter": "tp_range", "Value": "", "Stage": "io", "Description": "Timepoint range (e.g., '1-10' or '5')"},
        {"Parameter": "nuclei_channel_index", "Value": "0", "Stage": "io", "Description": "Nuclei channel index (e.g., 0 for DAPI)"},
        {"Parameter": "cyto_channel_index", "Value": "1", "Stage": "io", "Description": "Cytoplasm channel index (e.g., 1 for GFP)"},

        # ==================== CROP SETTINGS ====================
        {"Parameter": "crop_enabled", "Value": "False", "Stage": "load_data", "Description": "Enable test cropping for faster testing"},
        {"Parameter": "crop_percentage", "Value": "20", "Stage": "load_data", "Description": "Crop percentage (10-50%)"},
        {"Parameter": "crop_xy_only", "Value": "True", "Stage": "load_data", "Description": "Crop XY only (True) or all dimensions (False)"},
        {"Parameter": "crop_z_min", "Value": "0", "Stage": "load_data", "Description": "Crop Z minimum"},
        {"Parameter": "crop_z_max", "Value": "0", "Stage": "load_data", "Description": "Crop Z maximum"},
        {"Parameter": "crop_y_min", "Value": "0", "Stage": "load_data", "Description": "Crop Y minimum"},
        {"Parameter": "crop_y_max", "Value": "0", "Stage": "load_data", "Description": "Crop Y maximum"},
        {"Parameter": "crop_x_min", "Value": "0", "Stage": "load_data", "Description": "Crop X minimum"},
        {"Parameter": "crop_x_max", "Value": "0", "Stage": "load_data", "Description": "Crop X maximum"},

        # ==================== 2. PREPROCESSING ====================
        {"Parameter": "denoise_save_raw", "Value": "True", "Stage": "preprocessing", "Description": "Save raw image data to project/Raw"},

        # Black Reference Subtraction (13 params)
        {"Parameter": "blackref_enabled", "Value": "False", "Stage": "preprocessing", "Description": "Enable black reference subtraction"},
        {"Parameter": "blackref_auto_detect", "Value": "True", "Stage": "preprocessing", "Description": "Auto-detect BR files with '_BR' suffix"},
        {"Parameter": "blackref_nd2_pattern", "Value": "*_BR*", "Stage": "preprocessing", "Description": "BR file glob pattern for auto-detection"},
        {"Parameter": "blackref_manual_ch0", "Value": "", "Stage": "preprocessing", "Description": "Manual BR path for channel C0 (if auto_detect=False)"},
        {"Parameter": "blackref_manual_ch1", "Value": "", "Stage": "preprocessing", "Description": "Manual BR path for channel C1 (if auto_detect=False)"},
        {"Parameter": "blackref_manual_ch2", "Value": "", "Stage": "preprocessing", "Description": "Manual BR path for channel C2 (if auto_detect=False)"},
        {"Parameter": "blackref_save_projections", "Value": "True", "Stage": "preprocessing", "Description": "Save median-projected BR images for QC"},
        {"Parameter": "blackref_glob", "Value": "*.tif*", "Stage": "preprocessing", "Description": "Glob pattern for raw TIFF files to process"},
        {"Parameter": "blackref_workers", "Value": "8", "Stage": "preprocessing", "Description": "Number of parallel workers for BR subtraction"},
        {"Parameter": "blackref_overwrite", "Value": "False", "Stage": "preprocessing", "Description": "Overwrite existing BR-subtracted files"},
        {"Parameter": "blackref_bigtiff", "Value": "True", "Stage": "preprocessing", "Description": "Use BigTIFF format for output files"},
        {"Parameter": "blackref_compression", "Value": "zlib", "Stage": "preprocessing", "Description": "Compression method: zlib|lzw|none"},
        {"Parameter": "blackref_compresslevel", "Value": "6", "Stage": "preprocessing", "Description": "Compression level (1-9 for zlib)"},

        # Z-Attenuation & Photobleaching Correction (20 params)
        {"Parameter": "zatt_enabled", "Value": "False", "Stage": "preprocessing", "Description": "Enable z-attenuation & photobleaching correction"},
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
        {"Parameter": "denoise_save_raw", "Value": "True", "Stage": "denoise", "Description": "Save raw image data"},
        {"Parameter": "const_raw_max", "Value": "2000", "Stage": "denoise", "Description": "Raw max (constant mode)"},
        {"Parameter": "const_p99", "Value": "8000", "Stage": "denoise", "Description": "99th percentile (constant mode)"},
        {"Parameter": "const_out_min", "Value": "0", "Stage": "denoise", "Description": "Output min (constant mode)"},
        {"Parameter": "const_out_max", "Value": "65535", "Stage": "denoise", "Description": "Output max (constant mode)"},
        {"Parameter": "cp3_python", "Value": "", "Stage": "denoise", "Description": "CP3 Python executable path"},
        {"Parameter": "cp3_env_name", "Value": "cellpose3", "Stage": "denoise", "Description": "CP3 Conda environment name"},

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
        # Segment - Cellpose Parameters
        {"Parameter": "seg_flow_threshold", "Value": "0.4", "Stage": "segment", "Description": "Flow error threshold"},
        {"Parameter": "seg_cellprob_threshold", "Value": "0.0", "Stage": "segment", "Description": "Cell probability threshold"},
        {"Parameter": "seg_flow3d_smooth", "Value": "2.0", "Stage": "segment", "Description": "3D flow smoothing factor"},
        {"Parameter": "seg_min_size", "Value": "1000", "Stage": "segment", "Description": "Minimum object size (voxels)"},
        {"Parameter": "anisotropy_ratio", "Value": "3.125", "Stage": "segment", "Description": "Z/XY anisotropy ratio from voxel sizes"},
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
        {"Parameter": "seg_roi_threshold_method", "Value": "percentile", "Stage": "segment", "Description": "otsu|percentile|manual"},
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
        {"Parameter": "seg_stitch_enable_percentile_stretch", "Value": "True", "Stage": "segment", "Description": "Enable percentile stretch (2D)"},
        {"Parameter": "seg_stitch_percentile_low", "Value": "1.0", "Stage": "segment", "Description": "Percentile low (2D)"},
        {"Parameter": "seg_stitch_percentile_high", "Value": "90.0", "Stage": "segment", "Description": "Percentile high (2D)"},
        {"Parameter": "seg_stitch_norm3d", "Value": "True", "Stage": "segment", "Description": "3D normalization (2D)"},
        {"Parameter": "seg_stitch_invert", "Value": "False", "Stage": "segment", "Description": "Invert image (2D)"},
        {"Parameter": "seg_stitch_smooth_radius", "Value": "0", "Stage": "segment", "Description": "Smooth radius (2D)"},
        {"Parameter": "seg_stitch_sharpen_radius", "Value": "0", "Stage": "segment", "Description": "Sharpen radius (2D)"},
        {"Parameter": "seg_stitch_tile_norm_blocksize", "Value": "0", "Stage": "segment", "Description": "Tile norm blocksize (2D)"},
        {"Parameter": "seg_stitch_tile_norm_smooth3d", "Value": "0", "Stage": "segment", "Description": "Tile norm smooth 3D (2D)"},
        # 3D Flows Preprocessing
        {"Parameter": "seg_flow_enable_percentile_stretch", "Value": "True", "Stage": "segment", "Description": "Enable percentile stretch (3D)"},
        {"Parameter": "seg_flow_percentile_low", "Value": "1.0", "Stage": "segment", "Description": "Percentile low (3D)"},
        {"Parameter": "seg_flow_percentile_high", "Value": "90.0", "Stage": "segment", "Description": "Percentile high (3D)"},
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

        # ==================== 4. TRACK ====================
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
        {"Parameter": "track_z_scale", "Value": "1.0", "Stage": "track", "Description": "Anisotropy weight for Z distance"},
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

        # ==================== 5. FEATURES ====================
        # GPU Metrics & Calibration
        {"Parameter": "feat_gpu_metrics", "Value": "gpu_volume,int_mean", "Stage": "features", "Description": "GPU metrics: gpu_volume,int_mean,int_std,etc."},
        {"Parameter": "voxel_xy_um", "Value": "0.16", "Stage": "features", "Description": "XY voxel size (um) - auto-populated from metadata"},
        {"Parameter": "voxel_z_um", "Value": "0.5", "Stage": "features", "Description": "Z voxel size (um) - auto-populated from metadata"},
        # Input Selection
        {"Parameter": "feat_channels", "Value": "0", "Stage": "features", "Description": "Channels to measure (0 or 0,1)"},
        {"Parameter": "feat_mask_pattern", "Value": "*_tracked.tif", "Stage": "features", "Description": "Mask file pattern"},
        # Timepoint Range
        {"Parameter": "feat_t_start", "Value": "1", "Stage": "features", "Description": "Start timepoint (1-based)"},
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
        # Output
        {"Parameter": "feat_out_csv_name", "Value": "features.csv", "Stage": "features", "Description": "Output CSV filename"},
    ]


def ensure_default_params(csv_path: Path) -> Dict[str, str]:
    """Ensure default parameters exist and load them."""
    if not csv_path.exists():
        save_params_csv(csv_path, default_params_rows())
    return load_params_csv(csv_path)


def update_params_csv(csv_path: Path, updates: Dict[str, str], stage_hint: Optional[str] = None) -> Dict[str, str]:
    """Update parameters in CSV."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame(columns=PARAMS_COLUMNS)

    present = set(df["Parameter"]) if "Parameter" in df else set()
    rows = []

    for _, row in df.iterrows():
        p = str(row["Parameter"]).strip()
        if p in updates:
            row["Value"] = str(updates[p])
        rows.append({
            "Parameter": p,
            "Value": str(row["Value"]).strip(),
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

@st.cache_data(ttl=300, show_spinner=False)
def get_bio_metadata(raw_path: str) -> Dict[str, Any]:
    """Get bioio metadata with caching."""
    try:
        if not raw_path or not Path(raw_path).exists() or not BIOIO_AVAILABLE:
            return {}

        # Use the extract_metadata function for comprehensive metadata extraction
        from bfs2.io import extract_metadata
        meta_obj = extract_metadata(raw_path)

        # Convert to dict with pixel sizes
        return {
            "file_type": meta_obj.file_type,
            "scenes": meta_obj.scene_names,
            "n_scenes": meta_obj.n_scenes,
            "channels": meta_obj.channel_names,
            "n_channels": meta_obj.n_channels,
            "n_timepoints": meta_obj.n_timepoints,
            "shape": meta_obj.shape,
            "dims": meta_obj.dims,
            "voxel_size_x_um": meta_obj.voxel_size_x_um,
            "voxel_size_y_um": meta_obj.voxel_size_y_um,
            "voxel_size_z_um": meta_obj.voxel_size_z_um,
            "anisotropy_ratio": round(meta_obj.voxel_size_z_um / meta_obj.voxel_size_x_um, 3),
        }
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


def parse_csv_file_paths(csv_file) -> pd.DataFrame:
    """
    Parse uploaded CSV file and extract file paths.

    Expects CSV with 'File Path' column header.

    Args:
        csv_file: Streamlit uploaded file object

    Returns:
        DataFrame with file paths and validation info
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
            lambda p: is_url_path(p) or Path(p).exists()
        )

        return result_df

    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {e}")


# ==================== PIPELINE STAGE RUNNERS ====================

def run_black_reference(raw: str, project_root: Path, params: Dict[str, str]) -> str:
    """Run black reference subtraction with format-agnostic auto-detection.

    Parameters
    ----------
    raw : str
        Input directory containing raw files
    project_root : Path
        Project root directory
    params : Dict[str, str]
        Parameters dictionary

    Returns
    -------
    str
        Output directory path (BlackRefSubtracted/ or BlackRefSubtracted_Crop/)
    """
    from bfs2.preprocessing.black_reference import run_black_reference_subtraction
    from bfs2.preprocessing.crop import get_crop_suffix

    # Append crop suffix if enabled
    base_folder = "BlackRefSubtracted"
    suffix = get_crop_suffix(params)
    out_dir = project_root / f"{base_folder}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    blackref_auto_detect = get_param(params, "blackref_auto_detect", True)
    if isinstance(blackref_auto_detect, str):
        blackref_auto_detect = blackref_auto_detect.lower() == "true"

    st.info(f"🔍 Black Reference Subtraction: {Path(raw).name}")

    if blackref_auto_detect:
        st.info("🔍 Auto-detecting BR files (ND2/CZI/TIF with '_BR' suffix)...")
        run_black_reference_subtraction(
            in_path=raw,
            out_path=str(out_dir),
            br_auto_detect=True,
            br_pattern=get_param(params, "blackref_nd2_pattern", "*_BR*"),
            glob=get_param(params, "blackref_glob", "*.tif*"),
            workers=int(get_param(params, "blackref_workers", 8)),
            save_br_projections=get_param(params, "blackref_save_projections", True),
            overwrite=get_param(params, "blackref_overwrite", False),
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

        st.info(f"📂 Using manual BR paths: {list(manual_paths.keys())}")
        run_black_reference_subtraction(
            in_path=raw,
            out_path=str(out_dir),
            br_auto_detect=False,
            br_manual_paths=manual_paths,
            glob=get_param(params, "blackref_glob", "*.tif*"),
            workers=int(get_param(params, "blackref_workers", 8)),
            save_br_projections=get_param(params, "blackref_save_projections", True),
            overwrite=get_param(params, "blackref_overwrite", False),
            bigtiff=get_param(params, "blackref_bigtiff", True),
            compression=get_param(params, "blackref_compression", "zlib"),
            compress_level=int(get_param(params, "blackref_compresslevel", 6))
        )

    st.success(f"✓ Black reference subtraction complete: {out_dir}")
    return str(out_dir)


def run_z_attenuation(input_dir: str, project_root: Path, params: Dict[str, str]) -> str:
    """Run z-attenuation and photobleaching correction.

    Parameters
    ----------
    input_dir : str
        Input directory (from prior preprocessing step)
    project_root : Path
        Project root directory
    params : Dict[str, str]
        Parameters dictionary

    Returns
    -------
    str
        Output directory path (BlackRefSubtracted_AttenuationCorrected/ or BlackRefSubtracted_AttenuationCorrected_Crop/)
    """
    from bfs2.preprocessing.z_attenuation import run_z_attenuation_correction
    from bfs2.preprocessing.crop import get_crop_suffix

    # Append crop suffix if enabled
    base_folder = "BlackRefSubtracted_AttenuationCorrected"
    suffix = get_crop_suffix(params)
    out_dir = project_root / f"{base_folder}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    st.info(f"📊 Z-Attenuation Correction: {Path(input_dir).name}")
    st.info("ℹ️ Diagnostics will be saved to QC_Diagnostics/ subfolder")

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
        save_z_fits=get_param(params, "zatt_save_z_fits", True)
    )

    st.success(f"✓ Z-attenuation correction complete: {out_dir}")
    return str(out_dir)


def run_denoise_cp3(
    raw: str,
    out_root: Path,
    params: Dict[str, str],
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
        Output folder name (e.g., "Raw_Denoised", "BlackRefSubtracted_Denoised"), by default "Raw_Denoised"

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


def run_segmentation(input_dir: str, out_root: Path, params: Dict[str, str]) -> str:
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
        "--max_workers", str(st.session_state.get("seg_workers", 1)),
        "--downsample_factor", str(st.session_state.get("seg_downsample", 2)),
        "--segmentation_method", st.session_state.get("seg_method", "2d_stitched"),
    ]

    # Timepoint range
    tp_range = parse_timepoint_range(get_param(params, "tp_range", ""))
    if tp_range:
        cmd.extend(["--start_timepoint", str(tp_range[0]), "--end_timepoint", str(tp_range[1])])

    # Input format handling
    if st.session_state.get("seg_multichannel_input", True):
        cmd.extend(["--multichannel_input", "True"])
    cmd.extend(["--input_channel_handling", st.session_state.get("seg_input_channel_handling", "select")])
    cmd.extend(["--input_channel_axis", str(st.session_state.get("seg_input_channel_axis", 1))])
    cmd.extend(["--input_channel_index", str(st.session_state.get("seg_input_channel_index", 1))])
    cmd.extend(["--composite_channel_axis", str(st.session_state.get("seg_composite_channel_axis", 1))])
    cmd.extend(["--roi_source", st.session_state.get("seg_roi_source", "channel")])
    cmd.extend(["--roi_source_channel_index", str(st.session_state.get("seg_roi_source_channel_index", 1))])
    cmd.extend(["--cyto_channel_index", str(st.session_state.get("seg_cyto_channel_index", 0))])
    cmd.extend(["--nuclei_channel_index", str(st.session_state.get("seg_nuclei_channel_index", 1))])

    # ROI detection
    if st.session_state.get("seg_roi_enable", True):
        cmd.append("--use_roi_detection")
        if st.session_state.get("seg_gpu_roi", True):
            cmd.append("--gpu_roi_detection")
        cmd.extend(["--roi_timeout", str(st.session_state.get("seg_roi_timeout", 15))])
        cmd.extend(["--roi_min_size", str(st.session_state.get("seg_roi_min_size", 5000))])
        cmd.extend(["--roi_threshold_method", st.session_state.get("seg_roi_threshold_method", "percentile")])
        cmd.extend(["--roi_percentile_value", str(st.session_state.get("seg_roi_percentile_value", 95.0))])
        cmd.extend(["--roi_padding", st.session_state.get("seg_roi_padding", "1,10,10")])
        if st.session_state.get("seg_roi_skip_first", True):
            cmd.append("--roi_skip_first_slice")
        cmd.extend(["--roi_top_z_include_margin", str(st.session_state.get("seg_roi_top_z_include_margin", 2))])
        if st.session_state.get("seg_save_roi_visualization", True):
            cmd.append("--save_roi_visualization")
        if st.session_state.get("seg_save_roi_binary_mask", True):
            cmd.append("--save_roi_binary_mask")
        cmd.extend(["--roi_viz_every_n", str(st.session_state.get("seg_roi_viz_every_n", 1))])
        if st.session_state.get("seg_skip_roi_if_slow", False):
            cmd.append("--skip_roi_if_slow")

    # Multi-ROI configuration
    if st.session_state.get("seg_multi_roi_enable", True):
        cmd.append("--multi_roi_enable")
        cmd.extend(["--multi_roi_max_components", str(st.session_state.get("seg_multi_roi_max_components", 6))])
        cmd.extend(["--multi_roi_min_gap_vox", str(st.session_state.get("seg_multi_roi_min_gap_vox", 0))])
        cmd.extend(["--multi_roi_open_radius", str(st.session_state.get("seg_multi_roi_open_radius", 1))])

    # ROI temporal smoothing
    if st.session_state.get("seg_roi_temporal_smoothing", True):
        cmd.append("--roi_temporal_smoothing")
        cmd.extend(["--roi_smoothing_window", str(st.session_state.get("seg_roi_smoothing_window", 5))])

    # 2D stitched preprocessing
    if st.session_state.get("seg_stitch_enable_percentile_stretch", True):
        cmd.append("--stitch_enable_percentile_stretch")
    cmd.extend(["--stitch_percentile_low", str(st.session_state.get("seg_stitch_percentile_low", 1.0))])
    cmd.extend(["--stitch_percentile_high", str(st.session_state.get("seg_stitch_percentile_high", 90.0))])
    if st.session_state.get("seg_stitch_norm3d", True):
        cmd.append("--stitch_norm3d")
    if st.session_state.get("seg_stitch_invert", False):
        cmd.append("--stitch_invert")
    cmd.extend(["--stitch_smooth_radius", str(st.session_state.get("seg_stitch_smooth_radius", 0))])
    cmd.extend(["--stitch_sharpen_radius", str(st.session_state.get("seg_stitch_sharpen_radius", 0))])
    cmd.extend(["--stitch_tile_norm_blocksize", str(st.session_state.get("seg_stitch_tile_norm_blocksize", 0))])
    cmd.extend(["--stitch_tile_norm_smooth3d", str(st.session_state.get("seg_stitch_tile_norm_smooth3d", 0))])

    # 3D flows preprocessing
    if st.session_state.get("seg_flow_enable_percentile_stretch", True):
        cmd.append("--flow_enable_percentile_stretch")
    cmd.extend(["--flow_percentile_low", str(st.session_state.get("seg_flow_percentile_low", 1.0))])
    cmd.extend(["--flow_percentile_high", str(st.session_state.get("seg_flow_percentile_high", 90.0))])
    if st.session_state.get("seg_flow_norm3d", True):
        cmd.append("--flow_norm3d")
    if st.session_state.get("seg_flow_invert", False):
        cmd.append("--flow_invert")
    cmd.extend(["--flow_smooth_radius", str(st.session_state.get("seg_flow_smooth_radius", 0))])
    cmd.extend(["--flow_sharpen_radius", str(st.session_state.get("seg_flow_sharpen_radius", 0))])
    cmd.extend(["--flow_tile_norm_blocksize", str(st.session_state.get("seg_flow_tile_norm_blocksize", 0))])
    cmd.extend(["--flow_tile_norm_smooth3d", str(st.session_state.get("seg_flow_tile_norm_smooth3d", 0))])

    # Merged nuclei detection
    if st.session_state.get("seg_enable_merged", False):
        cmd.append("--enable_merged_detection")
        cmd.extend(["--merged_volume_threshold", str(st.session_state.get("seg_merged_volume_threshold", 2.0))])
        cmd.extend(["--merged_z_peak_threshold", str(st.session_state.get("seg_merged_z_peak_threshold", 2))])
        cmd.extend(["--merged_score_threshold", str(st.session_state.get("seg_merged_score_threshold", 0.4))])
        cmd.extend(["--merged_smoothing_sigma", str(st.session_state.get("seg_merged_smoothing_sigma", 1.0))])
        cmd.extend(["--merged_peak_height_ratio", str(st.session_state.get("seg_merged_peak_height_ratio", 0.15))])
        cmd.extend(["--merged_peak_prominence_ratio", str(st.session_state.get("seg_merged_peak_prominence_ratio", 0.1))])
        cmd.extend(["--merged_peak_distance", str(st.session_state.get("seg_merged_peak_distance", 4))])
        cmd.extend(["--merged_padding", st.session_state.get("seg_merged_padding", "1,1,1")])
        cmd.extend(["--merged_min_overlap_ratio", str(st.session_state.get("seg_merged_min_overlap_ratio", 0.5))])
        if st.session_state.get("seg_save_merged_analysis", True):
            cmd.append("--save_merged_analysis")
        if st.session_state.get("seg_save_merged_crops", True):
            cmd.append("--save_merged_crops")
        cmd.extend(["--reseg_batch_size", str(st.session_state.get("seg_reseg_batch_size", 16))])

    # Merged nuclei crop preprocessing
    if st.session_state.get("seg_enable_crop_preprocessing", True):
        cmd.append("--enable_crop_preprocessing")
        if st.session_state.get("seg_crop_normalize", True):
            cmd.append("--crop_normalize")
        if st.session_state.get("seg_crop_norm3d", True):
            cmd.append("--crop_norm3d")
        if st.session_state.get("seg_crop_invert", False):
            cmd.append("--crop_invert")
        cmd.extend(["--crop_percentile_low", str(st.session_state.get("seg_crop_percentile_low", 1.0))])
        cmd.extend(["--crop_percentile_high", str(st.session_state.get("seg_crop_percentile_high", 90.0))])
        cmd.extend(["--crop_sharpen_radius", str(st.session_state.get("seg_crop_sharpen_radius", 0))])
        cmd.extend(["--crop_smooth_radius", str(st.session_state.get("seg_crop_smooth_radius", 0))])
        cmd.extend(["--crop_tile_norm_blocksize", str(st.session_state.get("seg_crop_tile_norm_blocksize", 0))])
        cmd.extend(["--crop_tile_norm_smooth3d", str(st.session_state.get("seg_crop_tile_norm_smooth3d", 0))])

    # Object filtering
    if st.session_state.get("seg_obj_filtering", True):
        cmd.append("--enable_object_filtering")
        cmd.extend(["--min_z_slices", str(st.session_state.get("seg_min_z_slices", 4))])
        cmd.extend(["--min_object_volume", str(st.session_state.get("seg_min_object_volume", 5000))])
        if st.session_state.get("seg_use_gpu_filtering", True):
            cmd.append("--use_gpu_filtering")

    # Performance optimization
    cmd.extend(["--resize_method", st.session_state.get("seg_resize_method", "nearest")])
    if st.session_state.get("seg_save_individual_slices", False):
        cmd.append("--save_individual_slices")
    if st.session_state.get("seg_save_3d_masks", True):
        cmd.append("--save_3d_masks")
    if st.session_state.get("seg_write_async", True):
        cmd.append("--write_async")
    cmd.extend(["--io_max_workers", str(st.session_state.get("seg_io_max_workers", 2))])

    # Debug configuration
    if st.session_state.get("seg_verbose_logging", True):
        cmd.append("--verbose_logging")
    if st.session_state.get("seg_debug_mode", False):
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


def run_tracking(seg_dir: str, out_root: Path, params: Dict[str, str]) -> str:
    """Run nucleus tracking using bfs2.tracking modules."""
    track_dir = out_root / "TRACK"
    track_dir.mkdir(parents=True, exist_ok=True)

    track_script = Path(__file__).parent / "scripts" / "track_nuclei.py"
    if not track_script.exists():
        st.warning("Using legacy tracking script")
        # Fall back to original tracking if refactored script doesn't exist
        try:
            sys.path.insert(0, str(Path(__file__).parent / "original_scripts"))
            import track_pre_segmented_masks_gpu_optimized_async_8 as tr

            tp_range = parse_timepoint_range(get_param(params, "tp_range", ""))

            st.info(f"Running tracking: {seg_dir} -> {track_dir}")
            tr.main(
                input_path=str(seg_dir),
                output_path=str(track_dir),
                tracking_method=get_param(params, "track_method", "hybrid"),
                search_radius=get_param(params, "track_search_radius", "auto"),
                gap_closing=get_param(params, "track_gap_closing", True),
                max_gap_length=get_param(params, "track_max_gap", 3),
                start_timepoint=tp_range[0] if tp_range else None,
                end_timepoint=tp_range[1] if tp_range else None,
            )
            st.success(f"Tracking complete: {track_dir}")
        except Exception as e:
            st.error(f"Tracking error: {e}")
    else:
        # Use refactored script
        cmd = [
            sys.executable,
            str(track_script),
            seg_dir,
            str(track_dir),
            "--method", get_param(params, "track_method", "hybrid"),
            "--search_radius", str(get_param(params, "track_search_radius", "auto")),
        ]

        if get_param(params, "track_gap_closing", True):
            cmd.extend(["--gap_closing", "--max_gap", str(get_param(params, "track_max_gap", 3))])

        st.info(f"Running tracking: {Path(seg_dir).name} -> {track_dir.name}")
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            st.success(f"Tracking complete: {track_dir}")
        except subprocess.CalledProcessError as e:
            st.error(f"Tracking failed: {e.stderr}")

    return str(track_dir)


def run_features(raw: str, track_dir: str, out_root: Path, params: Dict[str, str]) -> str:
    """Run GPU feature measurements with all parameters."""
    features_dir = out_root / "FEATURES"
    features_dir.mkdir(parents=True, exist_ok=True)

    # Get output filename from params
    out_csv_name = str(get_param(params, "feat_out_csv_name", "features.csv"))
    features_csv = features_dir / out_csv_name

    feat_script = Path(__file__).parent / "scripts" / "measure_features.py"
    if not feat_script.exists():
        st.warning("Using legacy feature extraction")
        try:
            sys.path.insert(0, str(Path(__file__).parent / "original_scripts"))
            import cp_measure_extract_async_memaware_gpu_only_v2 as feat

            # Get GPU metrics and convert UI naming to script naming
            gpu_metrics_str = str(get_param(params, "feat_gpu_metrics", "gpu_volume,int_mean"))
            # Convert "gpu_volume" back to "voxels" for legacy script
            gpu_metrics_legacy = gpu_metrics_str.replace("gpu_volume", "voxels")

            # Get timepoint range
            t_start = str(get_param(params, "feat_t_start", "1"))
            t_stop = str(get_param(params, "feat_t_stop", "auto"))
            if t_stop == "auto" or t_stop == "-1" or t_stop == "0":
                t_stop = None  # Script interprets None as "all"

            # Get GPU mode
            gpu_mode = str(get_param(params, "feat_gpu_mode", "auto"))

            # Build command line arguments
            argv_backup = sys.argv[:]
            try:
                sys.argv = [
                    sys.argv[0],
                    "--raw", raw,
                    "--masks", track_dir,
                    "--mask-pattern", str(get_param(params, "feat_mask_pattern", "*_tracked.tif")),
                    "--channels", str(get_param(params, "feat_channels", "0")),
                    "--t-start", t_start,
                ]

                # Add t-stop only if specified
                if t_stop is not None:
                    sys.argv.extend(["--t-stop", str(t_stop)])

                # Add GPU configuration
                sys.argv.extend([
                    "--gpu", gpu_mode,
                    "--gpu-metrics", gpu_metrics_legacy,
                ])

                # Add GPU requirement flag if needed
                if str(get_param(params, "feat_require_gpu", "True")) == "True":
                    sys.argv.append("--require-gpu")

                # Add voxel calibration
                sys.argv.extend([
                    "--voxel-xy-um", str(get_param(params, "voxel_xy_um", 0.16)),
                    "--voxel-z-um", str(get_param(params, "voxel_z_um", 0.5)),
                ])

                # Add performance parameters
                sys.argv.extend([
                    "--workers", str(get_param(params, "feat_workers", "2")),
                    "--gpu-slots", str(get_param(params, "feat_gpu_slots", "2")),
                    "--prefetch", str(get_param(params, "feat_prefetch", "16")),
                    "--channels-threads", str(get_param(params, "feat_channels_threads", "1")),
                ])

                # Add normalization
                norm_method = str(get_param(params, "feat_norm", "none"))
                sys.argv.extend(["--norm", norm_method])

                # Add output path
                sys.argv.extend(["--out", str(features_csv)])

                st.info(f"Running features: {Path(track_dir).name} -> {features_csv.name}")
                st.info(f"Metrics: {gpu_metrics_str} (workers={get_param(params, 'feat_workers', '2')}, "
                       f"gpu-slots={get_param(params, 'feat_gpu_slots', '2')}, "
                       f"prefetch={get_param(params, 'feat_prefetch', '16')})")

                feat.main()
                st.success(f"Features complete: {features_csv}")
            finally:
                sys.argv = argv_backup
        except Exception as e:
            st.error(f"Feature extraction error: {e}")
            import traceback
            st.code(traceback.format_exc())
    else:
        # Use refactored script (if it exists)
        st.warning("Refactored feature script not yet implemented - using legacy")
        # Fallback to legacy approach above
        return run_features(raw, track_dir, out_root, params)

    return str(features_csv)


def launch_napari_viewer(raw_dir: str, mask_dir: str) -> None:
    """Launch Napari viewer in separate process."""
    viewer_script = Path(__file__).parent / "scripts" / "visualize_tracks.py"
    if not viewer_script.exists():
        st.error(f"Viewer script not found: {viewer_script}")
        return

    cmd = [sys.executable, str(viewer_script), "--raw_dir", raw_dir, "--mask_dir", mask_dir]

    try:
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

    # Project root
    project_root = Path(st.text_input(
        "Project Root",
        value=str((Path.cwd() / "project").resolve()),
        key="project_root"
    ))

    configs_dir = project_root / "configs"
    params_csv_path = configs_dir / "processing_parameters.csv"

    # Parameter management
    st.subheader("Parameters")

    if st.button("Create/Load Default Parameters"):
        ensure_default_params(params_csv_path)
        st.success(f"Parameters loaded: {params_csv_path}")

    params = ensure_default_params(params_csv_path)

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
        st.download_button(
            "Download CSV",
            data=params_csv_path.read_text(),
            file_name="processing_parameters.csv",
            mime="text/csv"
        )

    st.caption(f"CSV: {params_csv_path}")

# Main tabs
tabs = st.tabs(["Load Data", "Preprocessing", "Segment", "Track", "Features", "Visualize", "Pipeline"])

# ==================== TAB: LOAD DATA ====================

with tabs[0]:
    st.subheader("Load Data")

    # Initialize session state for input mode and dataset paths if not exists
    if 'input_mode' not in st.session_state:
        st.session_state['input_mode'] = get_param(params, "input_mode", "Single Path")
    if 'dataset_paths' not in st.session_state:
        st.session_state['dataset_paths'] = None
    if 'csv_filepath' not in st.session_state:
        st.session_state['csv_filepath'] = None

    col1, col2 = st.columns([2, 1])

    with col1:
        # Radio button for input mode selection
        input_mode = st.radio(
            "Input File Type",
            options=["Single Path", "CSV File of Paths"],
            index=0 if st.session_state['input_mode'] == "Single Path" else 1,
            key="input_mode_radio",
            help="Choose between single file/directory input or batch processing from CSV"
        )
        st.session_state['input_mode'] = input_mode

        # Conditional UI based on input mode
        if input_mode == "Single Path":
            # Original single path input
            raw_path = st.text_input(
                "Input Path (ND2/CZI/OME-TIFF file or directory)",
                value=get_param(params, "raw", ""),
                key="raw_path"
            )
            st.session_state['dataset_paths'] = None
            st.session_state['csv_filepath'] = None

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
                    # Parse CSV and validate paths
                    dataset_df = parse_csv_file_paths(uploaded_csv)
                    st.session_state['dataset_paths'] = dataset_df
                    st.session_state['csv_filepath'] = uploaded_csv.name

                    # Display preview table
                    st.markdown("**Dataset Preview:**")

                    # Create display dataframe with status indicators
                    display_df = dataset_df.copy()
                    display_df['status'] = display_df['valid'].apply(
                        lambda x: '✓ Valid' if x else '✗ Invalid'
                    )
                    display_df = display_df[['path', 'status']]

                    st.dataframe(display_df, use_container_width=True, height=200)

                    # Validation summary
                    valid_count = dataset_df['valid'].sum()
                    total_count = len(dataset_df)

                    if valid_count == total_count:
                        st.success(f"✓ All {total_count} paths are valid")
                    else:
                        st.warning(f"⚠ {valid_count}/{total_count} paths are valid. Invalid paths will be skipped.")

                except Exception as e:
                    st.error(f"Failed to parse CSV: {e}")
                    st.session_state['dataset_paths'] = None
            else:
                st.info("📁 Upload a CSV file with 'File Path' column to process multiple files")

        # Global parameters (apply to all files in CSV mode)
        st.markdown("---")
        st.markdown("**Global Processing Parameters** (apply to all files)")

        scene_sel = st.text_input(
            "Scene Selection (index, name, range '1-3', or 'all')",
            value=get_param(params, "scene", ""),
            key="scene_sel",
            help="Leave blank or use 'all' to process all scenes for each file"
        )

        tp_range = st.text_input(
            "Timepoint Range (e.g., '1-100' or '5')",
            value=get_param(params, "tp_range", ""),
            key="tp_range",
            help="Applies to all files in batch mode"
        )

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

        st.caption("💡 These channel indices are 0-based and apply to all downstream steps (denoise, segmentation)")

        # ==================== TEST CROPPING ====================
        st.markdown("---")
        st.markdown("### 🔬 Test Cropping")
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
                    min_value=10,
                    max_value=50,
                    value=int(get_param(params, "crop_percentage", 20)),
                    step=5,
                    key="crop_percentage",
                    help="Percentage of ROI volume to keep"
                )

            with col_crop2:
                crop_xy_only = st.checkbox(
                    "XY-only (keep full Z)",
                    value=get_param(params, "crop_xy_only", True),
                    key="crop_xy_only",
                    help="Crop XY to percentage, keep all Z planes within ROI. Unchecked: crops Z, Y, X equally."
                )

            # Show mode description
            if crop_xy_only:
                st.info(f"📏 Mode: XY-only - will crop X/Y to {crop_percentage}%, keep full Z-range from ROI")
            else:
                st.info(f"📏 Mode: All-dimensions - will crop Z, Y, X equally to {crop_percentage}%")

            # Calculate crop coordinates button (only for single path mode)
            if input_mode == "Single Path" and raw_path:
                if st.button("🔍 Calculate Crop Coordinates", key="calc_crop_coords"):
                    try:
                        from bfs2.preprocessing.crop import calculate_test_crop_coords
                        import tifffile
                        from bioio import BioImage

                        st.info("Loading first timepoint to calculate crop coordinates...")

                        # Load volume - try different formats
                        try:
                            if raw_path.lower().endswith(('.nd2', '.czi')):
                                # Use BioImage for ND2/CZI
                                if BIOIO_AVAILABLE:
                                    bio = BioImage(raw_path)
                                    vol = bio.get_image_data("ZYX", T=0, C=0)  # First timepoint, first channel
                                else:
                                    st.error("bioio not available. Cannot load ND2/CZI files.")
                                    st.stop()
                            else:
                                # Try TIFF
                                vol = tifffile.imread(raw_path)
                                # Handle different TIFF formats
                                if vol.ndim == 4:  # Likely (T, Z, Y, X) or (Z, C, Y, X)
                                    if vol.shape[0] > 100:  # Likely timepoints
                                        vol = vol[0]  # Take first timepoint
                                    elif vol.shape[1] < 10:  # Likely channels
                                        vol = vol[:, 0]  # Take first channel
                                elif vol.ndim == 5:  # (T, Z, C, Y, X) or (T, C, Z, Y, X)
                                    vol = vol[0, :, 0] if vol.shape[2] < 10 else vol[0, 0]
                        except Exception as e:
                            st.error(f"Failed to load image: {e}")
                            st.stop()

                        # Calculate crop
                        crop_coords, orig_dims, crop_dims = calculate_test_crop_coords(
                            vol,
                            crop_percentage=crop_percentage,
                            crop_xy_only=crop_xy_only,
                            params=params
                        )

                        # Save to session state
                        st.session_state['crop_coords_calculated'] = True
                        st.session_state['crop_coords'] = crop_coords
                        st.session_state['crop_original_dims'] = orig_dims
                        st.session_state['crop_cropped_dims'] = crop_dims

                        # Display results
                        st.success("✓ Crop coordinates calculated!")
                        st.write(f"**Original:** {orig_dims[2]} × {orig_dims[1]} × {orig_dims[0]} (X × Y × Z)")
                        st.write(f"**Cropped:** {crop_dims[2]} × {crop_dims[1]} × {crop_dims[0]} (X × Y × Z)")

                        reduction = (crop_dims[0] * crop_dims[1] * crop_dims[2]) / \
                                   (orig_dims[0] * orig_dims[1] * orig_dims[2]) * 100
                        st.write(f"**Volume:** {100 - reduction:.1f}% smaller ({reduction:.2f}% of original)")

                        # Save coordinates to params
                        updates = {
                            "crop_enabled": str(crop_enabled),
                            "crop_percentage": str(crop_percentage),
                            "crop_xy_only": str(crop_xy_only),
                            "crop_z_min": str(crop_coords[0]),
                            "crop_z_max": str(crop_coords[1]),
                            "crop_y_min": str(crop_coords[2]),
                            "crop_y_max": str(crop_coords[3]),
                            "crop_x_min": str(crop_coords[4]),
                            "crop_x_max": str(crop_coords[5]),
                        }
                        params = update_params_csv(params_csv_path, updates, stage_hint="load_data")
                        st.write("✓ Crop coordinates saved to processing_parameters.csv")

                    except Exception as e:
                        st.error(f"Failed to calculate crop: {e}")
                        import traceback
                        st.code(traceback.format_exc())

            # Show saved crop dimensions if available
            if st.session_state.get('crop_coords_calculated'):
                orig = st.session_state.get('crop_original_dims')
                crop = st.session_state.get('crop_cropped_dims')
                st.caption(f"💾 Saved: {orig[2]}×{orig[1]}×{orig[0]} → {crop[2]}×{crop[1]}×{crop[0]}")

    with col2:
        # Metadata display (only for single path mode)
        if input_mode == "Single Path" and raw_path:
            # Check if path exists locally or is a URL
            path_exists = is_url_path(raw_path) or Path(raw_path).exists()

            if path_exists and BIOIO_AVAILABLE:
                if st.checkbox("Show Metadata"):
                    meta = get_bio_metadata(raw_path)
                    if meta:
                        st.json(meta)

                        # Auto-save pixel sizes and anisotropy to CSV if available
                        if "voxel_size_x_um" in meta and "voxel_size_z_um" in meta:
                            pixel_updates = {
                                "voxel_size_xy_um": str(meta["voxel_size_x_um"]),
                                "voxel_size_z_um": str(meta["voxel_size_z_um"]),
                                "anisotropy_ratio": str(meta["anisotropy_ratio"]),  # For Segment step
                                "track_z_scale": str(meta["anisotropy_ratio"]),     # For Track step
                                "voxel_xy_um": str(meta["voxel_size_x_um"]),        # For Features step
                                "voxel_z_um": str(meta["voxel_size_z_um"]),         # For Features step
                            }
                            params = update_params_csv(params_csv_path, pixel_updates, stage_hint="metadata")
                            st.success(f"✓ Auto-saved pixel sizes: XY={meta['voxel_size_x_um']:.3f}µm, Z={meta['voxel_size_z_um']:.3f}µm, Anisotropy={meta['anisotropy_ratio']:.3f} (applied to Segment, Track & Features)")
                    else:
                        st.caption("No metadata available")
        elif input_mode == "CSV File of Paths" and st.session_state['dataset_paths'] is not None:
            # Show batch processing info
            dataset_df = st.session_state['dataset_paths']
            valid_paths = dataset_df[dataset_df['valid']]['path'].tolist()

            st.info(f"**Batch Mode Active**\n\n{len(dataset_df)} files queued for processing")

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

                # Display the full path
                st.caption("Full path:")
                st.code(selected_path, language=None)

                # Show metadata for selected path
                if BIOIO_AVAILABLE:
                    if st.checkbox("Show Metadata", key="show_metadata_csv"):
                        meta = get_bio_metadata(selected_path)
                        if meta:
                            st.json(meta)

                            # Auto-save pixel sizes and anisotropy to CSV if available
                            if "voxel_size_x_um" in meta and "voxel_size_z_um" in meta:
                                pixel_updates = {
                                    "voxel_size_xy_um": str(meta["voxel_size_x_um"]),
                                    "voxel_size_z_um": str(meta["voxel_size_z_um"]),
                                    "anisotropy_ratio": str(meta["anisotropy_ratio"]),  # For Segment step
                                    "track_z_scale": str(meta["anisotropy_ratio"]),     # For Track step
                                    "voxel_xy_um": str(meta["voxel_size_x_um"]),        # For Features step
                                    "voxel_z_um": str(meta["voxel_size_z_um"]),         # For Features step
                                }
                                params = update_params_csv(params_csv_path, pixel_updates, stage_hint="metadata")
                                st.success(f" Auto-saved pixel sizes: XY={meta['voxel_size_x_um']:.3f}µm, Z={meta['voxel_size_z_um']:.3f}µm, Anisotropy={meta['anisotropy_ratio']:.3f} (applied to Segment, Track & Features)")
                        else:
                            st.caption("No metadata available")
                else:
                    st.warning("bioio not available - cannot display metadata")

    if st.button("Save Data Settings", key="save_data"):
        updates = {
            "input_mode": input_mode,
            "scene": scene_sel,
            "tp_range": tp_range,
            "nuclei_channel_index": str(int(nuclei_ch)),
            "cyto_channel_index": str(int(cyto_ch)),
        }

        # Save path info based on mode
        if input_mode == "Single Path":
            updates["raw"] = raw_path
        else:
            # Store CSV filename reference
            if st.session_state['csv_filepath']:
                updates["raw"] = f"CSV: {st.session_state['csv_filepath']}"

        params = update_params_csv(params_csv_path, updates, stage_hint="io")
        st.success("Data settings saved ✓")

# ==================== TAB: PREPROCESSING ====================

with tabs[1]:
    st.subheader("Preprocessing")
    st.markdown("### Preprocessing Pipeline")
    st.caption("⚙️ Steps run in order: **Black Ref → Attenuation → Denoise**")

    # Save raw image checkbox (above all preprocessing)
    denoise_save_raw = st.checkbox(
        "Save Raw Image",
        value=get_param(params, "denoise_save_raw", True),
        key="denoise_save_raw",
        help="Save raw image data to project/Raw directory"
    )

    # ==================== BLACK REFERENCE SUBTRACTION ====================
    with st.expander("🔲 Black Reference Subtraction", expanded=False):
        blackref_enabled = st.checkbox(
            "Enable Black Reference Subtraction",
            value=get_param(params, "blackref_enabled", False),
            key="blackref_enabled",
            help="Subtract camera dark frames for pixel-wise noise correction"
        )

        if blackref_enabled:
            st.info("ℹ️ **Auto-detection**: Searches for files with '_BR' suffix, reads metadata for C0/C1/C2 channel matching")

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
                    key="blackref_workers",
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
                    value=get_param(params, "blackref_glob", "*.tif*"),
                    key="blackref_glob",
                    help="Pattern for raw TIFF files to process"
                )
                blackref_overwrite = st.checkbox(
                    "Overwrite",
                    value=get_param(params, "blackref_overwrite", False),
                    key="blackref_overwrite"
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
    with st.expander("📉 Z-Attenuation & Photobleaching Correction", expanded=False):
        zatt_enabled = st.checkbox(
            "Enable Z-Attenuation & Photobleach Correction",
            value=get_param(params, "zatt_enabled", False),
            key="zatt_enabled",
            help="Correct for depth-dependent signal loss and time-dependent photobleaching"
        )

        if zatt_enabled:
            st.info("ℹ️ **Single-pass correction**: Handles both Z-attenuation AND photobleaching. Diagnostics → QC_Diagnostics/")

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
                        key="zatt_workers"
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
    with st.expander("🔇 Cellpose 3 Denoising", expanded=True):
        denoise_enabled = st.checkbox(
            "Run Denoise",
            value=get_param(params, "denoise_enabled", True),
            key="denoise_enabled",
            help="Run Cellpose 3 denoising on preprocessed images"
        )

        if denoise_enabled:
            denoise_skip_if_exists = st.checkbox(
                "Skip Denoising if Output Already Exists ⏭️",
                value=get_param(params, "denoise_skip_if_exists", False),
                key="denoise_skip_if_exists"
            )

            # BLACK OFFSET AUTO-OVERRIDE
            if blackref_enabled:
                st.info("ℹ️ **Black offset automatically set to 0** (BR subtraction active)")
                denoise_black_offset = 0
            else:
                denoise_black_offset = st.number_input(
                    "Black Reference Pixel Offset",
                    value=int(get_param(params, "denoise_black_offset", 100)),
                    key="denoise_black_offset",
                    help="Camera pixel offset (100 for 1x1 binning without BR)"
                )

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
                    value=str(get_param(params, "denoise_channels", "0")),
                    key="denoise_channels"
                )

            with col2:
                st.markdown("**Performance**")
                denoise_max_workers = st.number_input(
                    "Max Workers",
                    value=int(get_param(params, "denoise_max_workers", 4)),
                    min_value=1,
                    key="denoise_max_workers"
                )
                denoise_file_workers = st.number_input(
                    "File Workers",
                    value=int(get_param(params, "denoise_file_workers", 2)),
                    min_value=1,
                    key="denoise_file_workers"
                )
                denoise_eval_mode = st.selectbox(
                    "Eval Mode",
                    options=["slice", "3d"],
                    index=0 if get_param(params, "denoise_eval_mode", "slice") == "slice" else 1,
                    key="denoise_eval_mode"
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
    if st.button("💾 Save Preprocessing Settings", use_container_width=True):
        updates = {
            "denoise_save_raw": str(denoise_save_raw),
        }

        # Black Reference parameters
        if blackref_enabled:
            updates.update({
                "blackref_enabled": str(blackref_enabled),
                "blackref_auto_detect": str(blackref_auto_detect),
                "blackref_nd2_pattern": blackref_nd2_pattern,
                "blackref_glob": blackref_glob,
                "blackref_workers": str(blackref_workers),
                "blackref_save_projections": str(blackref_save_projections),
                "blackref_overwrite": str(blackref_overwrite),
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
                "denoise_skip_if_exists": str(denoise_skip_if_exists),
                "denoise_method": denoise_method,
                "denoise_norm": denoise_norm,
                "denoise_p_low": str(denoise_p_low),
                "denoise_p_high": str(denoise_p_high),
                "denoise_max_workers": str(denoise_max_workers),
                "denoise_file_workers": str(denoise_file_workers),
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
        st.success("✅ Preprocessing parameters saved!")
        st.rerun()

    # Run Denoise Button
    st.markdown("---")
    st.markdown("### Run Preprocessing")

    if st.button("▶ Run Denoise", key="run_denoise", use_container_width=True, type="primary"):
        # Check if we're in CSV batch mode
        input_mode = st.session_state.get('input_mode', 'Single Path')
        dataset_paths = st.session_state.get('dataset_paths', None)

        # Validate inputs based on mode
        if input_mode == "Single Path":
            raw = get_param(params, "raw", "")
            if not raw or not (is_url_path(raw) or Path(raw).exists()):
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
            zatt_enabled = get_param(params, "zatt_enabled", False)

            # Validate: attenuation requires BR first
            if zatt_enabled and not blackref_enabled:
                st.error("❌ Attenuation correction requires Black Reference Subtraction to be enabled first.\n\n"
                        "Reason: Fixed pattern noise must be removed before applying gain corrections.")
                st.stop()

            if input_mode == "CSV File of Paths":
                # Batch mode - process all files with dynamic naming
                from bfs2.preprocessing.denoise import denoise_batch_from_csv
                from bfs2.preprocessing.crop import get_output_folder_name_with_crop

                # Determine base folder name based on preprocessing chain
                if blackref_enabled and zatt_enabled:
                    base_folder_name = "BlackRefSubtracted_AttenuationCorrected_Denoised"
                elif blackref_enabled:
                    base_folder_name = "BlackRefSubtracted_Denoised"
                else:
                    base_folder_name = "Raw_Denoised"

                # Add crop suffix if enabled
                output_folder_name = get_output_folder_name_with_crop(base_folder_name, params)

                def progress_callback(current, total, filename):
                    progress_bar.progress(current / total)
                    status_text.markdown(f"**Denoising {current}/{total} - {Path(filename).name}...**")

                def output_callback(message):
                    with output_container:
                        st.text(message)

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

                progress_bar.progress(1.0)
                status_text.markdown("**Batch Denoising Complete!**")
                st.success(f"Processed {batch_logger.successful} files successfully")

                # Show batch summary
                st.code(batch_logger.get_summary())

                # Offer log download
                if batch_logger.log_file.exists():
                    with open(batch_logger.log_file, 'r') as f:
                        log_data = f.read()
                    st.download_button(
                        label="Download Batch Processing Log",
                        data=log_data,
                        file_name=batch_logger.log_file.name,
                        mime="text/csv"
                    )

            else:
                # Single path mode - chain preprocessing steps
                from bfs2.preprocessing.crop import get_output_folder_name_with_crop, get_crop_suffix

                raw = get_param(params, "raw", "")
                crop_suffix = get_crop_suffix(params)

                # Determine input directory based on preprocessing chain
                if blackref_enabled and zatt_enabled:
                    # Use attenuation-corrected output as input
                    base_input_dir = "BlackRefSubtracted_AttenuationCorrected"
                    input_dir = project_root / f"{base_input_dir}{crop_suffix}"
                    base_folder_name = "BlackRefSubtracted_AttenuationCorrected_Denoised"

                    if not input_dir.exists():
                        st.error(f"❌ Attenuation-corrected directory not found: {input_dir}\n\n"
                                "Please run Black Reference Subtraction and Z-Attenuation Correction first.")
                        st.stop()

                elif blackref_enabled:
                    # Use BR-subtracted output as input
                    base_input_dir = "BlackRefSubtracted"
                    input_dir = project_root / f"{base_input_dir}{crop_suffix}"
                    base_folder_name = "BlackRefSubtracted_Denoised"

                    if not input_dir.exists():
                        st.error(f"❌ Black Reference subtracted directory not found: {input_dir}\n\n"
                                "Please run Black Reference Subtraction first.")
                        st.stop()
                else:
                    # Use raw input
                    input_dir = raw
                    base_folder_name = "Raw_Denoised"

                # Add crop suffix to output folder name
                output_folder_name = get_output_folder_name_with_crop(base_folder_name, params)

                denoise_output = run_denoise_cp3(
                    str(input_dir),
                    project_root,
                    params,
                    scene,
                    output_folder_name=output_folder_name
                )
                progress_bar.progress(1.0)
                status_text.markdown("**Denoising Complete!**")
                st.success(f"Denoised output: {denoise_output}")

        except Exception as e:
            st.error(f"Denoising failed: {e}")
            import traceback
            st.code(traceback.format_exc())

# ==================== TAB: SEGMENT ====================

with tabs[2]:
    st.subheader("Segment (Cellpose 4)")

    # ========== INPUT SELECTION & PREPROCESSING ==========
    st.markdown("**Input Selection**")
    st.caption("Select which preprocessed images to use for segmentation (for ablation testing)")

    seg_input_source = st.selectbox(
        "Segmentation Input Source",
        options=[
            "Raw (no preprocessing)",
            "Raw Denoised",
            "Black Ref Subtracted",
            "Black Ref Subtracted Denoised",
            "Black Ref + Attenuation Corrected",
            "Black Ref + Attenuation + Denoised"
        ],
        index=1,  # Default to "Raw Denoised"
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
        "Black Ref Subtracted": "Uses BlackRefSubtracted/ directory (BR subtraction only)",
        "Black Ref Subtracted Denoised": "Uses BlackRefSubtracted_Denoised/ directory (BR + denoise)",
        "Black Ref + Attenuation Corrected": "Uses BlackRefSubtracted_AttenuationCorrected/ directory (BR + attenuation)",
        "Black Ref + Attenuation + Denoised": "Uses BlackRefSubtracted_AttenuationCorrected_Denoised/ directory (full chain)"
    }
    hint = input_hints[seg_input_source]
    if seg_use_cropped:
        hint += " (CROPPED)"
    st.caption(f"📁 {hint}")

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
            value=float(get_param(params, "anisotropy_ratio", "3.125")),
            min_value=0.1,
            step=0.1,
            format="%.3f",
            key="seg_anisotropy",
            help="Z/XY voxel size ratio (auto-detected from metadata, used by Cellpose for 3D segmentation)"
        )

        st.markdown("---")

        seg_workers = st.number_input(
            "Workers",
            value=int(get_param(params, "seg_workers", 1)),
            min_value=1,
            key="seg_workers"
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
            st.number_input("ROI Timeout (s)", value=15, min_value=1, key="seg_roi_timeout")
            st.number_input("ROI Min Size", value=5000, min_value=1, key="seg_roi_min_size")
            st.number_input("ROI Percentile Value", value=95.0, min_value=0.0, max_value=100.0, key="seg_roi_percentile_value")
        with roi_cols[1]:
            st.selectbox("ROI Threshold Method", ["otsu", "percentile", "manual"], index=1, key="seg_roi_threshold_method")
            st.text_input("ROI Padding (z,y,x)", value="1,10,10", key="seg_roi_padding")
            st.checkbox("Skip First Slice", value=True, key="seg_roi_skip_first")
        with roi_cols[2]:
            st.number_input("Top Z Include Margin", value=2, min_value=0, key="seg_roi_top_z_include_margin")
            st.checkbox("Save ROI Visualization", value=True, key="seg_save_roi_visualization")
            st.checkbox("Save ROI Binary Mask", value=True, key="seg_save_roi_binary_mask")
        with roi_cols[3]:
            st.number_input("ROI Viz Every N", value=1, min_value=1, key="seg_roi_viz_every_n")
            st.checkbox("Skip ROI If Slow", value=False, key="seg_skip_roi_if_slow")

    # Multi-ROI Configuration
    with st.expander("Multi-ROI (Multi-Colony) Configuration"):
        st.markdown("**Multi-Colony Detection**")
        multi_cols = st.columns(4)
        with multi_cols[0]:
            st.checkbox("Enable Multi-ROI", value=True, key="seg_multi_roi_enable")
        with multi_cols[1]:
            st.number_input("Max Components", value=6, min_value=1, key="seg_multi_roi_max_components")
        with multi_cols[2]:
            st.number_input("Min Gap Voxels", value=0, min_value=0, key="seg_multi_roi_min_gap_vox")
        with multi_cols[3]:
            st.number_input("Open Radius", value=1, min_value=0, key="seg_multi_roi_open_radius")

    # ROI Temporal Smoothing
    with st.expander("ROI Temporal Smoothing"):
        st.markdown("**Temporal Smoothing for ROI Stability**")
        temp_cols = st.columns(2)
        with temp_cols[0]:
            st.checkbox("ROI Temporal Smoothing", value=True, key="seg_roi_temporal_smoothing")
        with temp_cols[1]:
            st.number_input("Smoothing Window", value=5, min_value=1, key="seg_roi_smoothing_window")

    # Percentile Stretch for 2D Stitched
    with st.expander("Percentile Stretch - 2D Stitched Method"):
        st.markdown("**Preprocessing for 2D Stitched Segmentation**")
        stitch_cols = st.columns(3)
        with stitch_cols[0]:
            st.checkbox("Enable Percentile Stretch", value=True, key="seg_stitch_enable_percentile_stretch")
            st.number_input("Percentile Low", value=1.0, min_value=0.0, max_value=100.0, key="seg_stitch_percentile_low")
            st.number_input("Percentile High", value=90.0, min_value=0.0, max_value=100.0, key="seg_stitch_percentile_high")
        with stitch_cols[1]:
            st.checkbox("Norm 3D", value=True, key="seg_stitch_norm3d")
            st.checkbox("Invert", value=False, key="seg_stitch_invert")
            st.number_input("Smooth Radius", value=0, min_value=0, key="seg_stitch_smooth_radius")
        with stitch_cols[2]:
            st.number_input("Sharpen Radius", value=0, min_value=0, key="seg_stitch_sharpen_radius")
            st.number_input("Tile Norm Blocksize", value=0, min_value=0, key="seg_stitch_tile_norm_blocksize")
            st.number_input("Tile Norm Smooth 3D", value=0, min_value=0, key="seg_stitch_tile_norm_smooth3d")

    # Percentile Stretch for 3D Flows
    with st.expander("Percentile Stretch - 3D Flows Method"):
        st.markdown("**Preprocessing for 3D Flows Segmentation**")
        flow_cols = st.columns(3)
        with flow_cols[0]:
            st.checkbox("Enable Percentile Stretch", value=True, key="seg_flow_enable_percentile_stretch")
            st.number_input("Percentile Low", value=1.0, min_value=0.0, max_value=100.0, key="seg_flow_percentile_low")
            st.number_input("Percentile High", value=90.0, min_value=0.0, max_value=100.0, key="seg_flow_percentile_high")
        with flow_cols[1]:
            st.checkbox("Norm 3D", value=True, key="seg_flow_norm3d")
            st.checkbox("Invert", value=False, key="seg_flow_invert")
            st.number_input("Smooth Radius", value=0, min_value=0, key="seg_flow_smooth_radius")
        with flow_cols[2]:
            st.number_input("Sharpen Radius", value=0, min_value=0, key="seg_flow_sharpen_radius")
            st.number_input("Tile Norm Blocksize", value=0, min_value=0, key="seg_flow_tile_norm_blocksize")
            st.number_input("Tile Norm Smooth 3D", value=0, min_value=0, key="seg_flow_tile_norm_smooth3d")

    # Merged Nuclei Detection
    with st.expander("Merged Nuclei Detection"):
        st.markdown("**Detection and Re-segmentation of Merged Nuclei**")
        merge_cols = st.columns(3)
        with merge_cols[0]:
            st.number_input("Volume Threshold", value=2.0, min_value=0.1, key="seg_merged_volume_threshold")
            st.number_input("Z Peak Threshold", value=2, min_value=1, key="seg_merged_z_peak_threshold")
            st.number_input("Score Threshold", value=0.4, min_value=0.0, max_value=1.0, key="seg_merged_score_threshold")
            st.number_input("Smoothing Sigma", value=1.0, min_value=0.0, key="seg_merged_smoothing_sigma")
        with merge_cols[1]:
            st.number_input("Peak Height Ratio", value=0.15, min_value=0.0, max_value=1.0, key="seg_merged_peak_height_ratio")
            st.number_input("Peak Prominence Ratio", value=0.1, min_value=0.0, max_value=1.0, key="seg_merged_peak_prominence_ratio")
            st.number_input("Peak Distance", value=4, min_value=1, key="seg_merged_peak_distance")
            st.text_input("Merged Padding (z,y,x)", value="1,1,1", key="seg_merged_padding")
        with merge_cols[2]:
            st.number_input("Min Overlap Ratio", value=0.5, min_value=0.0, max_value=1.0, key="seg_merged_min_overlap_ratio")
            st.checkbox("Save Merged Analysis", value=True, key="seg_save_merged_analysis")
            st.checkbox("Save Merged Crops", value=True, key="seg_save_merged_crops")
            st.number_input("Reseg Batch Size", value=16, min_value=1, key="seg_reseg_batch_size")

    # Merged Nuclei Preprocessing
    with st.expander("Merged Nuclei Crop Preprocessing"):
        st.markdown("**Preprocessing for Merged Nuclei Crops Before Re-segmentation**")
        crop_cols = st.columns(3)
        with crop_cols[0]:
            st.checkbox("Enable Crop Preprocessing", value=True, key="seg_enable_crop_preprocessing")
            st.checkbox("Crop Normalize", value=True, key="seg_crop_normalize")
            st.checkbox("Crop Norm 3D", value=True, key="seg_crop_norm3d")
        with crop_cols[1]:
            st.checkbox("Crop Invert", value=False, key="seg_crop_invert")
            st.number_input("Crop Percentile Low", value=1.0, min_value=0.0, max_value=100.0, key="seg_crop_percentile_low")
            st.number_input("Crop Percentile High", value=90.0, min_value=0.0, max_value=100.0, key="seg_crop_percentile_high")
        with crop_cols[2]:
            st.number_input("Crop Sharpen Radius", value=0, min_value=0, key="seg_crop_sharpen_radius")
            st.number_input("Crop Smooth Radius", value=0, min_value=0, key="seg_crop_smooth_radius")
            st.number_input("Crop Tile Norm Blocksize", value=0, min_value=0, key="seg_crop_tile_norm_blocksize")
            st.number_input("Crop Tile Norm Smooth 3D", value=0, min_value=0, key="seg_crop_tile_norm_smooth3d")

    # Object Filtering
    with st.expander("Object Filtering"):
        st.markdown("**Post-Segmentation Object Filtering**")
        filter_cols = st.columns(4)
        with filter_cols[0]:
            st.number_input("Min Z Slices", value=4, min_value=1, key="seg_min_z_slices")
        with filter_cols[1]:
            st.number_input("Min Object Volume", value=5000, min_value=1, key="seg_min_object_volume")
        with filter_cols[2]:
            st.checkbox("Use GPU Filtering", value=True, key="seg_use_gpu_filtering")

    # Performance Optimization
    with st.expander("Performance Optimization"):
        st.markdown("**Performance and I/O Settings**")
        perf_cols = st.columns(3)
        with perf_cols[0]:
            st.selectbox("Resize Method", ["nearest", "bilinear", "bicubic"], index=0, key="seg_resize_method")
            st.checkbox("Save Individual Slices", value=False, key="seg_save_individual_slices")
        with perf_cols[1]:
            st.checkbox("Save 3D Masks", value=True, key="seg_save_3d_masks")
            st.checkbox("Async Write", value=True, key="seg_write_async")
        with perf_cols[2]:
            st.number_input("I/O Max Workers", value=2, min_value=1, key="seg_io_max_workers")

    # Debug Configuration
    with st.expander("Debug Configuration"):
        st.markdown("**Logging and Debug Options**")
        debug_cols = st.columns(2)
        with debug_cols[0]:
            st.checkbox("Verbose Logging", value=True, key="seg_verbose_logging")
        with debug_cols[1]:
            st.checkbox("Debug Mode", value=False, key="seg_debug_mode")

    if st.button("Save Segment Settings"):
        # Collect ALL 82+ segmentation parameters from session state
        updates = {
            # Input Selection (NEW: dropdown-based preprocessing selection)
            "seg_input_source": seg_input_source,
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
            "seg_roi_threshold_method": st.session_state.get("seg_roi_threshold_method", "percentile"),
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
            "seg_stitch_enable_percentile_stretch": str(st.session_state.get("seg_stitch_enable_percentile_stretch", True)),
            "seg_stitch_percentile_low": str(st.session_state.get("seg_stitch_percentile_low", 1.0)),
            "seg_stitch_percentile_high": str(st.session_state.get("seg_stitch_percentile_high", 90.0)),
            "seg_stitch_norm3d": str(st.session_state.get("seg_stitch_norm3d", True)),
            "seg_stitch_invert": str(st.session_state.get("seg_stitch_invert", False)),
            "seg_stitch_smooth_radius": str(st.session_state.get("seg_stitch_smooth_radius", 0)),
            "seg_stitch_sharpen_radius": str(st.session_state.get("seg_stitch_sharpen_radius", 0)),
            "seg_stitch_tile_norm_blocksize": str(st.session_state.get("seg_stitch_tile_norm_blocksize", 0)),
            "seg_stitch_tile_norm_smooth3d": str(st.session_state.get("seg_stitch_tile_norm_smooth3d", 0)),
            # 3D flows preprocessing
            "seg_flow_enable_percentile_stretch": str(st.session_state.get("seg_flow_enable_percentile_stretch", True)),
            "seg_flow_percentile_low": str(st.session_state.get("seg_flow_percentile_low", 1.0)),
            "seg_flow_percentile_high": str(st.session_state.get("seg_flow_percentile_high", 90.0)),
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
        }
        params = update_params_csv(params_csv_path, updates, stage_hint="segment")
        st.success(f"Saved all {len(updates)} segmentation parameters to CSV")

    st.markdown("---")

    # Run Segmentation Button
    col_run, col_info = st.columns([3, 1])
    with col_run:
        if st.button("▶ Run Segmentation", key="run_seg", use_container_width=True):
            st.write("🔄 Auto-saving current settings...")

            # Auto-save ALL current UI settings before running (same as "Save Segment Settings" button)
            updates = {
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
                "seg_roi_threshold_method": st.session_state.get("seg_roi_threshold_method", "percentile"),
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
                "seg_stitch_enable_percentile_stretch": str(st.session_state.get("seg_stitch_enable_percentile_stretch", True)),
                "seg_stitch_percentile_low": str(st.session_state.get("seg_stitch_percentile_low", 1.0)),
                "seg_stitch_percentile_high": str(st.session_state.get("seg_stitch_percentile_high", 90.0)),
                "seg_stitch_norm3d": str(st.session_state.get("seg_stitch_norm3d", True)),
                "seg_stitch_invert": str(st.session_state.get("seg_stitch_invert", False)),
                "seg_stitch_smooth_radius": str(st.session_state.get("seg_stitch_smooth_radius", 0)),
                "seg_stitch_sharpen_radius": str(st.session_state.get("seg_stitch_sharpen_radius", 0)),
                "seg_stitch_tile_norm_blocksize": str(st.session_state.get("seg_stitch_tile_norm_blocksize", 0)),
                "seg_stitch_tile_norm_smooth3d": str(st.session_state.get("seg_stitch_tile_norm_smooth3d", 0)),
                # 3D flows preprocessing
                "seg_flow_enable_percentile_stretch": str(st.session_state.get("seg_flow_enable_percentile_stretch", True)),
                "seg_flow_percentile_low": str(st.session_state.get("seg_flow_percentile_low", 1.0)),
                "seg_flow_percentile_high": str(st.session_state.get("seg_flow_percentile_high", 90.0)),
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
            }
            params = update_params_csv(params_csv_path, updates, stage_hint="segment")
            st.write(f"✓ Saved {len(updates)} parameters")

            st.write("🔄 Starting segmentation...")

            try:
                # Get parameters (now with updated values from CSV)
                input_mode = st.session_state.get('input_mode', 'Single Path')
                dataset_paths = st.session_state.get('dataset_paths', None)

                raw_path = get_param(params, "raw", "")
                project_root = get_param(params, "project_root", "")
                nuclei_ch = int(get_param(params, "nuclei_channel_index", "0"))
                cyto_ch = int(get_param(params, "cyto_channel_index", "1"))

                # Validation based on mode
                if input_mode == "Single Path":
                    if not raw_path:
                        st.error("❌ Please set raw image path in Load Data tab")
                        st.stop()
                elif input_mode == "CSV File of Paths":
                    if dataset_paths is None or len(dataset_paths) == 0:
                        st.error("❌ No dataset paths loaded. Please upload CSV in Load Data tab")
                        st.stop()

                # Map seg_input_source dropdown to actual input directory
                seg_input_source_value = get_param(params, "seg_input_source", "Raw Denoised")
                seg_use_cropped_value = get_param(params, "seg_use_cropped", False)

                # Validate: cropped volumes only available if crop was enabled
                if seg_use_cropped_value and not get_param(params, "crop_enabled", False):
                    st.warning("⚠️ Crop volumes not available. Crop was not enabled in Load Data tab. Using full FOV.")
                    seg_use_cropped_value = False

                # Determine base folder name based on selected preprocessing
                if seg_input_source_value == "Raw (no preprocessing)":
                    base_folder = "Raw"
                elif seg_input_source_value == "Raw Denoised":
                    base_folder = "Raw_Denoised"
                elif seg_input_source_value == "Black Ref Subtracted":
                    base_folder = "BlackRefSubtracted"
                elif seg_input_source_value == "Black Ref Subtracted Denoised":
                    base_folder = "BlackRefSubtracted_Denoised"
                elif seg_input_source_value == "Black Ref + Attenuation Corrected":
                    base_folder = "BlackRefSubtracted_AttenuationCorrected"
                elif seg_input_source_value == "Black Ref + Attenuation + Denoised":
                    base_folder = "BlackRefSubtracted_AttenuationCorrected_Denoised"
                else:
                    st.error(f"❌ Unknown input source: {seg_input_source_value}")
                    st.stop()

                # Apply crop suffix if checkbox enabled
                if seg_use_cropped_value:
                    folder_name = f"{base_folder}_Crop"
                else:
                    folder_name = base_folder

                # Construct final path
                if seg_input_source_value == "Raw (no preprocessing)":
                    seg_input_path = raw_path if not seg_use_cropped_value else str(Path(project_root) / "Raw_Crop")
                else:
                    seg_input_path = str(Path(project_root) / folder_name)

                st.info(f"📂 Using input: {seg_input_path}")

                # Force reload ALL segmentation modules to avoid cache issues
                import sys

                # Remove all bfs2.segmentation modules from cache
                modules_to_remove = [key for key in sys.modules.keys() if key.startswith('bfs2.segmentation')]
                for module in modules_to_remove:
                    del sys.modules[module]

                if input_mode == "CSV File of Paths":
                    # Batch mode - process all files
                    from bfs2.segmentation.orchestrator import segment_batch_from_csv

                    # Create progress tracking
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    output_container = st.container()

                    def progress_callback(current, total, filename):
                        progress_bar.progress(current / total)
                        status_text.markdown(f"**Segmenting {current}/{total} - {Path(filename).name}...**")

                    def output_callback(message):
                        with output_container:
                            st.text(message)

                    batch_logger = segment_batch_from_csv(
                        dataset_paths=dataset_paths,
                        output_base_dir=project_root / "segment",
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
                        with open(batch_logger.log_file, 'r') as f:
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
        st.caption("💡 Auto-saves all settings before running")

# ==================== TAB: TRACK ====================

with tabs[3]:
    st.subheader("Track")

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
                value=float(get_param(params, "track_z_scale", "1.0")),
                min_value=0.0,
                step=0.1,
                format="%.2f",
                key="track_z_scale",
                help="Anisotropy weight for Z distance calculations"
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
            "track_z_scale": str(track_z_scale),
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
        }
        params = update_params_csv(params_csv_path, updates, stage_hint="track")
        st.success(f"Saved all {len(updates)} tracking parameters to CSV")

    # Interval Optimization (Optional)
    st.markdown("---")
    st.markdown("### Interval Optimization (Optional)")
    st.caption("Evaluate tracking quality at different frame sampling intervals to optimize acquisition parameters")

    with st.expander("⚙️ Time Interval Evaluation"):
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

        if st.button("🔬 Evaluate Intervals", key="eval_intervals"):
            input_mode = st.session_state.get('input_mode', 'Single Path')
            raw_filepath = st.session_state.get('raw_filepath', '')

            if input_mode != "Single Path" or not raw_filepath:
                st.error("❌ Interval evaluation only works with Single Path mode. Please select a file in Load Data tab.")
            else:
                try:
                    st.info("Running interval evaluation... This may take several minutes.")
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    # Import required modules
                    from bfs2.tracking import NucleusTracker, evaluate_time_intervals
                    from pathlib import Path

                    # Get segment output directory
                    project_root = Path(st.session_state.get('project_root', Path.cwd() / 'project'))
                    seg_output = project_root / "SEG"

                    if not seg_output.exists():
                        st.error(f"❌ Segmentation output not found: {seg_output}")
                        st.stop()

                    # Find mask files
                    mask_files = sorted(seg_output.glob("*_mask_3d.tif*"))
                    if not mask_files:
                        st.error(f"❌ No mask files found in {seg_output}")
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
                            z_scale=float(params.get("track_z_scale", 1.0)),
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
                    st.success(f"✅ Evaluation complete!")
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
                    st.error(f"❌ Interval evaluation failed: {e}")
                    import traceback
                    st.code(traceback.format_exc())

    # Run Track Button
    st.markdown("---")
    st.markdown("### Run Tracking")

    if st.button("▶ Run Track", key="run_track", use_container_width=True, type="primary"):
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
                    st.error("❌ No dataset paths loaded. Please upload CSV in Load Data tab")
                    st.stop()

                # Batch mode - process all files
                from bfs2.tracking.batch_tracking import track_batch_from_csv

                def progress_callback(current, total, filename):
                    progress_bar.progress(current / total)
                    status_text.markdown(f"**Tracking {current}/{total} - {Path(filename).name}...**")

                def output_callback(message):
                    with output_container:
                        st.text(message)

                batch_logger = track_batch_from_csv(
                    dataset_paths=dataset_paths,
                    output_base_dir=project_root / "TRACK",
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
                    with open(batch_logger.log_file, 'r') as f:
                        log_data = f.read()
                    st.download_button(
                        label="Download Batch Processing Log",
                        data=log_data,
                        file_name=batch_logger.log_file.name,
                        mime="text/csv"
                    )

            else:
                # Single path mode - original behavior
                seg_dir = str(project_root / "segment")
                if not Path(seg_dir).exists():
                    st.error("❌ Segmentation output directory not found. Please run segmentation first.")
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

with tabs[4]:
    st.subheader("Features")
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

        feat_channels = st.text_input(
            "Channels",
            value=str(get_param(params, "feat_channels", "0")),
            key="feat_channels",
            help="Channel indices to measure (e.g., '0' or '0,1')"
        )

        feat_mask_pattern = st.text_input(
            "Mask Pattern",
            value=str(get_param(params, "feat_mask_pattern", "*_tracked.tif")),
            key="feat_mask_pattern",
            help="File pattern for tracked masks"
        )

    with col2:
        # Voxel Calibration
        st.markdown("**Voxel Calibration**")
        voxel_xy_um = st.number_input(
            "XY Voxel Size (µm)",
            value=float(get_param(params, "voxel_xy_um", 0.16)),
            format="%.3f",
            key="voxel_xy_um",
            help="Auto-populated from Load Data metadata"
        )

        voxel_z_um = st.number_input(
            "Z Voxel Size (µm)",
            value=float(get_param(params, "voxel_z_um", 0.5)),
            format="%.3f",
            key="voxel_z_um",
            help="Auto-populated from Load Data metadata"
        )

        st.caption("💡 Voxel sizes are used to calibrate gpu_volume measurements (µm³)")

    # Timepoint Range
    st.markdown("### Timepoint Range")
    col3, col4 = st.columns(2)

    with col3:
        feat_t_start = st.number_input(
            "Start Timepoint",
            value=int(get_param(params, "feat_t_start", 1)),
            min_value=1,
            key="feat_t_start",
            help="First timepoint to process (1-based)"
        )

    with col4:
        feat_t_stop_str = str(get_param(params, "feat_t_stop", "auto"))
        if feat_t_stop_str == "auto":
            feat_t_stop_default = -1
        else:
            try:
                feat_t_stop_default = int(feat_t_stop_str)
            except:
                feat_t_stop_default = -1

        feat_t_stop = st.number_input(
            "Stop Timepoint",
            value=feat_t_stop_default,
            min_value=-1,
            key="feat_t_stop",
            help="Last timepoint to process (-1 or 0 = auto/all)"
        )

    # Performance & Parallelism Expander
    with st.expander("⚙️ Performance & Parallelism Settings"):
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
    with st.expander("🎮 GPU Configuration"):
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
    with st.expander("📊 Normalization Options"):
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
    with st.expander("💾 Output Options"):
        feat_out_csv_name = st.text_input(
            "Output CSV Filename",
            value=str(get_param(params, "feat_out_csv_name", "features.csv")),
            key="feat_out_csv_name",
            help="Name of output CSV file"
        )

    # Save Button
    st.markdown("---")
    if st.button("Save Feature Settings", use_container_width=True):
        # Convert gpu_metrics list to comma-separated string
        feat_gpu_metrics_str = ",".join(feat_gpu_metrics) if feat_gpu_metrics else "gpu_volume,int_mean"

        # Convert t_stop to string (handle auto case)
        feat_t_stop_str = "auto" if feat_t_stop <= 0 else str(feat_t_stop)

        updates = {
            "feat_gpu_metrics": feat_gpu_metrics_str,
            "voxel_xy_um": str(voxel_xy_um),
            "voxel_z_um": str(voxel_z_um),
            "feat_channels": feat_channels,
            "feat_mask_pattern": feat_mask_pattern,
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
        }
        params = update_params_csv(params_csv_path, updates, stage_hint="features")
        st.success("✓ Feature settings saved")

    # Run Features Button
    st.markdown("---")
    st.markdown("### Run Feature Extraction")

    if st.button("▶ Run Features", key="run_features", use_container_width=True, type="primary"):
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
                    st.error("❌ No dataset paths loaded. Please upload CSV in Load Data tab")
                    st.stop()

                # Batch mode - process all files
                from bfs2.features.batch_features import features_batch_from_csv

                def progress_callback(current, total, filename):
                    progress_bar.progress(current / total)
                    status_text.markdown(f"**Extracting features {current}/{total} - {Path(filename).name}...**")

                def output_callback(message):
                    with output_container:
                        st.text(message)

                batch_logger = features_batch_from_csv(
                    dataset_paths=dataset_paths,
                    output_base_dir=project_root / "FEATURES",
                    params=params,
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
                    with open(batch_logger.log_file, 'r') as f:
                        log_data = f.read()
                    st.download_button(
                        label="Download Batch Processing Log",
                        data=log_data,
                        file_name=batch_logger.log_file.name,
                        mime="text/csv"
                    )

            else:
                # Single path mode - original behavior
                raw = get_param(params, "raw", "")
                track_dir = str(project_root / "TRACK")
                if not Path(track_dir).exists():
                    st.error("❌ Tracking output directory not found. Please run tracking first.")
                    st.stop()

                features_output = run_features(raw, track_dir, project_root, params)
                progress_bar.progress(1.0)
                status_text.markdown("**Feature Extraction Complete!**")
                st.success(f"Features output: {features_output}")

        except Exception as e:
            st.error(f"Feature extraction failed: {e}")
            import traceback
            st.code(traceback.format_exc())

# ==================== TAB: VISUALIZE ====================

with tabs[5]:
    st.subheader("Visualize")

    # Ensure project_root is a Path object for this tab
    proj_root_path = Path(project_root) if not isinstance(project_root, Path) else project_root

    # Determine default raw directory
    denoised_path = proj_root_path / "Denoised"
    raw_path = proj_root_path / "Raw"
    default_raw_dir = ""
    if denoised_path.exists():
        default_raw_dir = str(denoised_path)
    elif raw_path.exists():
        default_raw_dir = str(raw_path)
    else:
        default_raw_dir = get_param(params, "raw", "")

    raw_dir_view = st.text_input(
        "Raw Directory",
        value=default_raw_dir,
        key="raw_dir_view"
    )

    # Determine default mask directory
    track_path = proj_root_path / "TRACK"
    seg_path = proj_root_path / "segment"
    default_mask_dir = str(track_path) if track_path.exists() else str(seg_path)

    mask_dir_view = st.text_input(
        "Mask Directory (TRACK or SEG)",
        value=default_mask_dir,
        key="mask_dir_view"
    )

    if st.button("Launch Napari Viewer"):
        launch_napari_viewer(raw_dir_view, mask_dir_view)

# ==================== TAB: PIPELINE ====================

with tabs[6]:
    st.subheader("Sequential Pipeline Execution")

    st.markdown("Select stages to run:")

    col1, col2, col3 = st.columns(3)

    with col1:
        run_preprocess = st.checkbox("Preprocess (BR → Atten → Denoise)", value=True, key="pipeline_preprocess")
        run_segment = st.checkbox("Segment", value=True, key="pipeline_segment")

    with col2:
        run_track = st.checkbox("Track", value=True, key="pipeline_track")
        run_features = st.checkbox("Features", value=True, key="pipeline_features")

    with col3:
        run_visualize = st.checkbox("Visualize", value=False, key="pipeline_visualize")

    st.markdown("---")

    if st.button("Run Pipeline", type="primary", use_container_width=True):
        # Check if we're in CSV batch mode
        input_mode = st.session_state.get('input_mode', 'Single Path')
        dataset_paths = st.session_state.get('dataset_paths', None)

        # Validate inputs based on mode
        if input_mode == "Single Path":
            raw = get_param(params, "raw", "")
            # Check if path exists locally or is a URL
            if not raw or not (is_url_path(raw) or Path(raw).exists()):
                st.error("Valid raw input path required")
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

        stages_to_run = []
        if run_preprocess:
            stages_to_run.append("preprocess")
        if run_segment:
            stages_to_run.append("segment")
        if run_track:
            stages_to_run.append("track")
        if run_features:
            stages_to_run.append("features")
        if run_visualize:
            stages_to_run.append("visualize")

        total_stages = len(stages_to_run)
        if total_stages == 0:
            st.warning("No stages selected")
            st.stop()

        current_stage = 0

        # Stage outputs
        denoise_output = None
        seg_output = None
        track_output = None
        feat_output = None
        batch_logger = None

        try:
            # Stage 1: Preprocessing (Black Ref → Attenuation → Denoise)
            if "preprocess" in stages_to_run:
                status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Preprocessing...**")

                # Check preprocessing flags
                blackref_enabled = get_param(params, "blackref_enabled", False)
                zatt_enabled = get_param(params, "zatt_enabled", False)
                denoise_enabled = get_param(params, "denoise_enabled", False)

                # Validate: attenuation requires BR first
                if zatt_enabled and not blackref_enabled:
                    st.error("❌ Attenuation correction requires Black Reference Subtraction to be enabled first.\n\n"
                            "Reason: Fixed pattern noise must be removed before applying gain corrections.")
                    st.stop()

                if input_mode == "CSV File of Paths":
                    # Batch mode not yet implemented for full preprocessing chain
                    st.warning("⚠️ Batch mode for full preprocessing chain not yet implemented. Use single file mode.")
                    st.stop()
                else:
                    # Single path mode - chain preprocessing steps
                    raw = get_param(params, "raw", "")
                    current_dir = raw  # Start with raw

                    # Stage 1a: Black Reference (if enabled)
                    if blackref_enabled:
                        status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Preprocessing - Black Reference...**")
                        current_dir = run_black_reference(current_dir, project_root, params)

                    # Stage 1b: Z-Attenuation (if enabled)
                    if zatt_enabled:
                        status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Preprocessing - Z-Attenuation...**")
                        current_dir = run_z_attenuation(current_dir, project_root, params)

                    # Stage 1c: Denoise (if enabled)
                    if denoise_enabled:
                        from bfs2.preprocessing.crop import get_output_folder_name_with_crop

                        status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Preprocessing - Denoise...**")

                        # Determine base folder name based on preprocessing chain
                        if blackref_enabled and zatt_enabled:
                            base_folder_name = "BlackRefSubtracted_AttenuationCorrected_Denoised"
                        elif blackref_enabled:
                            base_folder_name = "BlackRefSubtracted_Denoised"
                        else:
                            base_folder_name = "Raw_Denoised"

                        # Add crop suffix if enabled (automatically follows Load Data tab setting)
                        output_folder_name = get_output_folder_name_with_crop(base_folder_name, params)

                        current_dir = run_denoise_cp3(
                            current_dir,
                            project_root,
                            params,
                            scene,
                            output_folder_name=output_folder_name
                        )

                    denoise_output = current_dir  # Final preprocessing output

                current_stage += 1
                progress_bar.progress(current_stage / total_stages)

            # Stage 2: Segment
            if "segment" in stages_to_run:
                status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Segmenting...**")

                if input_mode == "CSV File of Paths":
                    # Batch mode - process all files
                    from bfs2.segmentation.orchestrator import segment_batch_from_csv

                    nuclei_ch = int(get_param(params, "nuclei_channel_index", "0"))
                    cyto_ch = int(get_param(params, "cyto_channel_index", "1"))

                    def seg_progress_callback(current, total, filename):
                        progress_bar.progress((current_stage + (current / total)) / total_stages)
                        status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Segmenting {current}/{total} - {Path(filename).name}...**")

                    def seg_output_callback(message):
                        pass  # Suppress segment output in pipeline mode

                    batch_logger = segment_batch_from_csv(
                        dataset_paths=dataset_paths,
                        output_base_dir=project_root / "segment",
                        params=params,
                        nuclei_channel=nuclei_ch,
                        cyto_channel=cyto_ch,
                        progress_callback=seg_progress_callback,
                        output_callback=seg_output_callback,
                    )
                    seg_output = str(project_root / "segment")
                else:
                    # Single path mode
                    # Use final preprocessing output (if available) or fall back to raw
                    if denoise_output:
                        # denoise_output is already the final preprocessed directory
                        # (e.g., BlackRefSubtracted_AttenuationCorrected_Denoised)
                        seg_input = denoise_output
                    else:
                        # No preprocessing ran - use raw input
                        seg_input = raw

                    seg_output = run_segmentation(seg_input, project_root, params)

                current_stage += 1
                progress_bar.progress(current_stage / total_stages)

            # Stage 3: Track
            if "track" in stages_to_run:
                status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Tracking...**")

                if input_mode == "CSV File of Paths":
                    # Batch mode - process all files
                    from bfs2.tracking.batch_tracking import track_batch_from_csv

                    def track_progress_callback(current, total, filename):
                        progress_bar.progress((current_stage + (current / total)) / total_stages)
                        status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Tracking {current}/{total} - {Path(filename).name}...**")

                    def track_output_callback(message):
                        pass  # Suppress track output in pipeline mode

                    batch_logger = track_batch_from_csv(
                        dataset_paths=dataset_paths,
                        output_base_dir=project_root / "TRACK",
                        params=params,
                        track_function=run_tracking,
                        max_workers=int(params.get("track_max_workers", 1)),
                        progress_callback=track_progress_callback,
                        output_callback=track_output_callback,
                    )
                    track_output = str(project_root / "TRACK")
                else:
                    # Single path mode
                    if not seg_output:
                        seg_output = str(project_root / "SEG")
                    track_output = run_tracking(seg_output, project_root, params)

                current_stage += 1
                progress_bar.progress(current_stage / total_stages)

            # Stage 4: Features
            if "features" in stages_to_run:
                status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Extracting Features...**")

                if input_mode == "CSV File of Paths":
                    # Batch mode - process all files
                    from bfs2.features.batch_features import features_batch_from_csv

                    def feat_progress_callback(current, total, filename):
                        progress_bar.progress((current_stage + (current / total)) / total_stages)
                        status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Features {current}/{total} - {Path(filename).name}...**")

                    def feat_output_callback(message):
                        pass  # Suppress features output in pipeline mode

                    batch_logger = features_batch_from_csv(
                        dataset_paths=dataset_paths,
                        output_base_dir=project_root / "FEATURES",
                        params=params,
                        features_function=run_features,
                        progress_callback=feat_progress_callback,
                        output_callback=feat_output_callback,
                    )
                    feat_output = str(project_root / "FEATURES")
                else:
                    # Single path mode
                    if not track_output:
                        track_output = str(project_root / "TRACK")
                    feat_output = run_features(raw, track_output, project_root, params)

                current_stage += 1
                progress_bar.progress(current_stage / total_stages)

            # Stage 5: Visualize
            if "visualize" in stages_to_run:
                status_text.markdown(f"**Stage {current_stage + 1}/{total_stages}: Launching Viewer...**")
                raw_dir = str(Path(denoise_output) / "Denoised") if denoise_output else raw
                mask_dir = track_output if track_output else seg_output
                if mask_dir:
                    launch_napari_viewer(raw_dir, mask_dir)
                current_stage += 1
                progress_bar.progress(current_stage / total_stages)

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
                    with open(batch_logger.log_file, 'r') as f:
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

        except Exception as e:
            status_text.markdown(f"**Error at stage {current_stage + 1}/{total_stages}**")
            st.error(f"Pipeline failed: {e}")
            import traceback
            st.code(traceback.format_exc())

# ==================== FOOTER ====================

st.markdown("---")
st.caption(f"BFS 2.0 Pipeline | Project: {project_root}")
