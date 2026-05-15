"""
Preprocessing orchestrator for BFS 2.0 pipeline.

Coordinates preprocessing stages:
1. Raw extraction from ND2/CZI/OME-ZARR via BioIO
2. Black reference subtraction / pixel offset correction
3. Z-attenuation and photobleaching correction
4. Cellpose 3 denoising

This module provides bridge functions for the new typed API.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

from bfs2.io.metadata_extractor import get_zarr_parent_if_resolution_level, is_zarr_directory
from bfs2.utils.gpu_scheduler import (
    GPUDeviceScheduler,
    autotune_gpu_slots_per_device,
    bind_gpu_device,
    format_gpu_runtime_summary,
    resolve_gpu_devices,
)

logger = logging.getLogger(__name__)


def is_raw_format(path: Path | str) -> bool:
    """Check if path is a raw image format that needs BioIO extraction."""
    path_str = str(path).lower()

    # URLs are always raw format (OME-ZARR)
    if path_str.startswith(("http://", "https://", "s3://", "gs://")):
        return True

    # Check for zarr directory (handles paths like .zarr/0 where suffix is not .zarr)
    if is_zarr_directory(str(path)):
        return True

    # Check file extension
    suffix = Path(path_str).suffix.lower()
    return suffix in [".nd2", ".czi", ".zarr"]


def is_csv_file(path: Path | str) -> bool:
    """Check if path is a CSV file."""
    return str(path).lower().endswith(".csv")


def run_preprocessing_pipeline(
    input_path: Path | str,
    output_dir: Path,
    channels: list[str] | None = None,
    scene: str | None = None,
    timepoint_range: str | None = None,
    # Output options
    save_raw: bool = False,
    # Black reference settings
    black_reference: bool = False,
    black_reference_mode: str = "image",
    black_reference_offset: int = 100,
    black_reference_path: Path | None = None,
    # Z-attenuation settings
    z_attenuation: bool = False,
    z_attenuation_model: str = "exp",
    # Denoise settings
    denoise: bool = True,
    denoise_model: str = "denoise_cyto3",
    # Cropping
    crop_enabled: bool = False,
    crop_percentage: int = 20,
    # Callbacks
    progress_callback=None,
    # Full params dict from processing_parameters.csv (for channel metadata, etc.)
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run the preprocessing pipeline.

    This orchestrates all preprocessing stages in sequence:
    1. Raw extraction (if input is ND2/CZI/OME-ZARR)
    2. Black reference subtraction (if enabled)
    3. Z-attenuation correction (if enabled)
    4. Denoising (if enabled)

    Parameters
    ----------
    input_path : Path
        Input file or directory path. Can be:
        - CSV file with list of paths
        - ND2/CZI/OME-ZARR file or URL
        - Directory of TIFFs
    output_dir : Path
        Output directory for preprocessed data
    channels : list[str], optional
        Channels to process (None = all)
    scene : str, optional
        Scene selection
    timepoint_range : str, optional
        Timepoint range (e.g., "1-10")
    black_reference : bool
        Enable black reference subtraction
    black_reference_mode : str
        Mode: "image" or "offset"
    black_reference_offset : int
        Pixel offset value (for offset mode)
    z_attenuation : bool
        Enable z-attenuation correction
    z_attenuation_model : str
        Model: "exp", "ma", or "none"
    denoise : bool
        Enable Cellpose 3 denoising
    denoise_model : str
        Denoise model name
    crop_enabled : bool
        Enable test cropping
    crop_percentage : int
        Crop percentage
    progress_callback : callable, optional
        Progress callback(stage, current, total, message)

    Returns
    -------
    dict
        Result dictionary with:
        - output_dir: Path to final output
        - stages_run: list of stages executed
        - channels_processed: list of channels
        - success: bool
    """
    from .raw_extraction import is_url_path

    # Don't convert URLs to Path (would mangle the URL on Windows)
    input_path_str = str(input_path)
    if not is_url_path(input_path_str):
        input_path = Path(input_path)
    else:
        input_path = input_path_str  # Keep URL as string
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Start with extra_params (full processing_parameters.csv content) if provided
    # This includes channel metadata (channel_count, ch0_name, etc.) needed by z-attenuation
    params = dict(extra_params) if extra_params else {}

    # Override with explicit function arguments (these take precedence)
    params.update(
        {
            "save_raw": str(save_raw).lower(),
            "blackref_enabled": str(black_reference),
            "blackref_mode": black_reference_mode,
            "blackref_pixel_offset": str(black_reference_offset),
            "zatt_enabled": str(z_attenuation),
            "zatt_z_model": z_attenuation_model,
            "denoise_enabled": str(denoise),
            "denoise_model": denoise_model,
            "crop_enabled": str(crop_enabled),
            "crop_percentage": str(crop_percentage),
        }
    )

    if channels:
        params["channels_to_process"] = ",".join(channels)
    if scene:
        params["scene"] = scene
    if timepoint_range:
        params["tp_range"] = timepoint_range

    try:
        # Determine input type and get list of files to process
        if is_csv_file(input_path):
            # CSV mode: read file paths from CSV
            logger.info(f"Reading file paths from CSV: {input_path}")
            return _process_csv_batch(
                csv_path=input_path,
                output_dir=output_dir,
                params=params,
                black_reference=black_reference,
                black_reference_mode=black_reference_mode,
                black_reference_offset=black_reference_offset,
                black_reference_path=black_reference_path,
                z_attenuation=z_attenuation,
                z_attenuation_model=z_attenuation_model,
                denoise=denoise,
                denoise_model=denoise_model,
                progress_callback=progress_callback,
            )
        elif is_raw_format(input_path) or str(input_path).startswith(("http://", "https://")):
            # Single raw file: extract and process
            logger.info(f"Processing raw format file: {input_path}")
            return _process_single_raw_file(
                raw_path=str(input_path),
                output_dir=output_dir,
                params=params,
                black_reference=black_reference,
                black_reference_mode=black_reference_mode,
                black_reference_offset=black_reference_offset,
                black_reference_path=black_reference_path,
                z_attenuation=z_attenuation,
                z_attenuation_model=z_attenuation_model,
                denoise=denoise,
                denoise_model=denoise_model,
                progress_callback=progress_callback,
            )
        elif isinstance(input_path, Path) and input_path.is_dir():
            # TIFF directory: process directly
            logger.info(f"Processing TIFF directory: {input_path}")
            return _process_tiff_directory(
                tiff_dir=input_path,
                output_dir=output_dir,
                params=params,
                black_reference=black_reference,
                black_reference_mode=black_reference_mode,
                black_reference_offset=black_reference_offset,
                black_reference_path=black_reference_path,
                z_attenuation=z_attenuation,
                z_attenuation_model=z_attenuation_model,
                denoise=denoise,
                denoise_model=denoise_model,
                progress_callback=progress_callback,
            )
        else:
            raise ValueError(
                f"Unsupported input type: {input_path}. "
                f"Expected CSV file, raw format (ND2/CZI/OME-ZARR), or TIFF directory."
            )

    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        return {
            "output_dir": None,
            "stages_run": [],
            "channels_processed": [],
            "success": False,
            "error": str(e),
        }


def _process_csv_row(
    row,
    path_col: str,
    output_dir: Path,
    params: dict,
    black_reference: bool,
    black_reference_mode: str,
    black_reference_offset: int,
    black_reference_path: Path | None,
    z_attenuation: bool,
    z_attenuation_model: str,
    denoise: bool,
    denoise_model: str,
) -> dict[str, Any]:
    """Process a single CSV row (one file/scene combination) through ALL stages."""

    file_path = row[path_col]

    # Get per-file settings from CSV columns
    # Support both 'scene' (singular) and 'scenes' (plural) column names
    file_scene = None
    if "scene" in row.index and pd.notna(row.get("scene")):
        file_scene = str(int(row["scene"]))  # Single scene index as string
    elif "scenes" in row.index and pd.notna(row.get("scenes")):
        file_scene = str(row["scenes"])  # Could be "all" or "0,1,2"

    # Build tp_range from tp_start/tp_end columns if present
    file_tp_range = None
    if "tp_start" in row.index and "tp_end" in row.index:
        tp_start = row.get("tp_start")
        tp_end = row.get("tp_end")
        # Check for non-empty, non-NaN values
        tp_start_valid = pd.notna(tp_start) and str(tp_start).strip() != ""
        tp_end_valid = pd.notna(tp_end) and str(tp_end).strip() != ""
        if tp_start_valid and tp_end_valid:
            tp_start_int = int(tp_start)
            tp_end_int = int(tp_end)
            # Auto-convert 0-based to 1-based with warning
            if tp_start_int == 0:
                logger.warning(
                    f"tp_start=0 detected - converting to 1-based indexing (tp_start=1, tp_end={tp_end_int + 1}). "
                    f"Timepoints should be 1-based (1 = first timepoint)."
                )
                tp_start_int = 1
                tp_end_int = tp_end_int + 1
            file_tp_range = f"{tp_start_int}-{tp_end_int}"
            logger.info(f"Per-file timepoint range: {file_tp_range}")

    # Get per-file channel selection if present
    file_channels = None
    if "channels" in row.index and pd.notna(row.get("channels")):
        file_channels = str(row["channels"])

    # Create per-file params with overrides
    file_params = dict(params)
    if file_tp_range:
        file_params["tp_range"] = file_tp_range
    if file_channels:
        file_params["channels_to_process"] = file_channels

    # Get per-file crop coordinates from CSV columns
    crop_cols = ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
    has_crop_coords = False
    for col in crop_cols:
        if col in row.index and pd.notna(row[col]):
            file_params[col] = int(row[col])  # Ensure integer type
            has_crop_coords = True

    if has_crop_coords:
        logger.info(
            f"Per-file crop coords: Z[{file_params.get('crop_z_min', '?')}:{file_params.get('crop_z_max', '?')}], "
            f"Y[{file_params.get('crop_y_min', '?')}:{file_params.get('crop_y_max', '?')}], "
            f"X[{file_params.get('crop_x_min', '?')}:{file_params.get('crop_x_max', '?')}]"
        )

    # Also get crop_use_specific_timepoint and crop_timepoint if present
    if "crop_use_specific_timepoint" in row.index and pd.notna(row["crop_use_specific_timepoint"]):
        file_params["crop_use_specific_timepoint"] = row["crop_use_specific_timepoint"]
    if "crop_timepoint" in row.index and pd.notna(row["crop_timepoint"]):
        file_params["crop_timepoint"] = int(row["crop_timepoint"])

    # Get per-file br_path from CSV row (overrides global black_reference_path)
    file_br_path = black_reference_path
    if "br_path" in row.index and pd.notna(row.get("br_path")):
        row_br_path = str(row["br_path"]).strip()
        if row_br_path:
            file_br_path = Path(row_br_path)
            logger.info(f"Using per-file BR path from CSV: {file_br_path}")

    # Process this file
    if is_raw_format(file_path) or str(file_path).startswith(("http://", "https://")):
        return _process_single_raw_file(
            raw_path=str(file_path),
            output_dir=output_dir,
            params=file_params,
            black_reference=black_reference,
            black_reference_mode=black_reference_mode,
            black_reference_offset=black_reference_offset,
            black_reference_path=file_br_path,
            z_attenuation=z_attenuation,
            z_attenuation_model=z_attenuation_model,
            denoise=denoise,
            denoise_model=denoise_model,
            scene_override=file_scene,
            progress_callback=None,
        )
    else:
        # Assume TIFF path
        tiff_path = Path(file_path)
        if tiff_path.is_file():
            tiff_path = tiff_path.parent
        return _process_tiff_directory(
            tiff_dir=tiff_path,
            output_dir=output_dir,
            params=file_params,
            black_reference=black_reference,
            black_reference_mode=black_reference_mode,
            black_reference_offset=black_reference_offset,
            black_reference_path=file_br_path,
            z_attenuation=z_attenuation,
            z_attenuation_model=z_attenuation_model,
            denoise=denoise,
            denoise_model=denoise_model,
            progress_callback=None,
        )


def _process_single_stage(
    row,
    path_col: str,
    output_dir: Path,
    params: dict,
    stage: str,
    black_reference: bool,
    black_reference_mode: str,
    black_reference_offset: int,
    black_reference_path: Path | None,
    z_attenuation: bool,
    z_attenuation_model: str,
    denoise: bool,
    denoise_model: str,
    gpu_device: int | None = None,
) -> dict[str, Any]:
    """Process a SINGLE preprocessing stage for one CSV row.

    This function is used by stage-by-stage processing to ensure all scenes
    complete one stage before any scene starts the next stage.

    Parameters
    ----------
    row : pd.Series
        CSV row data
    path_col : str
        Name of the column containing file paths
    output_dir : Path
        Base output directory
    params : dict
        Processing parameters
    stage : str
        Stage to run: "save_raw", "extraction", "black_reference", "z_attenuation", "denoise"
    """
    from .crop import get_crop_suffix, get_output_folder_name_with_crop
    from .raw_extraction import extract_scenes_to_tiff, get_path_stem, is_url_path

    file_path = row[path_col]

    # Get per-file settings from CSV columns
    file_scene = None
    if "scene" in row.index and pd.notna(row.get("scene")):
        file_scene = str(int(row["scene"]))
    elif "scenes" in row.index and pd.notna(row.get("scenes")):
        file_scene = str(row["scenes"])

    # Build tp_range from tp_start/tp_end columns if present
    file_tp_range = None
    if "tp_start" in row.index and "tp_end" in row.index:
        tp_start = row.get("tp_start")
        tp_end = row.get("tp_end")
        # Check for non-empty, non-NaN values
        tp_start_valid = pd.notna(tp_start) and str(tp_start).strip() != ""
        tp_end_valid = pd.notna(tp_end) and str(tp_end).strip() != ""
        if tp_start_valid and tp_end_valid:
            tp_start_int = int(tp_start)
            tp_end_int = int(tp_end)
            # Auto-convert 0-based to 1-based with warning
            if tp_start_int == 0:
                logger.warning(
                    f"tp_start=0 detected - converting to 1-based indexing (tp_start=1, tp_end={tp_end_int + 1}). "
                    f"Timepoints should be 1-based (1 = first timepoint)."
                )
                tp_start_int = 1
                tp_end_int = tp_end_int + 1
            file_tp_range = f"{tp_start_int}-{tp_end_int}"

    # Create per-file params with overrides
    file_params = dict(params)
    if file_tp_range:
        file_params["tp_range"] = file_tp_range

    # Get per-file crop coordinates from CSV columns
    crop_cols = ["crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
    for col in crop_cols:
        if col in row.index and pd.notna(row[col]):
            file_params[col] = int(row[col])

    # Get per-file br_path from CSV row (overrides global black_reference_path)
    file_br_path = black_reference_path
    if "br_path" in row.index and pd.notna(row.get("br_path")):
        row_br_path = str(row["br_path"]).strip()
        if row_br_path:
            file_br_path = Path(row_br_path)

    # Get file stem for identifying scene subdirectories
    if is_url_path(str(file_path)):
        file_stem = get_path_stem(str(file_path)).replace(".ome", "")
    else:
        file_stem = Path(file_path).stem

    scenes = file_scene or params.get("scene", "all")
    suffix = get_crop_suffix(file_params)

    try:
        # === STAGE: save_raw ===
        if stage == "save_raw":
            raw_dir = output_dir / f"Raw{suffix}"
            raw_dir.mkdir(parents=True, exist_ok=True)

            # Orchestrator-level skip check (avoids calling extract_scenes_to_tiff entirely)
            skip_raw = str(file_params.get("raw_skip_if_exists", "True")).lower() in ("true", "1", "yes")
            if skip_raw:
                raw_skip_triggered = False
                if scenes and scenes.lower() != "all":
                    try:
                        scene_indices_raw = [int(s.strip()) for s in str(scenes).split(",") if s.strip()]
                        raw_skip_triggered = all(
                            (raw_dir / f"{file_stem}_S{s_idx}").exists()
                            and any((raw_dir / f"{file_stem}_S{s_idx}").glob("*.tif"))
                            for s_idx in scene_indices_raw
                        )
                    except (ValueError, AttributeError):
                        pass
                else:
                    # scenes == "all": check for any scene folders with TIFFs
                    scene_dirs = [d for d in raw_dir.iterdir() if d.is_dir() and d.name.startswith(f"{file_stem}_S")] if raw_dir.exists() else []
                    raw_skip_triggered = bool(scene_dirs) and all(any(d.glob("*.tif")) for d in scene_dirs)

                if raw_skip_triggered:
                    logger.info(f"[SKIP] Raw output already exists for {file_stem} scene(s) {scenes} - skipping")
                    return {"success": True, "stage": stage}

            logger.info(f"[{stage}] Extracting raw TIFFs: {file_stem} scene={file_scene}")
            extract_scenes_to_tiff(
                raw_path=str(file_path),
                output_dir=raw_dir,
                params=file_params,
                scenes=scenes,
                apply_offset=None,
                br_image=None,
            )
            return {"success": True, "stage": stage}

        # === STAGE: extraction (raw without correction) ===
        elif stage == "extraction":
            extract_dir = output_dir / f"Raw{suffix}"
            extract_dir.mkdir(parents=True, exist_ok=True)

            # Orchestrator-level skip check
            skip_extract = str(file_params.get("raw_skip_if_exists", "True")).lower() in (
                "true",
                "1",
                "yes",
            )
            if skip_extract:
                ext_skip_triggered = False
                if scenes and scenes.lower() != "all":
                    try:
                        scene_indices_ext = [int(s.strip()) for s in str(scenes).split(",") if s.strip()]
                        ext_skip_triggered = all(
                            (extract_dir / f"{file_stem}_S{s_idx}").exists()
                            and any((extract_dir / f"{file_stem}_S{s_idx}").glob("*.tif"))
                            for s_idx in scene_indices_ext
                        )
                    except (ValueError, AttributeError):
                        pass
                else:
                    # scenes == "all": check for any scene folders with TIFFs
                    scene_dirs = [d for d in extract_dir.iterdir() if d.is_dir() and d.name.startswith(f"{file_stem}_S")] if extract_dir.exists() else []
                    ext_skip_triggered = bool(scene_dirs) and all(any(d.glob("*.tif")) for d in scene_dirs)

                if ext_skip_triggered:
                    logger.info(
                        f"[SKIP] Extraction output already exists for {file_stem} scene(s) {scenes} - skipping"
                    )
                    return {"success": True, "stage": stage}

            logger.info(f"[{stage}] Extracting: {file_stem} scene={file_scene}")
            extract_scenes_to_tiff(
                raw_path=str(file_path),
                output_dir=extract_dir,
                params=file_params,
                scenes=scenes,
                apply_offset=None,
                br_image=None,
            )
            return {"success": True, "stage": stage}

        # === STAGE: black_reference (extraction with offset or BR image) ===
        elif stage == "black_reference":
            if black_reference_mode == "offset":
                extract_dir = output_dir / f"FixedOffsetCorrected{suffix}"
            else:
                extract_dir = output_dir / f"BROffsetCorrected{suffix}"
            extract_dir.mkdir(parents=True, exist_ok=True)

            # Skip if BR output already exists for this scene
            skip_br = str(file_params.get("blackref_skip_if_exists", "True")).lower() in ("true", "1", "yes")
            if skip_br:
                br_skip_triggered = False
                if scenes and scenes.lower() != "all":
                    try:
                        scene_indices_br = [int(s.strip()) for s in str(scenes).split(",") if s.strip()]
                        br_skip_triggered = True
                        for s_idx in scene_indices_br:
                            br_scene_dir = extract_dir / f"{file_stem}_S{s_idx}"
                            if not br_scene_dir.exists() or not any(br_scene_dir.glob("*.tif")):
                                br_skip_triggered = False
                                break
                    except (ValueError, AttributeError):
                        pass
                else:
                    # scenes == "all": check for any scene folders with TIFFs
                    br_scene_dirs = [d for d in extract_dir.iterdir() if d.is_dir() and d.name.startswith(f"{file_stem}_S")] if extract_dir.exists() else []
                    br_skip_triggered = bool(br_scene_dirs) and all(any(d.glob("*.tif")) for d in br_scene_dirs)

                if br_skip_triggered:
                    logger.info(f"[SKIP] BR output already exists for {file_stem} scene(s) {scenes} - skipping")
                    return {"success": True, "stage": stage}

            # Check if we can reuse saved raw TIFFs
            raw_dir = output_dir / f"Raw{suffix}"
            raw_tiffs_exist = raw_dir.exists() and any(
                d.is_dir() and d.name.startswith(file_stem) and any(d.glob("*.tif"))
                for d in raw_dir.iterdir()
                if d.is_dir()
            )

            if black_reference_mode == "offset":
                if raw_tiffs_exist:
                    logger.info(f"[{stage}] Applying offset {black_reference_offset} to saved raw: {file_stem}")
                    from .black_reference import apply_fixed_offset_to_tiffs

                    # Parse channel selection
                    br_channels_to_correct = None
                    br_channels_str = file_params.get("blackref_channels", "all") if file_params else "all"
                    if br_channels_str and str(br_channels_str).lower() != "all":
                        try:
                            br_channels_to_correct = {
                                int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()
                            }
                        except (ValueError, TypeError):
                            br_channels_to_correct = None

                    # Filter to only requested scenes to avoid processing stale folders
                    all_scene_dirs = [d for d in raw_dir.iterdir() if d.is_dir() and d.name.startswith(file_stem)]
                    if scenes and scenes.lower() != "all":
                        try:
                            requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                            scene_subdirs = [
                                d
                                for d in all_scene_dirs
                                if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                            ]
                        except ValueError:
                            scene_subdirs = all_scene_dirs
                    else:
                        scene_subdirs = all_scene_dirs

                    for scene_dir in scene_subdirs:
                        scene_out = extract_dir / scene_dir.name
                        scene_out.mkdir(parents=True, exist_ok=True)
                        apply_fixed_offset_to_tiffs(
                            in_path=str(scene_dir),
                            out_path=str(scene_out),
                            offset_value=black_reference_offset,
                            skip_if_exists=True,
                            channels_to_correct=br_channels_to_correct,
                        )
                else:
                    logger.info(f"[{stage}] Extracting with offset {black_reference_offset}: {file_stem}")
                    extract_scenes_to_tiff(
                        raw_path=str(file_path),
                        output_dir=extract_dir,
                        params=file_params,
                        scenes=scenes,
                        apply_offset=black_reference_offset,
                        br_image=None,
                    )
            else:
                # BR image subtraction mode
                from .black_reference import run_black_reference_subtraction

                # Get input directory (raw or temp extracted)
                if raw_tiffs_exist:
                    input_dir = raw_dir
                else:
                    # Extract to temp
                    temp_dir = output_dir / f"Raw_temp{suffix}"
                    temp_dir.mkdir(parents=True, exist_ok=True)
                    extract_scenes_to_tiff(
                        raw_path=str(file_path),
                        output_dir=temp_dir,
                        params=file_params,
                        scenes=scenes,
                        apply_offset=None,
                        br_image=None,
                    )
                    input_dir = temp_dir

                # Filter to only requested scenes to avoid processing stale folders
                all_scene_dirs = [d for d in input_dir.iterdir() if d.is_dir() and d.name.startswith(file_stem)]
                if scenes and scenes.lower() != "all":
                    try:
                        requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                        scene_subdirs = [
                            d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                        ]
                    except ValueError:
                        scene_subdirs = all_scene_dirs
                else:
                    scene_subdirs = all_scene_dirs

                for scene_dir in scene_subdirs:
                    scene_out = extract_dir / scene_dir.name
                    scene_out.mkdir(parents=True, exist_ok=True)
                    # Use explicit BR path if provided, otherwise auto-detect
                    br_manual = None
                    br_auto = True
                    if file_br_path and file_br_path.exists():
                        # If br_path is a file, use it directly; if directory, search for BR files
                        if file_br_path.is_file():
                            br_manual = {"C0": str(file_br_path)}
                        else:
                            from .black_reference import find_black_reference_files

                            br_manual = {ch: str(p) for ch, p in find_black_reference_files(file_br_path).items()}
                        br_auto = False

                    # Extract scene_index from folder name for per-scene QC outputs
                    scene_match = re.search(r"_S(\d+)$", scene_dir.name)
                    scene_idx = int(scene_match.group(1)) if scene_match else 0

                    # Build crop_region from file_params if present
                    crop_region = None
                    crop_keys = ["crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
                    if any(file_params.get(k) for k in crop_keys):
                        crop_region = {k: int(file_params.get(k, 0)) for k in crop_keys if file_params.get(k)}

                    # Parse channel_name_map for BR channel matching
                    channel_name_map = None
                    channel_name_map_str = file_params.get("channel_name_map", "") if file_params else ""
                    if channel_name_map_str:
                        try:
                            channel_name_map = json.loads(channel_name_map_str)
                        except (json.JSONDecodeError, TypeError):
                            channel_name_map = None

                    # Parse blackref_channels selection (same pattern as zatt_channels)
                    br_channels_to_correct = None
                    br_channels_str = file_params.get("blackref_channels", "all") if file_params else "all"
                    if br_channels_str and str(br_channels_str).lower() != "all":
                        try:
                            br_channels_to_correct = {
                                int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()
                            }
                        except (ValueError, TypeError):
                            br_channels_to_correct = None

                    run_black_reference_subtraction(
                        in_path=str(scene_dir),
                        out_path=str(scene_out),
                        br_auto_detect=br_auto,
                        br_manual_paths=br_manual,
                        skip_if_exists=True,
                        workers=int(file_params.get("cpu_workers", 8)) if file_params else 8,
                        scene_index=scene_idx,
                        crop_region=crop_region,
                        channel_name_map=channel_name_map,
                        channels_to_correct=br_channels_to_correct,
                        params_dict=file_params,
                    )

            return {"success": True, "stage": stage}

        # === STAGE: z_attenuation ===
        elif stage == "z_attenuation":
            from .z_attenuation import run_z_attenuation_correction

            # Find input directory from previous stage
            if black_reference and black_reference_mode == "offset":
                input_base = output_dir / f"FixedOffsetCorrected{suffix}"
                output_base = "FixedOffsetCorrected_AttenuationCorrected"
            elif black_reference and black_reference_mode == "image":
                input_base = output_dir / f"BROffsetCorrected{suffix}"
                output_base = "BROffsetCorrected_AttenuationCorrected"
            else:
                input_base = output_dir / f"Raw{suffix}"
                output_base = "Raw_AttenuationCorrected"

            za_folder = get_output_folder_name_with_crop(output_base, file_params)
            za_output = output_dir / za_folder
            za_output.mkdir(parents=True, exist_ok=True)

            # Filter to only requested scenes to avoid processing stale folders
            all_scene_dirs = [d for d in input_base.iterdir() if d.is_dir() and d.name.startswith(file_stem)]
            if scenes and scenes.lower() != "all":
                try:
                    requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                    scene_subdirs = [
                        d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                    ]
                except ValueError:
                    scene_subdirs = all_scene_dirs
            else:
                scene_subdirs = all_scene_dirs

            for scene_dir in scene_subdirs:
                scene_out = za_output / scene_dir.name
                scene_out.mkdir(parents=True, exist_ok=True)

                logger.info(f"[{stage}] Processing: {scene_dir.name}")
                with bind_gpu_device(gpu_device):
                    run_z_attenuation_correction(
                        input_dir=str(scene_dir),
                        output_dir=str(scene_out),
                        z_model=z_attenuation_model,
                        use_gpu=file_params.get("zatt_use_gpu", True),
                        skip_if_exists=True,
                        params_dict=file_params,
                        regenerate_plots_only=file_params.get("zatt_regenerate_plots_only", False),
                    )

            return {"success": True, "stage": stage}

        # === STAGE: denoise ===
        elif stage == "denoise":
            from .denoise import denoise_cp3

            # Find input directory from previous stage
            if z_attenuation:
                if black_reference and black_reference_mode == "offset":
                    input_base_name = "FixedOffsetCorrected_AttenuationCorrected"
                elif black_reference and black_reference_mode == "image":
                    input_base_name = "BROffsetCorrected_AttenuationCorrected"
                else:
                    input_base_name = "Raw_AttenuationCorrected"
                output_base = f"{input_base_name}_Denoised"
            else:
                if black_reference and black_reference_mode == "offset":
                    input_base_name = "FixedOffsetCorrected"
                elif black_reference and black_reference_mode == "image":
                    input_base_name = "BROffsetCorrected"
                else:
                    input_base_name = "Raw"
                output_base = f"{input_base_name}_Denoised"

            input_folder = get_output_folder_name_with_crop(input_base_name, file_params)
            input_base = output_dir / input_folder

            dn_folder = get_output_folder_name_with_crop(output_base, file_params)
            dn_output = output_dir / dn_folder

            # Build denoise params
            denoise_params = dict(file_params)
            denoise_params["denoise_model"] = denoise_model
            cp3_python = file_params.get("cp3_python", "")
            cp3_env_name = file_params.get("cp3_env_name", "bfs2-cp3")

            # Filter to only requested scenes to avoid processing stale folders
            all_scene_dirs = [d for d in input_base.iterdir() if d.is_dir() and d.name.startswith(file_stem)]
            if scenes and scenes.lower() != "all":
                try:
                    requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                    scene_subdirs = [
                        d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                    ]
                except ValueError:
                    scene_subdirs = all_scene_dirs
            else:
                scene_subdirs = all_scene_dirs

            for scene_dir in scene_subdirs:
                scene_out = dn_output / scene_dir.name
                scene_out.mkdir(parents=True, exist_ok=True)

                logger.info(f"[{stage}] Denoising: {scene_dir.name}")
                # Denoise manages its own multi-GPU parallelism via subprocess.
                # Do NOT restrict CUDA_VISIBLE_DEVICES — the subprocess needs
                # to see ALL GPUs so it can load one model per device and
                # round-robin timepoints across them for parallel inference.
                denoise_cp3(
                    raw_path=str(scene_dir),
                    output_dir=scene_out,
                    params=denoise_params,
                    scene_idx=None,
                    cp3_python=cp3_python if cp3_python else None,
                    cp3_env_name=cp3_env_name,
                    gpu_device=None,
                )

            return {"success": True, "stage": stage}

        else:
            return {"success": False, "error": f"Unknown stage: {stage}"}

    except Exception as e:
        logger.error(f"[{stage}] Failed for {file_stem}: {e}")
        return {"success": False, "error": str(e), "stage": stage}


def _process_csv_batch(
    csv_path: Path,
    output_dir: Path,
    params: dict,
    black_reference: bool,
    black_reference_mode: str,
    black_reference_offset: int,
    black_reference_path: Path | None,
    z_attenuation: bool,
    z_attenuation_model: str,
    denoise: bool,
    denoise_model: str,
    progress_callback=None,
) -> dict[str, Any]:
    """Process batch of files from CSV.

    When multiple rows share the same source file (e.g., different scenes from same ND2),
    they are processed in parallel to maximize throughput.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    # Read CSV
    df = pd.read_csv(csv_path)

    # Find path column (handle various names)
    path_col = None
    for col in ["path", "Path", "file_path", "File Path", "filepath", "FilePath"]:
        if col in df.columns:
            path_col = col
            break

    if path_col is None:
        raise ValueError(f"CSV must have a path column. Found columns: {list(df.columns)}")

    # Filter to selected files if 'selected' column exists
    if "selected" in df.columns:
        df = df[df["selected"]]

    if len(df) == 0:
        raise ValueError("No files selected for processing in CSV")

    logger.info(f"Processing {len(df)} files from CSV")

    stages_run = []
    all_outputs = []

    # Get parallel scene processing setting (default: 4 scenes in parallel)
    parallel_scenes = int(params.get("parallel_scenes", 4))
    requested_gpu_slots = int(params.get("gpu_slots_per_device", 1) or 1)
    gpu_auto_tune = str(params.get("gpu_auto_tune", "True")).lower() in ("true", "1", "yes")
    gpu_devices = resolve_gpu_devices(
        params.get("gpu_devices", params.get("gpu_device", "0")),
        fallback=int(params.get("gpu_device", 0)),
        use_gpu=True,
    )
    if gpu_auto_tune and gpu_devices:
        tuned_slots = [
            autotune_gpu_slots_per_device(
                requested_slots=requested_gpu_slots,
                n_workers=parallel_scenes,
                device=dev,
            )
            for dev in gpu_devices
        ]
        gpu_slots_per_device = max(1, min(tuned_slots)) if tuned_slots else requested_gpu_slots
    else:
        gpu_slots_per_device = max(1, requested_gpu_slots)

    gpu_scheduler = GPUDeviceScheduler(
        devices=gpu_devices,
        slots_per_device=gpu_slots_per_device,
        use_gpu=True,
        label="preprocess",
    )

    # STAGE-BY-STAGE PROCESSING: Process ALL scenes through each stage before moving to next
    # This ensures all raw extractions complete before any offset corrections start, etc.
    # This is the correct approach for multi-scene files from same source.

    unique_files = df[path_col].nunique()
    if unique_files == 1 and len(df) > 1:
        # All rows are different scenes from same file - use stage-by-stage processing
        logger.info(f"Processing {len(df)} scenes STAGE-BY-STAGE (all scenes complete each stage before next)")
        logger.info(f"  Using {parallel_scenes} parallel workers per stage")
        logger.info(
            "  "
            + format_gpu_runtime_summary(
                use_gpu=True,
                devices=gpu_scheduler.devices,
                slots_per_device=gpu_scheduler.slots_per_device if gpu_scheduler.enabled else None,
                auto_tune=gpu_auto_tune,
            )
        )

        # Collect all rows for batch processing
        all_rows = [(idx, row) for idx, row in df.iterrows()]

        # Define the stages to run
        stages_to_run = []
        save_raw = str(params.get("save_raw", "false")).lower() in ("true", "1", "yes")
        if save_raw:
            stages_to_run.append("save_raw")
        if black_reference:
            stages_to_run.append("black_reference")
        else:
            stages_to_run.append("extraction")
        if z_attenuation:
            stages_to_run.append("z_attenuation")
        if denoise:
            stages_to_run.append("denoise")

        logger.info(f"  Stages to run: {stages_to_run}")

        # Process each stage for ALL scenes before moving to next stage
        for stage_name in stages_to_run:
            logger.info(f"=== STAGE: {stage_name.upper()} - Processing all {len(df)} scenes ===")
            stage_use_gpu = False
            if stage_name == "z_attenuation":
                stage_use_gpu = str(params.get("zatt_use_gpu", "True")).lower() in ("true", "1", "yes")
            # Denoise manages its own multi-GPU parallelism internally via
            # subprocess with per-device model loading.  Do NOT acquire a
            # single GPU slot from the scheduler — that would restrict
            # CUDA_VISIBLE_DEVICES to one device and defeat multi-GPU.

            if progress_callback:
                progress_callback("preprocessing", 0, len(df), f"Stage: {stage_name}")

            def process_stage_for_row(row_data, current_stage, assigned_device: int | None):
                idx, row = row_data
                # Build per-row params with crop coordinates from CSV row
                row_params = dict(params) if params else {}
                crop_cols = [
                    "crop_z_min",
                    "crop_z_max",
                    "crop_y_min",
                    "crop_y_max",
                    "crop_x_min",
                    "crop_x_max",
                ]
                for col in crop_cols:
                    if col in row.index and pd.notna(row[col]):
                        row_params[col] = int(row[col])

                return _process_single_stage(
                    row=row,
                    path_col=path_col,
                    output_dir=output_dir,
                    params=row_params,
                    stage=current_stage,
                    black_reference=black_reference,
                    black_reference_mode=black_reference_mode,
                    black_reference_offset=black_reference_offset,
                    black_reference_path=black_reference_path,
                    z_attenuation=z_attenuation,
                    z_attenuation_model=z_attenuation_model,
                    denoise=denoise,
                    denoise_model=denoise_model,
                    gpu_device=assigned_device,
                )

            completed_stage = 0
            with ThreadPoolExecutor(max_workers=parallel_scenes) as executor:
                futures = {
                    executor.submit(
                        _run_stage_row,
                        process_stage_for_row,
                        row_data,
                        stage_name,
                        stage_use_gpu,
                        gpu_scheduler,
                    ): row_data[0]
                    for row_data in all_rows
                }

                for future in as_completed(futures):
                    completed_stage += 1
                    if progress_callback:
                        progress_callback(
                            "preprocessing",
                            completed_stage,
                            len(df),
                            f"Stage {stage_name}: {completed_stage}/{len(df)} scenes",
                        )

                    try:
                        result = future.result()
                        if not result.get("success"):
                            logger.error(f"Stage {stage_name} failed for scene: {result.get('error', 'unknown')}")
                    except Exception as e:
                        logger.error(f"Stage {stage_name} exception: {e}")

            logger.info(f"=== STAGE {stage_name.upper()} COMPLETE: All {len(df)} scenes finished ===")
            stages_run.append(stage_name)

        # Collect final outputs
        from .crop import get_crop_suffix, get_output_folder_name_with_crop

        suffix = get_crop_suffix(params)

        # Determine final output folder based on enabled stages
        if denoise:
            if z_attenuation:
                if black_reference and black_reference_mode == "offset":
                    base = "FixedOffsetCorrected_AttenuationCorrected_Denoised"
                elif black_reference and black_reference_mode == "image":
                    base = "BROffsetCorrected_AttenuationCorrected_Denoised"
                else:
                    base = "Raw_AttenuationCorrected_Denoised"
            else:
                if black_reference and black_reference_mode == "offset":
                    base = "FixedOffsetCorrected_Denoised"
                elif black_reference and black_reference_mode == "image":
                    base = "BROffsetCorrected_Denoised"
                else:
                    base = "Raw_Denoised"
            final_folder = get_output_folder_name_with_crop(base, params)
        elif z_attenuation:
            if black_reference and black_reference_mode == "offset":
                base = "FixedOffsetCorrected_AttenuationCorrected"
            elif black_reference and black_reference_mode == "image":
                base = "BROffsetCorrected_AttenuationCorrected"
            else:
                base = "Raw_AttenuationCorrected"
            final_folder = get_output_folder_name_with_crop(base, params)
        elif black_reference and black_reference_mode == "offset":
            final_folder = f"FixedOffsetCorrected{suffix}"
        elif black_reference and black_reference_mode == "image":
            final_folder = f"BROffsetCorrected{suffix}"
        else:
            final_folder = f"Raw{suffix}"

        final_output = output_dir / final_folder

        return {
            "output_dir": final_output,
            "stages_run": stages_run,
            "channels_processed": [],
            "success": True,
            "files_processed": len(df),
        }

    # Sequential processing for different source files (original behavior)
    for idx, row in df.iterrows():
        file_path = row[path_col]

        if progress_callback:
            progress_callback("preprocessing", idx, len(df), f"Processing {Path(file_path).name}")

        result = _process_csv_row(
            row=row,
            path_col=path_col,
            output_dir=output_dir,
            params=params,
            black_reference=black_reference,
            black_reference_mode=black_reference_mode,
            black_reference_offset=black_reference_offset,
            black_reference_path=black_reference_path,
            z_attenuation=z_attenuation,
            z_attenuation_model=z_attenuation_model,
            denoise=denoise,
            denoise_model=denoise_model,
        )

        if result.get("success"):
            all_outputs.append(result.get("output_dir"))
            stages_run = result.get("stages_run", [])

    return {
        "output_dir": output_dir,
        "stages_run": stages_run,
        "channels_processed": [],
        "success": True,
        "files_processed": len(all_outputs),
    }


def _run_stage_row(
    stage_fn,
    row_data,
    stage_name: str,
    stage_use_gpu: bool,
    gpu_scheduler: GPUDeviceScheduler,
):
    """Execute one stage row with optional GPU slot + device assignment."""
    if stage_use_gpu and gpu_scheduler.enabled:
        assigned_device = gpu_scheduler.next_device()
        with gpu_scheduler.acquire(assigned_device) as active_device:
            return stage_fn(row_data, stage_name, active_device)
    return stage_fn(row_data, stage_name, None)


def _process_single_raw_file(
    raw_path: str,
    output_dir: Path,
    params: dict,
    black_reference: bool,
    black_reference_mode: str,
    black_reference_offset: int,
    black_reference_path: Path | None,
    z_attenuation: bool,
    z_attenuation_model: str,
    denoise: bool,
    denoise_model: str,
    scene_override: str | None = None,
    progress_callback=None,
) -> dict[str, Any]:
    """Process a single raw format file (ND2/CZI/OME-ZARR)."""
    from .crop import get_crop_suffix
    from .raw_extraction import extract_scenes_to_tiff, get_path_stem, is_url_path

    # Normalize zarr resolution-level paths (e.g., .zarr/0 → .zarr) for BioImage
    raw_path = get_zarr_parent_if_resolution_level(raw_path)

    stages_run = []

    # Determine scene selection
    scenes = scene_override or params.get("scene", "all")

    # Get the file stem for this specific file - used to identify its scene subdirectories
    if is_url_path(raw_path):
        file_stem = get_path_stem(raw_path).replace(".ome", "")
    else:
        file_stem = Path(raw_path).stem

    # Compute expected scene suffix for skip-if-exists checks
    # When processing a single scene (e.g., from CSV row), use that scene's suffix
    # When processing all scenes, default to checking S0
    def get_expected_scene_suffix(scenes_str: str) -> str:
        """Get expected scene suffix (e.g., '_S0', '_S1') for skip-if-exists checks."""
        if scenes_str and scenes_str != "all":
            # Single scene or first scene in list
            try:
                first_scene = int(str(scenes_str).split(",")[0].strip())
                return f"_S{first_scene}"
            except (ValueError, IndexError):
                pass
        return "_S0"  # Default to S0

    expected_scene_suffix = get_expected_scene_suffix(scenes)
    logger.debug(f"Processing file {file_stem} with scenes={scenes}, expected suffix={expected_scene_suffix}")

    # Check if save_raw is enabled
    save_raw = str(params.get("save_raw", "false")).lower() in ("true", "1", "yes")
    suffix = get_crop_suffix(params)

    # Stage 0: Save raw TIFFs if requested (before any corrections)
    # This also serves as the input for subsequent steps to avoid re-downloading
    raw_tiffs_dir = None  # Track where raw TIFFs are saved for reuse
    if save_raw:
        raw_dir = output_dir / f"Raw{suffix}"
        raw_dir.mkdir(parents=True, exist_ok=True)

        # Check if this file's scene folder already has outputs
        expected_scene_dir = raw_dir / f"{file_stem}{expected_scene_suffix}"
        skip_raw = str(params.get("raw_skip_if_exists", "True")).lower() in ("true", "1", "yes")

        # Enhanced skip check: try specific scene first, then glob for any scene folders
        skip_triggered = False
        if skip_raw:
            if expected_scene_dir.exists() and any(expected_scene_dir.glob("*.tif")):
                skip_triggered = True
            elif scenes and str(scenes).lower() == "all":
                # Fallback: check for ANY scene folder with TIFFs (don't rely only on S0)
                scene_dirs = [d for d in raw_dir.iterdir() if d.is_dir() and d.name.startswith(f"{file_stem}_S")] if raw_dir.exists() else []
                if scene_dirs and all(any(d.glob("*.tif")) for d in scene_dirs):
                    skip_triggered = True
                    logger.debug(
                        f"[SKIP_CHECK] Fallback glob found {len(scene_dirs)} existing scene dir(s) for {file_stem}"
                    )

        if skip_triggered:
            logger.info(f"Skipping raw extraction for {file_stem} (output exists)")
            raw_tiffs_dir = raw_dir  # Raw TIFFs exist, can reuse
        else:
            if skip_raw:
                logger.debug(
                    f"[SKIP_CHECK] Raw skip NOT triggered: expected_scene_dir={expected_scene_dir}, "
                    f"exists={expected_scene_dir.exists()}, "
                    f"has_tifs={any(expected_scene_dir.glob('*.tif')) if expected_scene_dir.exists() else 'N/A'}"
                )
            logger.info(f"Saving raw TIFFs (no correction): {raw_path}")

            extract_scenes_to_tiff(
                raw_path=raw_path,
                output_dir=raw_dir,
                params=params,
                scenes=scenes,
                apply_offset=None,
                br_image=None,
            )
            logger.info(f"Raw TIFFs saved to: {raw_dir}")
            raw_tiffs_dir = raw_dir  # Raw TIFFs now exist

        stages_run.append("save_raw")

    # Stage 1: Extract with black reference correction
    if black_reference and black_reference_mode == "offset":
        # Extract with pixel offset subtraction
        extract_dir = output_dir / f"FixedOffsetCorrected{suffix}"
        extract_dir.mkdir(parents=True, exist_ok=True)

        # Check if this file's scene folder already has outputs
        expected_scene_dir = extract_dir / f"{file_stem}{expected_scene_suffix}"
        skip_extract = str(params.get("blackref_skip_if_exists", "True")).lower() in ("true", "1", "yes")

        # Enhanced skip: check specific scene first, then glob for any scene folders
        ext_skip_triggered = False
        if skip_extract:
            if expected_scene_dir.exists() and any(expected_scene_dir.glob("*.tif")):
                ext_skip_triggered = True
            elif scenes and str(scenes).lower() == "all":
                ext_scene_dirs = [d for d in extract_dir.iterdir() if d.is_dir() and d.name.startswith(f"{file_stem}_S")] if extract_dir.exists() else []
                ext_skip_triggered = bool(ext_scene_dirs) and all(any(d.glob("*.tif")) for d in ext_scene_dirs)

        if ext_skip_triggered:
            logger.info(f"Skipping extraction for {file_stem}{expected_scene_suffix} (output exists)")
        elif raw_tiffs_dir is not None:
            # Reuse saved raw TIFFs - apply offset by reading and subtracting
            logger.info(f"Applying pixel offset {black_reference_offset} to saved raw TIFFs (avoiding re-download)")
            from .black_reference import apply_fixed_offset_to_tiffs

            # Parse channel selection
            br_channels_to_correct = None
            br_channels_str = params.get("blackref_channels", "all") if params else "all"
            if br_channels_str and str(br_channels_str).lower() != "all":
                try:
                    br_channels_to_correct = {int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()}
                except (ValueError, TypeError):
                    br_channels_to_correct = None

            # Process each scene subfolder - filter to only requested scenes
            # to avoid processing stale folders from previous runs
            all_scene_dirs = [d for d in raw_tiffs_dir.iterdir() if d.is_dir() and d.name.startswith(file_stem)]

            # Filter to only scenes that were requested for processing
            if scenes and scenes.lower() != "all":
                # Parse scene indices from scenes string (e.g., "1" or "0,2,4")
                try:
                    requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                    scene_subdirs = [
                        d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                    ]
                    logger.debug(f"Filtered to {len(scene_subdirs)} scene(s) matching requested: {scenes}")
                except ValueError:
                    # Fall back to all scene dirs if parsing fails
                    scene_subdirs = all_scene_dirs
            else:
                scene_subdirs = all_scene_dirs

            for scene_dir in scene_subdirs:
                scene_out = extract_dir / scene_dir.name
                scene_out.mkdir(parents=True, exist_ok=True)

                apply_fixed_offset_to_tiffs(
                    in_path=str(scene_dir),
                    out_path=str(scene_out),
                    offset_value=black_reference_offset,
                    skip_if_exists=skip_extract,
                    channels_to_correct=br_channels_to_correct,
                )
        else:
            # No saved raw TIFFs - extract directly from source with offset
            logger.info(f"Extracting with pixel offset {black_reference_offset}: {raw_path}")

            extract_scenes_to_tiff(
                raw_path=raw_path,
                output_dir=extract_dir,
                params=params,
                scenes=scenes,
                apply_offset=black_reference_offset,
                br_image=None,
            )

        current_input = extract_dir
        stages_run.append("extraction_with_offset")
    elif black_reference and black_reference_mode == "image":
        # BR image subtraction mode
        br_output = output_dir / f"BROffsetCorrected{suffix}"

        # Check if BR output already exists for this file
        expected_br_scene_dir = br_output / f"{file_stem}{expected_scene_suffix}"
        skip_br = str(params.get("blackref_skip_if_exists", "True")).lower() in ("true", "1", "yes")

        # Enhanced skip check: try specific scene first, then glob for any scene folders
        br_skip_triggered = False
        if skip_br:
            if expected_br_scene_dir.exists() and any(expected_br_scene_dir.glob("*.tif")):
                br_skip_triggered = True
            elif scenes and str(scenes).lower() == "all":
                # Fallback: check for ANY scene folder with TIFFs
                br_scene_dirs = [d for d in br_output.iterdir() if d.is_dir() and d.name.startswith(f"{file_stem}_S")] if br_output.exists() else []
                if br_scene_dirs and all(any(d.glob("*.tif")) for d in br_scene_dirs):
                    br_skip_triggered = True
                    logger.debug(
                        f"[SKIP_CHECK] BR fallback glob found {len(br_scene_dirs)} existing scene dir(s)"
                    )

        if br_skip_triggered:
            logger.info(f"Skipping BR extraction for {file_stem}{expected_scene_suffix} (output exists)")
        else:
            if skip_br:
                logger.debug(
                    f"[SKIP_CHECK] BR skip NOT triggered: expected={expected_br_scene_dir}, "
                    f"exists={expected_br_scene_dir.exists()}, "
                    f"has_tifs={any(expected_br_scene_dir.glob('*.tif')) if expected_br_scene_dir.exists() else 'N/A'}"
                )
            # Determine input source: reuse saved raw TIFFs or extract new
            if raw_tiffs_dir is not None:
                # Reuse saved raw TIFFs (avoid re-downloading)
                extract_dir = raw_tiffs_dir
                logger.info(f"Using saved raw TIFFs for BR subtraction: {extract_dir}")
            else:
                # No saved raw TIFFs - extract to temp folder
                extract_dir = output_dir / f"Raw_temp{suffix}"
                extract_dir.mkdir(parents=True, exist_ok=True)
                logger.info(f"Extracting raw for BR image subtraction: {raw_path}")

                extract_scenes_to_tiff(
                    raw_path=raw_path,
                    output_dir=extract_dir,
                    params=params,
                    scenes=scenes,
                    apply_offset=None,
                    br_image=None,
                )

            # Apply black reference image subtraction
            from .black_reference import run_black_reference_subtraction

            br_output.mkdir(parents=True, exist_ok=True)

            # Process each scene subfolder for THIS file only
            # Filter to only requested scenes to avoid processing stale folders
            all_scene_dirs = [d for d in extract_dir.iterdir() if d.is_dir() and d.name.startswith(file_stem)]

            # Filter to only scenes that were requested for processing
            if scenes and scenes.lower() != "all":
                try:
                    requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                    scene_subdirs = [
                        d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                    ]
                except ValueError:
                    scene_subdirs = all_scene_dirs
            else:
                scene_subdirs = all_scene_dirs

            for scene_dir in scene_subdirs:
                scene_out = br_output / scene_dir.name
                scene_out.mkdir(parents=True, exist_ok=True)

                # Use explicit BR path if provided, otherwise auto-detect
                br_manual = None
                br_auto = True
                if black_reference_path and black_reference_path.exists():
                    # If br_path is a file, use it directly; if directory, search for BR files
                    if black_reference_path.is_file():
                        br_manual = {"C0": str(black_reference_path)}
                    else:
                        from .black_reference import find_black_reference_files

                        br_manual = {ch: str(p) for ch, p in find_black_reference_files(black_reference_path).items()}
                    br_auto = False

                # Extract scene_index from folder name for per-scene QC outputs
                scene_match = re.search(r"_S(\d+)$", scene_dir.name)
                scene_idx = int(scene_match.group(1)) if scene_match else 0

                # Build crop_region from params if present
                crop_region = None
                crop_keys = ["crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
                if params and any(params.get(k) for k in crop_keys):
                    crop_region = {k: int(params.get(k, 0)) for k in crop_keys if params.get(k)}

                # Parse channel_name_map for BR channel matching
                channel_name_map = None
                channel_name_map_str = params.get("channel_name_map", "") if params else ""
                if channel_name_map_str:
                    try:
                        channel_name_map = json.loads(channel_name_map_str)
                    except (json.JSONDecodeError, TypeError):
                        channel_name_map = None

                # Parse blackref_channels selection (same pattern as zatt_channels)
                br_channels_to_correct = None
                br_channels_str = params.get("blackref_channels", "all") if params else "all"
                if br_channels_str and str(br_channels_str).lower() != "all":
                    try:
                        br_channels_to_correct = {int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()}
                    except (ValueError, TypeError):
                        br_channels_to_correct = None

                run_black_reference_subtraction(
                    in_path=str(scene_dir),
                    out_path=str(scene_out),
                    br_auto_detect=br_auto,
                    br_manual_paths=br_manual,
                    skip_if_exists=skip_br,
                    save_br_projections=params.get("blackref_save_projections", False) if params else False,
                    debug_mode=params.get("debug_mode_preproc", False) if params else False,
                    workers=int(params.get("cpu_workers", 8)) if params else 8,
                    scene_index=scene_idx,
                    crop_region=crop_region,
                    channel_name_map=channel_name_map,
                    channels_to_correct=br_channels_to_correct,
                    params_dict=params,
                )

        current_input = br_output
        stages_run.append("black_reference")
    else:
        # No black reference - just extract raw
        extract_dir = output_dir / f"Raw{suffix}"

        # Check if this file's scene folder already has outputs
        expected_scene_dir = extract_dir / f"{file_stem}{expected_scene_suffix}"
        skip_extract = str(params.get("blackref_skip_if_exists", "True")).lower() in ("true", "1", "yes")

        # Enhanced skip: check specific scene first, then glob for any scene folders
        raw_ext_skip = False
        if skip_extract:
            if expected_scene_dir.exists() and any(expected_scene_dir.glob("*.tif")):
                raw_ext_skip = True
            elif scenes and str(scenes).lower() == "all":
                raw_ext_dirs = [d for d in extract_dir.iterdir() if d.is_dir() and d.name.startswith(f"{file_stem}_S")] if extract_dir.exists() else []
                raw_ext_skip = bool(raw_ext_dirs) and all(any(d.glob("*.tif")) for d in raw_ext_dirs)

        if raw_ext_skip:
            logger.info(f"Skipping raw extraction for {file_stem}{expected_scene_suffix} (output exists)")
        else:
            extract_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Extracting raw: {raw_path}")

            extract_scenes_to_tiff(
                raw_path=raw_path,
                output_dir=extract_dir,
                params=params,
                scenes=scenes,
                apply_offset=None,
                br_image=None,
            )
        current_input = extract_dir
        stages_run.append("extraction")

    # Stage 2: Z-Attenuation
    if z_attenuation:
        from .crop import get_crop_suffix, get_output_folder_name_with_crop
        from .z_attenuation import run_z_attenuation_correction

        # Determine z-attenuation input based on zatt_input_source parameter
        zatt_input_source = params.get("zatt_input_source", "auto") if params else "auto"
        zatt_input = current_input  # Default to output of previous stage

        if zatt_input_source and zatt_input_source != "auto":
            # User specified explicit input source - find that folder
            from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER

            za_suffix = get_crop_suffix(params)
            candidate = None

            if zatt_input_source in INPUT_SOURCE_TO_FOLDER:
                candidate = output_dir / f"{INPUT_SOURCE_TO_FOLDER[zatt_input_source]}{za_suffix}"

            if candidate and candidate.exists():
                zatt_input = candidate
                logger.info(f"Z-attenuation input source override: {zatt_input_source} -> {zatt_input}")
            elif candidate:
                logger.warning(
                    f"Z-attenuation input source '{zatt_input_source}' not found at {candidate}, using {current_input}"
                )

        # Determine output folder name based on input source
        # Build folder name by preserving the full processing chain
        input_name = zatt_input.name.lower()

        # Determine base correction type from input folder name
        if "fixedoffsetcorrected" in input_name:
            base_correction = "FixedOffsetCorrected"
        elif "brcorrected" in input_name or "broffsetcorrected" in input_name:
            base_correction = "BROffsetCorrected"
        else:
            base_correction = "Raw"

        # Build the full folder name with attenuation suffix
        base_folder = f"{base_correction}_AttenuationCorrected"
        za_folder = get_output_folder_name_with_crop(base_folder, params)
        za_output = output_dir / za_folder
        za_output.mkdir(parents=True, exist_ok=True)

        logger.info(f"Z-attenuation: input={zatt_input.name}, output={za_folder}")

        # Parse zatt_channels to get list of channel names to process
        zatt_channels_to_process = None
        zatt_channels_str = params.get("zatt_channels", "all") if params else "all"
        if zatt_channels_str and str(zatt_channels_str).lower() != "all":
            # Convert channel indices to channel names
            try:
                channel_indices = [int(x.strip()) for x in str(zatt_channels_str).split(",") if x.strip()]
                int(params.get("channel_count", 0)) if params else 0
                zatt_channels_to_process = []
                for idx in channel_indices:
                    ch_name = params.get(f"ch{idx}_name", "") if params else ""
                    if ch_name:
                        zatt_channels_to_process.append(ch_name)
                if zatt_channels_to_process:
                    logger.info(f"Z-attenuation channel filter: {zatt_channels_to_process}")
            except (ValueError, TypeError) as e:
                logger.warning(f"Could not parse zatt_channels '{zatt_channels_str}': {e}, processing all channels")
                zatt_channels_to_process = None

        # Process scene subfolders for THIS file only (filter by file_stem)
        # Filter to only requested scenes to avoid processing stale folders
        all_scene_dirs = [d for d in zatt_input.iterdir() if d.is_dir() and d.name.startswith(file_stem)]

        # Filter to only scenes that were requested for processing
        if scenes and scenes.lower() != "all":
            try:
                requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                scene_subdirs = [
                    d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                ]
            except ValueError:
                scene_subdirs = all_scene_dirs
        else:
            scene_subdirs = all_scene_dirs

        if not scene_subdirs:
            logger.warning(f"No scene subdirectories found for {file_stem} in {zatt_input}")

        for scene_dir in scene_subdirs:
            scene_out = za_output / scene_dir.name

            # Skip if output already exists and skip_if_exists is True
            skip_if_exists = params.get("zatt_skip_if_exists", True) if params else True
            if skip_if_exists and scene_out.exists() and any(scene_out.glob("*.tif")):
                logger.info(f"Skipping z-attenuation for {scene_dir.name} (output exists)")
                continue

            scene_out.mkdir(parents=True, exist_ok=True)

            run_z_attenuation_correction(
                input_dir=str(scene_dir),
                output_dir=str(scene_out),
                z_model=z_attenuation_model,
                use_gpu=params.get("zatt_use_gpu", True) if params else True,
                skip_if_exists=skip_if_exists,
                save_plots=params.get("zatt_save_plots", False) if params else False,
                save_fits=params.get("zatt_save_fits", False) if params else False,
                debug_mode=params.get("debug_mode_preproc", False) if params else False,
                channels_to_process=zatt_channels_to_process,
                params_dict=params,
                regenerate_plots_only=params.get("zatt_regenerate_plots_only", False) if params else False,
            )

        current_input = za_output
        stages_run.append("z_attenuation")

    # Stage 3: Denoising
    if denoise:
        from .crop import get_crop_suffix, get_output_folder_name_with_crop
        from .denoise import denoise_cp3

        # Determine denoise input based on denoise_input_source parameter
        denoise_input_source = params.get("denoise_input_source", "auto") if params else "auto"
        denoise_input = current_input  # Default to output of previous stage

        if denoise_input_source and denoise_input_source != "auto":
            # User specified explicit input source - find that specific folder
            suffix = get_crop_suffix(params)
            candidate = None

            # Use centralized mapping from folder_naming
            from bfs2.utils.folder_naming import INPUT_SOURCE_TO_FOLDER

            if denoise_input_source in INPUT_SOURCE_TO_FOLDER:
                candidate = output_dir / f"{INPUT_SOURCE_TO_FOLDER[denoise_input_source]}{suffix}"
            elif denoise_input_source == "custom":
                custom_path = params.get("denoise_input_path", "") if params else ""
                candidate = Path(custom_path) if custom_path else current_input

            if candidate and candidate.exists():
                denoise_input = candidate
                logger.info(f"Denoise input source override: {denoise_input_source} -> {denoise_input}")
            elif candidate:
                logger.warning(
                    f"Denoise input source '{denoise_input_source}' not found at {candidate}, using {current_input}"
                )

        # Determine output folder name based on input source
        # Build folder name by preserving the full processing chain
        input_name = denoise_input.name.lower()

        # Determine base correction type
        if "fixedoffsetcorrected" in input_name:
            base_correction = "FixedOffsetCorrected"
        elif "brcorrected" in input_name or "broffsetcorrected" in input_name:
            base_correction = "BROffsetCorrected"
        else:
            base_correction = "Raw"

        # Check for attenuation correction in the chain
        has_attenuation = "attenuationcorrected" in input_name

        # Build the full folder name
        if has_attenuation:
            base_folder = f"{base_correction}_AttenuationCorrected_Denoised"
        else:
            base_folder = f"{base_correction}_Denoised"

        folder_name = get_output_folder_name_with_crop(base_folder, params)
        dn_output = output_dir / folder_name

        # Build params dict for denoise
        denoise_params = dict(params) if params else {}
        denoise_params["denoise_model"] = denoise_model

        # Get CP3 environment settings from params
        cp3_python = params.get("cp3_python", "") if params else ""
        cp3_env_name = params.get("cp3_env_name", "bfs2-cp3") if params else "bfs2-cp3"

        # Filter scene subdirectories for THIS file only
        # Filter to only requested scenes to avoid processing stale folders
        all_scene_dirs = [d for d in denoise_input.iterdir() if d.is_dir() and d.name.startswith(file_stem)]

        # Filter to only scenes that were requested for processing
        if scenes and scenes.lower() != "all":
            try:
                requested_indices = {int(s.strip()) for s in str(scenes).split(",") if s.strip()}
                scene_subdirs = [
                    d for d in all_scene_dirs if any(d.name.endswith(f"_S{idx}") for idx in requested_indices)
                ]
            except ValueError:
                scene_subdirs = all_scene_dirs
        else:
            scene_subdirs = all_scene_dirs

        # Get skip_if_exists setting
        denoise_skip = str(params.get("denoise_skip_if_exists", "True")).lower() in ("true", "1", "yes")

        if scene_subdirs:
            # Process each scene subdirectory separately
            logger.info(f"Found {len(scene_subdirs)} scene subdirectory(s) for denoising (file: {file_stem})")
            for scene_dir in scene_subdirs:
                scene_out = dn_output / scene_dir.name

                # Skip if output already exists
                if denoise_skip and scene_out.exists() and any(scene_out.glob("*.tif")):
                    logger.info(f"Skipping denoise for {scene_dir.name} (output exists)")
                    continue

                scene_out.mkdir(parents=True, exist_ok=True)

                denoise_cp3(
                    raw_path=str(scene_dir),
                    output_dir=scene_out,
                    params=denoise_params,
                    scene_idx=None,
                    cp3_python=cp3_python if cp3_python else None,
                    cp3_env_name=cp3_env_name,
                    debug_mode=params.get("debug_mode_preproc", False) if params else False,
                )
        else:
            # No scene subdirs - process current_input directly
            if not (denoise_skip and dn_output.exists() and any(dn_output.glob("*.tif"))):
                denoise_cp3(
                    raw_path=str(current_input),
                    output_dir=dn_output,
                    params=denoise_params,
                    scene_idx=None,
                    cp3_python=cp3_python if cp3_python else None,
                    cp3_env_name=cp3_env_name,
                    debug_mode=params.get("debug_mode_preproc", False) if params else False,
                )
            else:
                logger.info("Skipping denoise (output exists)")

        current_input = dn_output
        stages_run.append("denoise")

    logger.info(f"Preprocessing complete: {current_input}")

    return {
        "output_dir": current_input,
        "stages_run": stages_run,
        "channels_processed": [],
        "success": True,
    }


def _process_tiff_directory(
    tiff_dir: Path,
    output_dir: Path,
    params: dict,
    black_reference: bool,
    black_reference_mode: str,
    black_reference_offset: int,
    black_reference_path: Path | None,
    z_attenuation: bool,
    z_attenuation_model: str,
    denoise: bool,
    denoise_model: str,
    progress_callback=None,
) -> dict[str, Any]:
    """Process a directory of TIFF files."""
    from .black_reference import (
        apply_fixed_offset_to_tiffs,
        find_black_reference_files,
        run_black_reference_subtraction,
    )
    from .crop import get_output_folder_name_with_crop
    from .denoise import denoise_cp3
    from .z_attenuation import run_z_attenuation_correction

    stages_run = []
    current_input = tiff_dir
    total_stages = sum([black_reference, z_attenuation, denoise])
    current_stage = 0

    try:
        # Stage 1: Black Reference / Pixel Offset
        if black_reference:
            if progress_callback:
                progress_callback("preprocessing", current_stage, total_stages, "Black reference correction...")
            current_stage += 1

            if black_reference_mode == "offset":
                # Pixel offset subtraction
                br_output = output_dir / "FixedOffsetCorrected"
                br_output.mkdir(parents=True, exist_ok=True)

                # Parse channel selection
                br_channels_to_correct = None
                br_channels_str = params.get("blackref_channels", "all") if params else "all"
                if br_channels_str and str(br_channels_str).lower() != "all":
                    try:
                        br_channels_to_correct = {int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()}
                    except (ValueError, TypeError):
                        br_channels_to_correct = None

                apply_fixed_offset_to_tiffs(
                    in_path=str(current_input),
                    out_path=str(br_output),
                    offset_value=black_reference_offset,
                    skip_if_exists=params.get("blackref_skip_if_exists", True) if params else True,
                    channels_to_correct=br_channels_to_correct,
                )
                current_input = br_output
            else:
                # Black reference image subtraction
                br_output = output_dir / "BROffsetCorrected"
                br_output.mkdir(parents=True, exist_ok=True)

                # Use explicit BR path if provided, otherwise auto-detect
                br_manual = None
                br_auto = True
                if black_reference_path and black_reference_path.exists():
                    # If br_path is a file, use it directly; if directory, search for BR files
                    if black_reference_path.is_file():
                        br_manual = {"C0": str(black_reference_path)}
                    else:
                        br_manual = {ch: str(p) for ch, p in find_black_reference_files(black_reference_path).items()}
                    br_auto = False

                # Build crop_region from params if present
                crop_region = None
                crop_keys = ["crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max"]
                if params and any(params.get(k) for k in crop_keys):
                    crop_region = {k: int(params.get(k, 0)) for k in crop_keys if params.get(k)}

                # Parse channel_name_map for BR channel matching
                channel_name_map = None
                channel_name_map_str = params.get("channel_name_map", "") if params else ""
                if channel_name_map_str:
                    try:
                        channel_name_map = json.loads(channel_name_map_str)
                    except (json.JSONDecodeError, TypeError):
                        channel_name_map = None

                # Parse blackref_channels selection
                br_channels_to_correct = None
                br_channels_str = params.get("blackref_channels", "all") if params else "all"
                if br_channels_str and str(br_channels_str).lower() != "all":
                    try:
                        br_channels_to_correct = {int(x.strip()) for x in str(br_channels_str).split(",") if x.strip()}
                    except (ValueError, TypeError):
                        br_channels_to_correct = None

                run_black_reference_subtraction(
                    in_path=str(current_input),
                    out_path=str(br_output),
                    br_auto_detect=br_auto,
                    br_manual_paths=br_manual,
                    skip_if_exists=params.get("blackref_skip_if_exists", True) if params else True,
                    save_br_projections=params.get("blackref_save_projections", False) if params else False,
                    debug_mode=params.get("debug_mode_preproc", False) if params else False,
                    workers=int(params.get("cpu_workers", 8)) if params else 8,
                    crop_region=crop_region,
                    channel_name_map=channel_name_map,
                    channels_to_correct=br_channels_to_correct,
                    params_dict=params,
                )
                current_input = br_output

            stages_run.append("black_reference")
            logger.info(f"Black reference correction complete: {br_output}")

        # Stage 2: Z-Attenuation Correction
        if z_attenuation:
            if progress_callback:
                progress_callback("preprocessing", current_stage, total_stages, "Z-attenuation correction...")
            current_stage += 1

            za_folder = get_output_folder_name_with_crop("AttenuationCorrected", params)
            za_output = output_dir / za_folder
            za_output.mkdir(parents=True, exist_ok=True)

            # Parse zatt_channels to get list of channel names to process
            zatt_channels_to_process = None
            zatt_channels_str = params.get("zatt_channels", "all") if params else "all"
            if zatt_channels_str and str(zatt_channels_str).lower() != "all":
                # Convert channel indices to channel names
                try:
                    channel_indices = [int(x.strip()) for x in str(zatt_channels_str).split(",") if x.strip()]
                    zatt_channels_to_process = []
                    for idx in channel_indices:
                        ch_name = params.get(f"ch{idx}_name", "") if params else ""
                        if ch_name:
                            zatt_channels_to_process.append(ch_name)
                    if zatt_channels_to_process:
                        logger.info(f"Z-attenuation channel filter: {zatt_channels_to_process}")
                except (ValueError, TypeError) as e:
                    logger.warning(f"Could not parse zatt_channels '{zatt_channels_str}': {e}, processing all channels")
                    zatt_channels_to_process = None

            # Check if current_input has scene subdirectories or files directly
            # Scene subdirs are named like {stem}_S0, {stem}_S1, etc.
            scene_subdirs = [d for d in current_input.iterdir() if d.is_dir() and "_S" in d.name]

            # Get skip_if_exists setting
            zatt_skip = str(params.get("zatt_skip_if_exists", "True")).lower() in ("true", "1", "yes")

            if scene_subdirs:
                # Process each scene subdirectory separately
                logger.info(f"Found {len(scene_subdirs)} scene subdirectory(s) to process")
                for scene_dir in scene_subdirs:
                    scene_out = za_output / scene_dir.name

                    # Skip if output already exists
                    if zatt_skip and scene_out.exists() and any(scene_out.glob("*.tif")):
                        logger.info(f"Skipping z-attenuation for {scene_dir.name} (output exists)")
                        continue

                    scene_out.mkdir(parents=True, exist_ok=True)

                    run_z_attenuation_correction(
                        input_dir=str(scene_dir),
                        output_dir=str(scene_out),
                        z_model=z_attenuation_model,
                        use_gpu=params.get("zatt_use_gpu", True) if params else True,
                        skip_if_exists=zatt_skip,
                        save_plots=params.get("zatt_save_plots", False) if params else False,
                        save_fits=params.get("zatt_save_fits", False) if params else False,
                        debug_mode=params.get("debug_mode_preproc", False) if params else False,
                        channels_to_process=zatt_channels_to_process,
                        params_dict=params,
                        regenerate_plots_only=params.get("zatt_regenerate_plots_only", False) if params else False,
                    )
            else:
                # No scene subdirs - files are directly in current_input
                run_z_attenuation_correction(
                    input_dir=str(current_input),
                    output_dir=str(za_output),
                    z_model=z_attenuation_model,
                    use_gpu=params.get("zatt_use_gpu", True) if params else True,
                    skip_if_exists=params.get("zatt_skip_if_exists", True) if params else True,
                    save_plots=params.get("zatt_save_plots", False) if params else False,
                    save_fits=params.get("zatt_save_fits", False) if params else False,
                    debug_mode=params.get("debug_mode_preproc", False) if params else False,
                    channels_to_process=zatt_channels_to_process,
                    params_dict=params,
                    regenerate_plots_only=params.get("zatt_regenerate_plots_only", False) if params else False,
                )
            current_input = za_output
            stages_run.append("z_attenuation")
            logger.info(f"Z-attenuation correction complete: {za_output}")

        # Stage 3: Denoising
        if denoise:
            if progress_callback:
                progress_callback("preprocessing", current_stage, total_stages, "Denoising...")
            current_stage += 1

            from .crop import get_crop_suffix

            # Determine denoise input based on denoise_input_source parameter
            denoise_input_source = params.get("denoise_input_source", "auto") if params else "auto"
            denoise_input = current_input  # Default to output of previous stage

            if denoise_input_source and denoise_input_source != "auto":
                # User specified explicit input source - find that folder
                suffix = get_crop_suffix(params)

                if denoise_input_source == "raw":
                    candidate = output_dir / f"Raw{suffix}"
                elif denoise_input_source == "blackref_corrected":
                    candidate = output_dir / f"FixedOffsetCorrected{suffix}"
                    if not candidate.exists():
                        candidate = output_dir / f"BROffsetCorrected{suffix}"
                elif denoise_input_source == "zatt_corrected":
                    candidate = output_dir / f"AttenuationCorrected{suffix}"
                elif denoise_input_source == "custom":
                    custom_path = params.get("denoise_input_path", "") if params else ""
                    candidate = Path(custom_path) if custom_path else current_input
                else:
                    candidate = current_input

                if candidate.exists():
                    denoise_input = candidate
                    logger.info(f"Denoise input source override: {denoise_input_source} -> {denoise_input}")
                else:
                    logger.warning(
                        f"Denoise input source '{denoise_input_source}' not found at {candidate}, using {current_input}"
                    )

            # Determine output folder name based on input source
            # Build folder name by preserving the full processing chain
            input_name = denoise_input.name.lower()

            # Determine base correction type
            if "fixedoffsetcorrected" in input_name:
                base_correction = "FixedOffsetCorrected"
            elif "brcorrected" in input_name or "broffsetcorrected" in input_name:
                base_correction = "BROffsetCorrected"
            else:
                base_correction = "Raw"

            # Check for attenuation correction in the chain
            has_attenuation = "attenuationcorrected" in input_name

            # Build the full folder name
            if has_attenuation:
                base_folder = f"{base_correction}_AttenuationCorrected_Denoised"
            else:
                base_folder = f"{base_correction}_Denoised"

            folder_name = get_output_folder_name_with_crop(base_folder, params)
            dn_output = output_dir / folder_name

            # Build params dict for denoise if not provided
            denoise_params = dict(params) if params else {}
            denoise_params["denoise_model"] = denoise_model

            # Get CP3 environment settings from params
            cp3_python = params.get("cp3_python", "") if params else ""
            cp3_env_name = params.get("cp3_env_name", "bfs2-cp3") if params else "bfs2-cp3"

            # Check if denoise_input has scene subdirectories or files directly
            scene_subdirs = [d for d in denoise_input.iterdir() if d.is_dir() and "_S" in d.name]

            # Get skip_if_exists setting
            denoise_skip = str(params.get("denoise_skip_if_exists", "True")).lower() in ("true", "1", "yes")

            if scene_subdirs:
                # Process each scene subdirectory separately
                logger.info(f"Found {len(scene_subdirs)} scene subdirectory(s) for denoising")
                for scene_dir in scene_subdirs:
                    scene_out = dn_output / scene_dir.name

                    # Skip if output already exists
                    if denoise_skip and scene_out.exists() and any(scene_out.glob("*.tif")):
                        logger.info(f"Skipping denoise for {scene_dir.name} (output exists)")
                        continue

                    scene_out.mkdir(parents=True, exist_ok=True)

                    denoise_cp3(
                        raw_path=str(scene_dir),
                        output_dir=scene_out,
                        params=denoise_params,
                        scene_idx=None,
                        cp3_python=cp3_python if cp3_python else None,
                        cp3_env_name=cp3_env_name,
                        debug_mode=params.get("debug_mode_preproc", False) if params else False,
                    )
            else:
                # No scene subdirs - process denoise_input directly
                if not (denoise_skip and dn_output.exists() and any(dn_output.glob("*.tif"))):
                    denoise_cp3(
                        raw_path=str(denoise_input),
                        output_dir=dn_output,
                        params=denoise_params,
                        scene_idx=None,
                        cp3_python=cp3_python if cp3_python else None,
                        cp3_env_name=cp3_env_name,
                        debug_mode=params.get("debug_mode_preproc", False) if params else False,
                    )
                else:
                    logger.info("Skipping denoise (output exists)")
            current_input = dn_output
            stages_run.append("denoise")
            logger.info(f"Denoising complete: {dn_output}")

        if progress_callback:
            progress_callback("preprocessing", total_stages, total_stages, "Preprocessing complete")

        return {
            "output_dir": current_input,
            "stages_run": stages_run,
            "channels_processed": [],
            "success": True,
        }

    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        return {
            "output_dir": None,
            "stages_run": stages_run,
            "channels_processed": [],
            "success": False,
            "error": str(e),
        }
