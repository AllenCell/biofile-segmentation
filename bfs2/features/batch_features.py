"""Batch feature extraction for multiple datasets from CSV."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from bfs2.utils.batch_logger import BatchProcessingLogger

logger = logging.getLogger(__name__)


# Valid preprocessing directory names (used when feat_input_source is the actual directory name)
VALID_PREPROC_DIRS = {
    "Raw",
    "Raw_Denoised",
    "FixedOffsetCorrected",
    "FixedOffsetCorrected_Denoised",
    "FixedOffsetCorrected_AttenuationCorrected",
    "FixedOffsetCorrected_AttenuationCorrected_Denoised",
    "BROffsetCorrected",
    "BROffsetCorrected_Denoised",
    "BROffsetCorrected_AttenuationCorrected",
    "BROffsetCorrected_AttenuationCorrected_Denoised",
}

# Mapping from display names to directory paths (legacy support)
DISPLAY_NAME_TO_DIR = {
    "Auto (use latest preprocessing)": None,
    "Raw (no preprocessing)": "Raw",
    "Raw Denoised": "Raw_Denoised",
    "Fixed Offset Corrected": "FixedOffsetCorrected",
    "Fixed Offset Corrected Denoised": "FixedOffsetCorrected_Denoised",
    "Fixed Offset + Attenuation Corrected": "FixedOffsetCorrected_AttenuationCorrected",
    "Fixed Offset + Attenuation + Denoised": "FixedOffsetCorrected_AttenuationCorrected_Denoised",
    "Black Ref Subtracted": "BROffsetCorrected",
    "Black Ref Subtracted Denoised": "BROffsetCorrected_Denoised",
    "Black Ref + Attenuation Corrected": "BROffsetCorrected_AttenuationCorrected",
    "Black Ref + Attenuation + Denoised": "BROffsetCorrected_AttenuationCorrected_Denoised",
}


def _get_input_dir_name(params: dict[str, Any]) -> str | None:
    """
    Get the input directory name from feat_input_source parameter.

    Returns None for auto-detect mode, otherwise the actual directory name.
    """
    input_source = params.get("feat_input_source", "Auto (use latest preprocessing)")

    # The GUI stores actual directory names (e.g., "FixedOffsetCorrected"),
    # but legacy code may use display names (e.g., "Fixed Offset Corrected")
    if input_source in VALID_PREPROC_DIRS:
        return input_source
    elif input_source in DISPLAY_NAME_TO_DIR:
        return DISPLAY_NAME_TO_DIR.get(input_source)
    elif input_source == "Auto (use latest preprocessing)":
        return None
    else:
        # Unknown value, treat as a directory name (user may have entered custom path)
        return input_source


def _resolve_raw_dir_with_scene(
    project_root: Path, file_dirname: str, scene_subfolder: str | None, dir_name: str | None
) -> Path:
    """
    Resolve the raw/preprocessed input directory, optionally with scene subfolder.

    Parameters
    ----------
    project_root : Path
        Project root directory
    file_dirname : str
        Sanitized filename for subdirectory
    scene_subfolder : str or None
        Scene subfolder name (e.g., "filename_S0") or None if no scene
    dir_name : str or None
        Directory name (e.g., "FixedOffsetCorrected") or None for auto-detect

    Returns
    -------
    Path
        Resolved raw input directory
    """
    # Determine the base path to search
    search_name = scene_subfolder if scene_subfolder else file_dirname

    if dir_name is None:
        # Auto mode: try to find an existing preprocessing directory
        # Priority: Denoised versions first, then corrected, then raw
        auto_priority = [
            "FixedOffsetCorrected_AttenuationCorrected_Denoised",
            "FixedOffsetCorrected_Denoised",
            "BROffsetCorrected_AttenuationCorrected_Denoised",
            "BROffsetCorrected_Denoised",
            "Raw_Denoised",
            "FixedOffsetCorrected_AttenuationCorrected",
            "FixedOffsetCorrected",
            "BROffsetCorrected_AttenuationCorrected",
            "BROffsetCorrected",
            "Raw",
        ]
        for candidate in auto_priority:
            candidate_dir = project_root / candidate / search_name
            if candidate_dir.exists():
                return candidate_dir

        # Fallback to legacy denoise path for backwards compatibility
        legacy_path = project_root / "denoise" / search_name / "Denoised"
        if legacy_path.exists():
            return legacy_path

        # If nothing found, default to Raw
        return project_root / "Raw" / search_name
    else:
        # Explicit source(s). The GUI saves feat_input_source as a '|'-separated
        # candidate list (features.py splits it identically); the batch path must
        # split it too, or the whole "A|B|C" string is treated as one bogus
        # directory ("directory not found"). For each candidate try the literal
        # name and its crop variant ("<name>_Crop", produced when 3D bounding-box
        # cropping is enabled), returning the first that exists. Fall back to the
        # first candidate so a not-found error still names a real candidate.
        candidates = [c.strip() for c in dir_name.split("|") if c.strip()] or [dir_name]
        for cand in candidates:
            for name in (cand, f"{cand}_Crop"):
                resolved = project_root / name / search_name
                if resolved.exists():
                    return resolved
        return project_root / candidates[0] / search_name


def features_batch_from_csv(
    dataset_paths: pd.DataFrame,
    output_base_dir: Path,
    params: dict[str, Any],
    features_function: Callable[..., Any],
    progress_callback=None,
    output_callback=None,
) -> BatchProcessingLogger:
    """
    Run batch feature extraction on multiple tracked output directories from CSV dataset.

    For each source file in the CSV, this function looks for the corresponding
    tracked output directory and runs feature extraction.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with 'path', 'valid', and optionally 'selected' columns
    output_base_dir : Path
        Base output directory (e.g., project/FEATURES/)
        Each file will use:
            - Raw: Based on feat_input_source parameter (e.g., FixedOffsetCorrected/filename/)
            - Tracked: output_base_dir/../TRACK/filename/
        and create output: output_base_dir/filename/
    params : Dict[str, Any]
        Feature extraction parameters including:
            - feat_input_source: Which preprocessing output to use as input
    features_function : callable
        Function to call for features: features_function(raw, track_dir, out_root, params) -> str
    progress_callback : callable, optional
        Callback for progress updates: callback(current, total, filename)
    output_callback : callable, optional
        Callback for log messages: callback(message)

    Returns
    -------
    BatchProcessingLogger
        Logger object with processing records and summary
    """
    from bfs2.utils import BatchProcessingLogger

    def sanitize_dirname(filepath: str) -> str:
        """Local copy of sanitize_output_dirname helper."""
        path_obj = Path(filepath)
        filename = path_obj.name
        while "." in filename:
            filename, _ = filename.rsplit(".", 1)
        return re.sub(r'[<>:"/\\|?*]', "_", filename)

    def detect_scene_subfolders(parent_dir: Path, base_name: str) -> list:
        """Detect scene subfolders matching base_name_S* pattern.

        Parameters
        ----------
        parent_dir : Path
            Parent directory to search for scene subfolders
        base_name : str
            Base filename without scene suffix (e.g., "3500006256_19_raw_converted")

        Returns
        -------
        list
            List of subfolder names (e.g., ['filename_S0', 'filename_S1'])
            or empty list if none found.
        """
        if not parent_dir.exists():
            return []

        # Look for scene subfolders matching pattern: base_name_S#
        scene_folders = sorted(
            [
                d.name
                for d in parent_dir.iterdir()
                if d.is_dir() and d.name.startswith(f"{base_name}_S") and re.search(r"_S\d+$", d.name)
            ]
        )

        return scene_folders

    def _extract_scene_number(subfolder_name: str) -> int | None:
        """Extract scene number from subfolder name like 'filename_S0' -> 0."""
        match = re.search(r"_[Ss](\d+)$", subfolder_name)
        return int(match.group(1)) if match else None

    # Initialize batch logger
    logger_obj = BatchProcessingLogger(log_dir=str(output_base_dir.parent / "logs"))

    # Filter to valid AND selected paths only
    if "selected" in dataset_paths.columns:
        valid_paths = dataset_paths[(dataset_paths["valid"]) & (dataset_paths["selected"])]
    else:
        # Fallback to old behavior if 'selected' column doesn't exist
        valid_paths = dataset_paths[dataset_paths["valid"]]
    total_files = len(valid_paths)

    # Get input source directory name
    input_dir_name = _get_input_dir_name(params)
    input_source = params.get("feat_input_source", "Auto (use latest preprocessing)")

    # Get track input source - determines which tracked directory to use
    # Pattern: {track_input_source}_tracked (e.g., "FixedOffsetCorrected_2d_stitched_tracked")
    track_input_source = params.get("track_input_source", "")

    if output_callback:
        output_callback(f"[Batch Features] Starting batch feature extraction of {total_files} files")
        output_callback(f"[Batch Features] Input source: {input_source}")
        if input_dir_name:
            output_callback(f"[Batch Features] Using directory: {input_dir_name}")
        if track_input_source:
            output_callback(f"[Batch Features] Track source: {track_input_source}_tracked")

    project_root = output_base_dir.parent

    # Determine the tracked directory (now in tracked/ subfolder)
    # Priority: 1) tracked/{track_input_source}_tracked, 2) auto-detect in tracked/, 3) legacy locations
    tracked_root = project_root / "tracked"
    if track_input_source:
        track_base_dir = tracked_root / f"{track_input_source}_tracked"
    else:
        # Try to auto-detect tracked directory in tracked/ folder
        track_base_dir = None

        if tracked_root.exists():
            tracked_dirs = sorted([d for d in tracked_root.iterdir() if d.is_dir() and d.name.endswith("_tracked")])
            if tracked_dirs:
                track_base_dir = tracked_dirs[-1]  # Use most recent/last one
                if output_callback:
                    output_callback(f"[Batch Features] Auto-detected track dir: {track_base_dir.name}")

        # Legacy fallback: check project root for *_tracked or TRACK
        if not track_base_dir or not track_base_dir.exists():
            legacy_track = project_root / "TRACK"
            if legacy_track.exists():
                track_base_dir = legacy_track
            else:
                # Look for *_tracked directories at project root (legacy)
                tracked_dirs = sorted([d for d in project_root.iterdir() if d.is_dir() and d.name.endswith("_tracked")])
                if tracked_dirs:
                    track_base_dir = tracked_dirs[-1]
                    if output_callback:
                        output_callback(f"[Batch Features] Using legacy track dir: {track_base_dir.name}")

    # Determine the preprocessing directory to search for scene subfolders
    if input_dir_name:
        preproc_base_dir = project_root / input_dir_name
    else:
        # For auto mode, try common preprocessing directories
        preproc_base_dir = None
        for candidate in ["FixedOffsetCorrected", "Raw", "BROffsetCorrected"]:
            candidate_dir = project_root / candidate
            if candidate_dir.exists():
                preproc_base_dir = candidate_dir
                break

    # Process each file
    for idx, row in enumerate(valid_paths.itertuples(), start=1):
        filepath = row.path

        if progress_callback:
            progress_callback(idx, total_files, filepath)

        if output_callback:
            output_callback(f"\n[{idx}/{total_files}] Processing: {Path(filepath).name}")

        try:
            # Generate directory names
            file_dirname = sanitize_dirname(filepath)

            # Detect scene subfolders (e.g., filename_S0, filename_S1)
            # Try multiple locations: TRACK, preprocessing dir, and FEATURES
            scene_subfolders = detect_scene_subfolders(track_base_dir, file_dirname)

            if not scene_subfolders and preproc_base_dir:
                # Try preprocessing directory if TRACK doesn't have scene subfolders
                scene_subfolders = detect_scene_subfolders(preproc_base_dir, file_dirname)

            if not scene_subfolders:
                # Try FEATURES directory (in case it was already partially processed)
                scene_subfolders = detect_scene_subfolders(output_base_dir, file_dirname)

            # Filter to only the scene specified in this row (if row.scene exists)
            row_scene = getattr(row, "scene", None)
            if row_scene is not None and scene_subfolders:
                try:
                    # Handle both numeric and string scene values, and NaN
                    if not (isinstance(row_scene, float) and np.isnan(row_scene)):
                        scene_num = int(row_scene)
                        filtered = [sf for sf in scene_subfolders if _extract_scene_number(sf) == scene_num]
                        if filtered:
                            scene_subfolders = filtered
                            if output_callback:
                                output_callback(f"  Filtering to scene {scene_num}: {scene_subfolders}")
                except (ValueError, TypeError):
                    pass  # Fall back to processing all scenes if scene value is invalid

            if output_callback:
                output_callback(f"  Base dirname: {file_dirname}")
                if scene_subfolders:
                    output_callback(f"  Detected {len(scene_subfolders)} scene(s): {scene_subfolders}")

            if scene_subfolders:
                # Process each scene independently
                for scene_idx, scene_subfolder in enumerate(scene_subfolders):
                    # Resolve raw input with scene subfolder
                    raw_dir = _resolve_raw_dir_with_scene(project_root, file_dirname, scene_subfolder, input_dir_name)

                    if output_callback:
                        output_callback(f"  [{scene_subfolder}] DEBUG: input_dir_name={input_dir_name}")
                        output_callback(f"  [{scene_subfolder}] DEBUG: resolved raw_dir={raw_dir}")

                    # Tracked masks: {track_input_source}_tracked/filename_S0/
                    track_dir = track_base_dir / scene_subfolder

                    if not raw_dir.exists():
                        raise FileNotFoundError(f"Input directory not found: {raw_dir}")

                    if not track_dir.exists():
                        raise FileNotFoundError(f"Tracked directory not found: {track_dir}")

                    if output_callback:
                        output_callback(f"  [{scene_subfolder}] Raw input: {raw_dir}")
                        output_callback(f"  [{scene_subfolder}] Track input: {track_dir}")
                        output_callback(f"  [{scene_subfolder}] Output: {output_base_dir}")

                    # Run feature extraction on this scene
                    # Pass output_base_dir (FEATURES) directly - run_features handles this
                    # Append for all scenes after the first one (idx > 0) or if not first file (idx > 0)
                    should_append = (idx > 1) or (scene_idx > 0)
                    features_function(
                        raw=str(raw_dir),
                        track_dir=str(track_dir),
                        out_root=output_base_dir,
                        params=params,
                        append=should_append,
                    )

                    if output_callback:
                        output_callback(f"  [{scene_subfolder}] OK")

                logger_obj.add_record(
                    filepath=filepath, status="success", step="features", output_dir=str(output_base_dir)
                )
                if output_callback:
                    output_callback(f"  All {len(scene_subfolders)} scenes processed successfully")

            else:
                # No scene subfolders - process file directly
                raw_dir = _resolve_raw_dir_with_scene(project_root, file_dirname, None, input_dir_name)

                # Tracked masks: TRACK/filename/
                track_dir = track_base_dir / file_dirname

                if not raw_dir.exists():
                    raise FileNotFoundError(f"Input directory not found: {raw_dir}")

                if not track_dir.exists():
                    raise FileNotFoundError(f"Tracked directory not found: {track_dir}")

                if output_callback:
                    output_callback(f"  Raw input: {raw_dir}")
                    output_callback(f"  Track input: {track_dir}")
                    output_callback(f"  Output: {output_base_dir}")

                # Run feature extraction on this dataset
                # Pass output_base_dir (FEATURES) directly - run_features handles this
                # Append for files after the first one
                should_append = idx > 1
                features_function(
                    raw=str(raw_dir),
                    track_dir=str(track_dir),
                    out_root=output_base_dir,
                    params=params,
                    append=should_append,
                )

                logger_obj.add_record(
                    filepath=filepath, status="success", step="features", output_dir=str(output_base_dir)
                )
                if output_callback:
                    output_callback("  OK:: Feature extraction complete")

        except Exception as e:
            logger_obj.add_record(filepath=filepath, status="failed", step="features", error_message=str(e))
            if output_callback:
                output_callback(f"  ERROR:: {e}")

    # Save batch processing log
    logger_obj.save_to_csv()

    if output_callback:
        output_callback(f"\n{logger_obj.get_summary()}")

    return logger_obj
