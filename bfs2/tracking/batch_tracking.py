"""Batch tracking for multiple datasets from CSV.

Supports both sequential and parallel processing of multiple positions/datasets.
Can use ThreadPoolExecutor for position-level parallelism since tracking is
inherently sequential within each position.

Updated to use the orchestrator module for simplified processing.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from bfs2.utils.batch_logger import BatchProcessingLogger

# Import orchestrator for direct tracking

logger = logging.getLogger(__name__)


def track_batch_from_csv(
    dataset_paths: pd.DataFrame,
    output_base_dir: Path,
    params: dict[str, Any],
    track_function: Callable,
    max_workers: int = 1,
    progress_callback: Callable | None = None,
    output_callback: Callable | None = None,
) -> BatchProcessingLogger:
    """
    Run batch tracking on multiple segmented output directories from CSV dataset.

    For each source file in the CSV, this function looks for the corresponding
    segmented output directory and runs tracking on all timepoints.

    Supports parallel processing when max_workers > 1, which is beneficial
    when tracking multiple independent positions/datasets.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with 'path' and 'valid' columns (from parse_csv_file_paths)
    output_base_dir : Path
        Base output directory (e.g., project/TRACK/)
        Each file will use: output_base_dir/../segment/filename/ as input
        and create output: output_base_dir/filename/
    params : Dict[str, Any]
        Tracking parameters
    track_function : Callable
        Function to call for tracking: track_function(seg_dir, out_root, params) -> str
    max_workers : int, optional
        Number of concurrent worker threads for parallel processing, by default 1.
        Set > 1 to process multiple positions in parallel.
        Original implementation: MAX_WORKERS parameter.
    progress_callback : Optional[Callable], optional
        Callback for progress updates: callback(current, total, filename)
    output_callback : Optional[Callable], optional
        Callback for log messages: callback(message)
        NOTE: When max_workers > 1, outputs may be interleaved.

    Returns
    -------
    BatchProcessingLogger
        Logger object with processing records and summary

    Notes
    -----
    Original implementation: track_pre_segmented_masks_gpu_optimized_async_9.py
    Lines: 3460-3490

    Multi-worker processing uses ThreadPoolExecutor for position-level parallelism.
    Each position's tracking is sequential, but multiple positions can be tracked
    concurrently.

    Examples
    --------
    >>> # Sequential processing
    >>> logger = track_batch_from_csv(
    ...     dataset_paths=df,
    ...     output_base_dir=Path("project/track"),
    ...     params=params,
    ...     track_function=my_track_fn,
    ...     max_workers=1
    ... )
    >>> # Parallel processing (4 positions simultaneously)
    >>> logger = track_batch_from_csv(
    ...     dataset_paths=df,
    ...     output_base_dir=Path("project/track"),
    ...     params=params,
    ...     track_function=my_track_fn,
    ...     max_workers=4
    ... )
    """
    from bfs2.utils import BatchProcessingLogger

    def sanitize_dirname(filepath: str) -> str:
        """Local copy of sanitize_output_dirname helper."""
        path_obj = Path(filepath)
        filename = path_obj.name
        while '.' in filename:
            filename, _ = filename.rsplit('.', 1)
        return re.sub(r'[<>:"/\\|?*]', '_', filename)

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
        scene_folders = sorted([
            d.name for d in parent_dir.iterdir()
            if d.is_dir() and d.name.startswith(f"{base_name}_S") and re.search(r'_S\d+$', d.name)
        ])

        return scene_folders

    def _extract_scene_number(subfolder_name: str) -> int | None:
        """Extract scene number from subfolder name like 'filename_S0' -> 0."""
        match = re.search(r'_[Ss](\d+)$', subfolder_name)
        return int(match.group(1)) if match else None

    # Initialize batch logger
    logger_obj = BatchProcessingLogger(log_dir=str(output_base_dir.parent / "logs"))

    # Filter to valid and selected paths only
    if 'selected' in dataset_paths.columns:
        valid_paths = dataset_paths[(dataset_paths['valid']) & (dataset_paths['selected'])]
    else:
        # Fallback to old behavior if 'selected' column doesn't exist
        valid_paths = dataset_paths[dataset_paths['valid']]
    total_files = len(valid_paths)

    if output_callback:
        output_callback(f"[Batch Track] Starting batch tracking of {total_files} files")
        if max_workers > 1:
            output_callback(f"[Batch Track] Using {max_workers} parallel workers")

    # Thread-safe counter for progress
    progress_lock = Lock()
    completed_count = [0]  # Use list to allow modification in nested function

    def process_single_file(row_tuple):
        """Process a single file (for parallel execution)."""
        filepath = row_tuple.path

        try:
            # Generate directory names
            file_dirname = sanitize_dirname(filepath)

            # Use track_masks_folder parameter for explicit mask folder path
            # Falls back to track_input_source for backwards compatibility
            track_masks_folder = params.get("track_masks_folder", None)
            track_input_source = params.get("track_input_source", "Raw_Denoised_2d_stitched")

            if track_masks_folder:
                # Use explicit masks folder path (can be relative from project root)
                if track_masks_folder.startswith("segmented/"):
                    segment_base_dir = output_base_dir.parent / track_masks_folder
                else:
                    # Assume it's a folder name, look in segmented/
                    segment_base_dir = output_base_dir.parent / "segmented" / track_masks_folder
            else:
                # Default: look in segmented/ folder with track_input_source name
                segment_base_dir = output_base_dir.parent / "segmented" / track_input_source

            # Log processing details (with defensive error handling for thread-safety)
            try:
                if output_callback:
                    output_callback(f"  File: {Path(filepath).name}")
                    output_callback(f"  Base dirname: {file_dirname}")
                    output_callback(f"  Track masks folder: {track_masks_folder or track_input_source}")
                    output_callback(f"  Segment base dir: {segment_base_dir}")
            except Exception:
                pass  # Ignore callback errors in parallel execution

            # Detect scene subfolders (e.g., filename_S0, filename_S1)
            scene_subfolders = detect_scene_subfolders(segment_base_dir, file_dirname)

            # Filter to only the scene specified in this row (if row.scene exists)
            row_scene = getattr(row_tuple, 'scene', None)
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

            try:
                if output_callback:
                    output_callback(f"  Scene detection: found {len(scene_subfolders)} scenes: {scene_subfolders}")
            except Exception:
                pass  # Ignore callback errors in parallel execution

            if scene_subfolders:
                # Process each scene independently
                try:
                    if output_callback:
                        output_callback(f"  Detected {len(scene_subfolders)} scene subfolder(s): {scene_subfolders}")
                except Exception:
                    pass

                for scene_subfolder in scene_subfolders:
                    segment_dir = segment_base_dir / scene_subfolder
                    track_output_dir = output_base_dir / scene_subfolder
                    track_output_dir.mkdir(parents=True, exist_ok=True)

                    if not segment_dir.exists():
                        raise FileNotFoundError(f"Segmented directory not found: {segment_dir}")

                    # List mask files in segment directory
                    mask_files = list(segment_dir.glob("*_cp_masks.tif*"))
                    try:
                        if output_callback:
                            output_callback(f"  Processing scene: {scene_subfolder}")
                            output_callback(f"    Segment dir: {segment_dir}")
                            output_callback(f"    Track output: {track_output_dir}")
                            output_callback(f"    Found {len(mask_files)} mask files")
                    except Exception:
                        pass

                    # Run tracking on this scene using the provided track_function
                    # (typically BFS.py's run_tracking which calls the orchestrator)
                    # Pass the scene-specific track output dir directly
                    track_function(
                        seg_dir=str(segment_dir),
                        out_root=track_output_dir,  # Pass scene-specific dir, not parent
                        params=params
                    )

                return {
                    'filepath': filepath,
                    'status': 'success',
                    'output_dir': str(output_base_dir / scene_subfolders[0]),  # Return first scene dir
                    'error': None
                }

            else:
                # No scene subfolders - process base directory directly
                segment_dir = segment_base_dir / file_dirname
                track_output_dir = output_base_dir / file_dirname
                track_output_dir.mkdir(parents=True, exist_ok=True)

                if not segment_dir.exists():
                    raise FileNotFoundError(f"Segmented directory not found: {segment_dir}")

                # List mask files in segment directory
                mask_files = list(segment_dir.glob("*_cp_masks.tif*"))
                try:
                    if output_callback:
                        output_callback(f"  Segment dir: {segment_dir}")
                        output_callback(f"  Track output: {track_output_dir}")
                        output_callback(f"  Found {len(mask_files)} mask files")
                except Exception:
                    pass

                # Run tracking on this dataset using the provided track_function
                # (typically BFS.py's run_tracking which calls the orchestrator)
                # Pass the scene-specific track output dir directly
                track_function(
                    seg_dir=str(segment_dir),
                    out_root=track_output_dir,  # Pass scene-specific dir, not parent
                    params=params
                )

                return {
                    'filepath': filepath,
                    'status': 'success',
                    'output_dir': str(track_output_dir),
                    'error': None
                }

        except Exception as e:
            import traceback
            error_details = f"{str(e)}\n{traceback.format_exc()}"
            # Log to logger (works in parallel)
            logger.error(f"Tracking failed for {filepath}: {error_details}")
            # Also print to console as fallback
            print(f"[TRACKING ERROR] {filepath}:")
            print(error_details)
            # Try callback (may fail in parallel due to thread safety)
            try:
                if output_callback:
                    output_callback(f"  ERROR: {error_details}")
            except Exception:
                pass
            return {
                'filepath': filepath,
                'status': 'failed',
                'output_dir': None,
                'error': error_details
            }

    # Choose sequential or parallel processing
    if max_workers > 1:
        # Parallel processing with ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []

            # Submit all tasks
            for row in valid_paths.itertuples():
                future = executor.submit(process_single_file, row)
                futures.append((future, row.path))

            # Collect results as they complete
            for future, filepath in futures:
                try:
                    result = future.result()

                    # Update progress
                    with progress_lock:
                        completed_count[0] += 1
                        current = completed_count[0]

                    if progress_callback:
                        progress_callback(current, total_files, result['filepath'])

                    # Log result
                    if result['status'] == 'success':
                        logger_obj.add_record(
                            filepath=result['filepath'],
                            status="success",
                            step="track",
                            output_dir=result['output_dir']
                        )
                        if output_callback:
                            output_callback(f"[{current}/{total_files}] OK:{Path(result['filepath']).name}")
                    else:
                        logger_obj.add_record(
                            filepath=result['filepath'],
                            status="failed",
                            step="track",
                            error_message=result['error']
                        )
                        if output_callback:
                            output_callback(f"[{current}/{total_files}] FAIL:{Path(result['filepath']).name}: {result['error']}")

                except Exception as e:
                    import traceback
                    error_details = f"Future execution error: {str(e)}\n{traceback.format_exc()}"
                    with progress_lock:
                        completed_count[0] += 1
                        current = completed_count[0]

                    logger_obj.add_record(
                        filepath=filepath,
                        status="failed",
                        step="track",
                        error_message=error_details
                    )
                    if output_callback:
                        output_callback(f"[{current}/{total_files}] FAIL:{Path(filepath).name}: {error_details}")

    else:
        # Sequential processing
        for idx, row in enumerate(valid_paths.itertuples(), start=1):
            filepath = row.path

            if progress_callback:
                progress_callback(idx, total_files, filepath)

            if output_callback:
                output_callback(f"\n[{idx}/{total_files}] Processing: {Path(filepath).name}")

            result = process_single_file(row)

            if result['status'] == 'success':
                logger_obj.add_record(
                    filepath=result['filepath'],
                    status="success",
                    step="track",
                    output_dir=result['output_dir']
                )
                if output_callback:
                    output_callback("  OK:: Tracking complete")
            else:
                logger_obj.add_record(
                    filepath=result['filepath'],
                    status="failed",
                    step="track",
                    error_message=result['error']
                )
                if output_callback:
                    output_callback(f"  ERROR:: {result['error']}")

    # Save batch processing log
    logger_obj.save_to_csv()

    if output_callback:
        output_callback(f"\n{logger_obj.get_summary()}")

    return logger_obj
