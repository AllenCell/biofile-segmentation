"""Batch feature extraction for multiple datasets from CSV."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from bfs2.utils.batch_logger import BatchProcessingLogger

logger = logging.getLogger(__name__)


def features_batch_from_csv(
    dataset_paths: pd.DataFrame,
    output_base_dir: Path,
    params: dict[str, Any],
    features_function: callable,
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
        DataFrame with 'path' and 'valid' columns (from parse_csv_file_paths)
    output_base_dir : Path
        Base output directory (e.g., project/FEATURES/)
        Each file will use:
            - Raw: output_base_dir/../denoise/filename/Denoised/
            - Tracked: output_base_dir/../TRACK/filename/
        and create output: output_base_dir/filename/
    params : Dict[str, Any]
        Feature extraction parameters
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
        while '.' in filename:
            filename, _ = filename.rsplit('.', 1)
        return re.sub(r'[<>:"/\\|?*]', '_', filename)

    # Initialize batch logger
    logger_obj = BatchProcessingLogger(log_dir=str(output_base_dir.parent / "logs"))

    # Filter to valid paths only
    valid_paths = dataset_paths[dataset_paths['valid']]
    total_files = len(valid_paths)

    if output_callback:
        output_callback(f"[Batch Features] Starting batch feature extraction of {total_files} files")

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

            # Input paths
            # Raw data: denoise/filename/Denoised/
            raw_dir = output_base_dir.parent / "denoise" / file_dirname / "Denoised"

            # Tracked masks: TRACK/filename/
            track_dir = output_base_dir.parent / "TRACK" / file_dirname

            # Output: FEATURES/filename/
            features_output_dir = output_base_dir / file_dirname
            features_output_dir.mkdir(parents=True, exist_ok=True)

            if not raw_dir.exists():
                raise FileNotFoundError(f"Raw/denoised directory not found: {raw_dir}")

            if not track_dir.exists():
                raise FileNotFoundError(f"Tracked directory not found: {track_dir}")

            if output_callback:
                output_callback(f"  Raw input: {raw_dir}")
                output_callback(f"  Track input: {track_dir}")
                output_callback(f"  Output: {features_output_dir}")

            # Run feature extraction on this dataset
            features_function(
                raw=str(raw_dir),
                track_dir=str(track_dir),
                out_root=features_output_dir.parent,
                params=params
            )

            logger_obj.add_record(
                filepath=filepath,
                status="success",
                step="features",
                output_dir=str(features_output_dir)
            )
            if output_callback:
                output_callback("  ✓ Success: Feature extraction complete")

        except Exception as e:
            logger_obj.add_record(
                filepath=filepath,
                status="failed",
                step="features",
                error_message=str(e)
            )
            if output_callback:
                output_callback(f"  ✗ Error: {e}")

    # Save batch processing log
    logger_obj.save_to_csv()

    if output_callback:
        output_callback(f"\n{logger_obj.get_summary()}")

    return logger_obj
