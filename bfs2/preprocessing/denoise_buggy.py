"""
Cellpose 3 Denoising Module

Provides wrapper for running CP3 denoise subprocess in external conda environment.
This module handles:
- Building command arguments for the CP3 runner script
- Executing denoising in separate CP3 environment
- Output directory management
- Error handling and logging

The actual denoise model inference is performed by the original
denoise_cp3_runner.py script to avoid dependency conflicts between CP3 and CP4.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from bfs2.utils.batch_logger import BatchProcessingLogger

logger = logging.getLogger(__name__)


def parse_timepoint_range(tp_str: str) -> tuple[int, int] | None:
    """
    Parse timepoint range string.

    Parameters
    ----------
    tp_str : str
        Timepoint range string: "1-10" or single "5" or empty string

    Returns
    -------
    Optional[Tuple[int, int]]
        (start, end) 1-based inclusive range, or None if empty

    Examples
    --------
    >>> parse_timepoint_range("1-10")
    (1, 10)
    >>> parse_timepoint_range("5")
    (5, 5)
    >>> parse_timepoint_range("")
    None
    """
    if not tp_str or not str(tp_str).strip():
        return None

    tp_str = str(tp_str).strip()

    if "-" in tp_str:
        parts = tp_str.split("-")
        try:
            start = int(parts[0].strip())
            end = int(parts[1].strip())
            return (start, end)
        except (ValueError, IndexError):
            return None
    else:
        try:
            tp = int(tp_str)
            return (tp, tp)
        except ValueError:
            return None


def check_denoise_output_exists(output_dir: Path, channels_spec: str, timepoint_range: tuple[int, int] | None = None) -> bool:
    """
    Check if denoised output files already exist for the specified range.

    Checks for both denoised images and raw images (if save_raw was enabled).
    If a timepoint range is provided, only considers it "complete" if output
    exists for ALL timepoints in the range.

    Parameters
    ----------
    output_dir : Path
        The denoise output directory
    channels_spec : str
        Channel specification (e.g., "0", "0,1", "all")
    timepoint_range : Optional[Tuple[int, int]]
        (start, end) timepoint range. If provided, checks for ALL timepoints
        in the range. If None, checks for any output.

    Returns
    -------
    bool
        True if complete denoised output found for the range, False otherwise
    """
    if not output_dir.exists():
        return False

    # Parse channels
    if channels_spec.lower() == "all":
        channels = [0, 1]  # Default assumption
    else:
        try:
            channels = [int(c.strip()) for c in channels_spec.split(",") if c.strip()]
        except ValueError:
            channels = [0]

    # If no timepoint range provided, use simple existence check
    if timepoint_range is None:
        # Check for denoised output files
        denoised_dir = output_dir / "Denoised"
        if denoised_dir.exists():
            tif_files = list(denoised_dir.glob("*.tif")) + list(denoised_dir.glob("*.tiff"))
            if len(tif_files) > 0:
                return True

        # Also check for raw output files (if save_raw was enabled)
        raw_dir = output_dir / "Raw"
        if raw_dir.exists():
            tif_files = list(raw_dir.glob("*.tif")) + list(raw_dir.glob("*.tiff"))
            if len(tif_files) > 0:
                return True

        return False

    # For timepoint range: check that ALL expected files exist
    timepoints = list(range(timepoint_range[0], timepoint_range[1] + 1))
    denoised_dir = output_dir / "Denoised"

    # Build list of expected files
    expected_files = []
    for ch in channels:
        for tp in timepoints:
            # Expected filename pattern: *_C{ch}_T{tp:04d}.tif
            expected_files.append(f"_C{ch}_T{tp:04d}.tif")

    if not denoised_dir.exists():
        return False

    # Get actual files
    actual_files = [f.name for f in denoised_dir.glob("*.tif")] + \
                   [f.name for f in denoised_dir.glob("*.tiff")]

    # Check if all expected files exist
    for expected in expected_files:
        found = any(expected in actual for actual in actual_files)
        if not found:
            # Missing at least one expected file
            return False

    # All expected files exist
    return True


def parse_channel_selection(channels_str: str) -> list[int]:
    """
    Parse channel selection string.

    Parameters
    ----------
    channels_str : str
        Channel specification: "0,1" or "all" or single "0"

    Returns
    -------
    List[int]
        List of 0-based channel indices

    Examples
    --------
    >>> parse_channel_selection("0,1,2")
    [0, 1, 2]
    >>> parse_channel_selection("0")
    [0]
    """
    if not channels_str or not str(channels_str).strip():
        return [0]

    channels_str = str(channels_str).strip().lower()

    if channels_str == "all":
        # Return "all" string - runner script will detect actual channel count
        return ["all"]

    out = []
    for part in channels_str.split(","):
        s = part.strip()
        if s:
            try:
                out.append(int(s))
            except ValueError:
                pass

    return out if out else [0]


def build_denoise_command(
    raw_path: str,
    output_dir: Path,
    params: dict[str, Any],
    scene_idx: int | None = None,
    cp3_python: str | None = None,
    cp3_env_name: str | None = None,
) -> list[str] | None:
    """
    Build command for running CP3 denoise subprocess.

    Supports both Dynamic and Constant rescaling modes.

    Parameters
    ----------
    raw_path : str
        Path to raw image file (ND2, CZI, OME-TIFF, etc.)
    output_dir : Path
        Output directory for denoised images
    params : Dict[str, Any]
        Parameter dictionary with keys (Dynamic mode):
        - denoise_method: "Dynamic Rescaling" or "Constant Rescaling"
        - denoise_norm: "none", "minmax", or "percentile"
        - denoise_p_low: lower percentile (for percentile norm)
        - denoise_p_high: upper percentile (for percentile norm)

        Additional keys (both modes):
        - denoise_max_workers: max parallel workers
        - denoise_file_workers: file I/O workers
        - denoise_channels: channel specification
        - denoise_black_offset: black reference offset (constant mode)
        - denoise_eval_mode: "slice" or "3d"
        - denoise_save_raw: save raw image data
        - tp_range: timepoint range string

        Additional keys (Constant mode):
        - const_raw_max: raw intensity max
        - const_p99: 99th percentile
        - const_out_min: output min value
        - const_out_max: output max value
    scene_idx : Optional[int]
        0-based scene index for multi-scene files
    cp3_python : Optional[str]
        Explicit path to CP3 Python executable
    cp3_env_name : Optional[str]
        Conda environment name containing CP3

    Returns
    -------
    Optional[List[str]]
        Command as list of strings, or None if invalid configuration
    """
    # Find runner script
    runner_script = Path(__file__).parent.parent.parent / "original_scripts" / "denoise_cp3_runner.py"
    if not runner_script.exists():
        raise FileNotFoundError(f"CP3 runner script not found: {runner_script}")

    # Determine rescaling mode
    denoise_method = str(params.get("denoise_method", "Dynamic Rescaling")).strip()
    is_constant_mode = "Constant" in denoise_method

    # Parse common parameters
    channels_spec = str(params.get("denoise_channels", "0")).strip()
    max_workers = int(params.get("denoise_max_workers", 4))
    file_workers = int(params.get("denoise_file_workers", 2))
    black_offset = int(params.get("denoise_black_offset", 100))
    eval_mode = str(params.get("denoise_eval_mode", "slice")).lower()
    save_raw = str(params.get("denoise_save_raw", "False")).lower() in ("true", "1", "yes")
    tp_range = parse_timepoint_range(params.get("tp_range", ""))

    # Build base arguments
    base_args = [
        "--raw", str(raw_path),
        "--out", str(output_dir),
        "--channels", channels_spec,
        "--max_workers", str(max_workers),
        "--file_workers", str(file_workers),
        "--black_offset", str(black_offset),
        "--eval_mode", eval_mode,
    ]

    # Add save_raw flag if enabled
    if save_raw:
        base_args.append("--save_raw")

    # Add mode-specific parameters
    if is_constant_mode:
        # Constant rescaling mode
        base_args.append("--mode")
        base_args.append("constant")

        const_raw_max = int(params.get("const_raw_max", 2000))
        const_p99 = int(params.get("const_p99", 8000))
        const_out_min = int(params.get("const_out_min", 0))
        const_out_max = int(params.get("const_out_max", 65535))

        base_args.extend([
            "--raw_max", str(const_raw_max),
            "--p99", str(const_p99),
            "--out_min", str(const_out_min),
            "--out_max", str(const_out_max),
        ])
    else:
        # Dynamic rescaling mode (default)
        base_args.append("--mode")
        base_args.append("dynamic")

        norm_mode = str(params.get("denoise_norm", "percentile")).lower()
        p_low = float(params.get("denoise_p_low", 1.0))
        p_high = float(params.get("denoise_p_high", 99.0))

        base_args.extend([
            "--norm", norm_mode,
            "--p_low", str(p_low),
            "--p_high", str(p_high),
        ])

    # Add timepoint range if specified
    if tp_range:
        base_args.extend(["--tp_start", str(tp_range[0]), "--tp_end", str(tp_range[1])])

    # Add scene if specified
    if scene_idx is not None:
        base_args.extend(["--scene", str(scene_idx)])

    # Build full command
    if cp3_python and Path(cp3_python).exists():
        cmd = [cp3_python, str(runner_script)] + base_args
    elif cp3_env_name:
        cmd = ["conda", "run", "-n", cp3_env_name, "python", str(runner_script)] + base_args
    else:
        return None

    # Log the command for debugging
    logger.info(f"Denoise command: {' '.join(cmd)}")
    logger.info(f"Channel spec: {channels_spec}")

    return cmd


def run_denoise_subprocess(
    cmd: list[str],
    output_callback=None,
) -> tuple[int, list[str]]:
    """
    Execute denoising subprocess and capture output.

    Parameters
    ----------
    cmd : List[str]
        Command as list of strings
    output_callback : callable, optional
        Callback function to receive output lines for live display

    Returns
    -------
    Tuple[int, List[str]]
        (exit_code, output_lines) where output_lines is list of stdout/stderr lines
    """
    output_lines = []

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        if proc.stdout:
            for line in proc.stdout:
                line = line.rstrip()
                output_lines.append(line)

                # Call output callback if provided (for streaming to UI)
                if output_callback:
                    output_callback(line)

        ret = proc.wait()
        return ret, output_lines

    except Exception as e:
        return 1, [f"Subprocess error: {e}"]


def denoise_cp3(
    raw_path: str,
    output_dir: Path,
    params: dict[str, Any],
    scene_idx: int | None = None,
    cp3_python: str | None = None,
    cp3_env_name: str = "cellpose3",
    output_callback=None,
    use_parallel: bool = True,
) -> tuple[int, Path]:
    """
    Run CP3 denoising on raw image.

    This function orchestrates the denoising workflow:
    1. Validates input and environment
    2. Builds denoising command
    3. Executes subprocess
    4. Returns exit code and output directory

    Parameters
    ----------
    raw_path : str
        Path to raw image file
    output_dir : Path
        Output directory (e.g., Raw_Denoised/, BlackRefSubtracted_Denoised/)
    params : Dict[str, Any]
        Denoising parameters
    scene_idx : Optional[int]
        0-based scene index
    cp3_python : Optional[str]
        Explicit CP3 Python path
    cp3_env_name : str
        Conda environment name (default: "cellpose3")
    output_callback : callable, optional
        Callback for live output display
    use_parallel : bool, optional
        Use parallel processing for (channel, timepoint) combinations (default: True)

    Returns
    -------
    Tuple[int, Path]
        (exit_code, denoise_output_dir)

    Raises
    ------
    FileNotFoundError
        If runner script not found
    ValueError
        If invalid parameters
    """
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Validate input file
    raw_file = Path(raw_path)
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw image file not found: {raw_path}")

    channels_spec = params.get("denoise_channels", "0")
    max_workers = int(params.get("denoise_max_workers", 4))
    skip_if_exists = params.get("denoise_skip_if_exists", "False").lower() in ("true", "1", "yes")

    # Parse timepoint range for smart skip checking
    tp_range = parse_timepoint_range(params.get("tp_range", ""))

    # Check if output already exists and skip is enabled
    # Note: Output directory is now the final destination (e.g., Raw_Denoised/, BlackRefSubtracted_Denoised/)
    if skip_if_exists and check_denoise_output_exists(output_dir, channels_spec, tp_range):
        logger.info("Denoised output already exists and skip_if_exists is enabled - skipping denoising")
        if output_callback:
            output_callback("⏭️ [Denoise] Output already exists - skipping (skip_if_exists enabled)")
        return 0, output_dir

    # Use parallel processing if enabled and multiple tasks
    if use_parallel and ("," in channels_spec or channels_spec.lower() == "all"):
        logger.info(f"Using parallel denoising with {max_workers} workers")
        if output_callback:
            output_callback(f"[Denoise] Using parallel processing with {max_workers} workers")

        from .denoise_parallel import denoise_cp3_parallel
        return denoise_cp3_parallel(
            raw_path=str(raw_file),
            output_dir=str(output_dir),
            params=params,
            scene_idx=scene_idx,
            cp3_python=cp3_python,
            cp3_env_name=cp3_env_name,
            max_workers=max_workers,
            output_callback=output_callback,
        )

    # Fall back to sequential processing (single channel or single timepoint)
    logger.info(f"Using sequential denoising for channels: {channels_spec}")

    # Build command
    cmd = build_denoise_command(
        raw_path=str(raw_file),
        output_dir=output_dir,
        params=params,
        scene_idx=scene_idx,
        cp3_python=cp3_python,
        cp3_env_name=cp3_env_name,
    )

    if not cmd:
        raise ValueError("Could not build denoising command - check CP3 environment configuration")

    # Log command for debugging
    logger.info(f"Running denoise with channels: {channels_spec}")
    logger.info(f"Command: {' '.join(cmd)}")

    # Execute subprocess
    exit_code, output_lines = run_denoise_subprocess(cmd, output_callback=output_callback)

    # Return the output directory (e.g., Raw_Denoised/, BlackRefSubtracted_Denoised/)
    return exit_code, output_dir


def denoise_batch_from_csv(
    dataset_paths: pd.DataFrame,
    output_base_dir: Path,
    params: dict[str, Any],
    scene_sel: str = "",
    cp3_python: str | None = None,
    cp3_env_name: str = "cellpose3",
    progress_callback=None,
    output_callback=None,
    output_folder_name: str = "Raw_Denoised",
) -> BatchProcessingLogger:
    """
    Run batch denoising on multiple files from a CSV dataset.

    This function processes multiple raw image files sequentially, creating
    a separate output subdirectory for each source file. Errors in individual
    files do not stop the batch process.

    Parameters
    ----------
    dataset_paths : pd.DataFrame
        DataFrame with 'path' and 'valid' columns (from parse_csv_file_paths)
    output_base_dir : Path
        Base output directory (e.g., project/Raw_Denoised/)
        Each file will create a subdirectory: output_base_dir/filename/
    params : Dict[str, Any]
        Denoising parameters (same format as denoise_cp3)
    scene_sel : str, optional
        Scene selection string (applies to all files)
    cp3_python : Optional[str]
        Explicit CP3 Python path
    cp3_env_name : str
        Conda environment name (default: "cellpose3")
    progress_callback : callable, optional
        Callback for progress updates: callback(current, total, filename)
    output_callback : callable, optional
        Callback for log messages: callback(message)
    output_folder_name : str, optional
        Output folder name indicating preprocessing chain
        (e.g., "Raw_Denoised", "BlackRefSubtracted_Denoised",
        "BlackRefSubtracted_AttenuationCorrected_Denoised"), by default "Raw_Denoised"

    Returns
    -------
    BatchProcessingLogger
        Logger object with processing records and summary

    Examples
    --------
    >>> from bfs2.utils import BatchProcessingLogger
    >>> logger = denoise_batch_from_csv(
    ...     dataset_paths=df,
    ...     output_base_dir=Path("project/Raw_Denoised"),
    ...     params=denoise_params,
    ...     scene_sel="all",
    ...     output_folder_name="Raw_Denoised"
    ... )
    >>> print(logger.get_summary())
    """
    # Import helper for generating output directory names
    # (assumes BFS.py helper is available via import)
    import re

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

    # Filter to valid and selected paths only
    if 'selected' in dataset_paths.columns:
        valid_paths = dataset_paths[(dataset_paths['valid']) & (dataset_paths['selected'])]
    else:
        # Fallback to old behavior if 'selected' column doesn't exist
        valid_paths = dataset_paths[dataset_paths['valid']]
    total_files = len(valid_paths)

    if output_callback:
        output_callback(f"[Batch Denoise] Starting batch processing of {total_files} files")

    # Parse scene index if provided (for simplicity, use first scene if not "all")
    scene_idx = None
    if scene_sel and scene_sel.lower() not in ("all", ""):
        try:
            scene_idx = int(scene_sel)
        except ValueError:
            pass  # Use None if can't parse

    # Process each file
    for idx, row in enumerate(valid_paths.itertuples(), start=1):
        filepath = row.path

        if progress_callback:
            progress_callback(idx, total_files, filepath)

        if output_callback:
            output_callback(f"\n[{idx}/{total_files}] Processing: {Path(filepath).name}")

        try:
            # Generate output subdirectory for this file
            file_dirname = sanitize_dirname(filepath)
            file_output_dir = output_base_dir / file_dirname

            if output_callback:
                output_callback(f"  Output directory: {file_output_dir}")

            # Run denoising for this file
            exit_code, denoised_dir = denoise_cp3(
                raw_path=filepath,
                output_dir=file_output_dir,
                params=params,
                scene_idx=scene_idx,
                cp3_python=cp3_python,
                cp3_env_name=cp3_env_name,
                output_callback=output_callback,
            )

            if exit_code == 0:
                logger_obj.add_record(
                    filepath=filepath,
                    status="success",
                    step="denoise",
                    output_dir=str(denoised_dir)
                )
                if output_callback:
                    output_callback(f"  ✓ Success: {filepath}")
            else:
                logger_obj.add_record(
                    filepath=filepath,
                    status="failed",
                    step="denoise",
                    error_message=f"Denoise subprocess returned exit code {exit_code}"
                )
                if output_callback:
                    output_callback(f"  ✗ Failed (exit code {exit_code}): {filepath}")

        except Exception as e:
            logger_obj.add_record(
                filepath=filepath,
                status="failed",
                step="denoise",
                error_message=str(e)
            )
            if output_callback:
                output_callback(f"  ✗ Error: {e}")

    # Save batch processing log
    logger_obj.save_to_csv()

    if output_callback:
        output_callback(f"\n{logger_obj.get_summary()}")

    return logger_obj
