"""
Parallel denoising wrapper for CP3.

The original CP3 runner processes sequentially (for ch, for t_idx).
This module parallelizes processing of (channel, timepoint) combinations
using concurrent.futures.ThreadPoolExecutor.
"""

import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

from .denoise import check_denoise_output_exists, parse_timepoint_range

logger = logging.getLogger(__name__)

# Try to import bioio for metadata extraction
try:
    from bioio import BioImage
    BIOIO_AVAILABLE = True
except ImportError:
    BIOIO_AVAILABLE = False
    logger.warning("bioio not available - 'all' channels mode will not work correctly")


def get_expected_output_filename(raw_path: str, channel: int, timepoint: int, scene_idx: Optional[int]) -> str:
    """
    Generate the expected output filename for a denoise task.

    Matches the naming convention in denoise_cp3_runner.py:
    {raw_stem}{scene_suffix}_C{ch}_T{t_idx:04d}.tif
    """
    raw_stem = Path(raw_path).stem
    # Remove extension suffixes like .ome from stem
    while '.' in raw_stem:
        raw_stem, _ = raw_stem.rsplit('.', 1)

    scene_suffix = f"_S{scene_idx}" if scene_idx is not None else ""
    return f"{raw_stem}{scene_suffix}_C{channel}_T{timepoint:04d}.tif"


def denoise_single_task(
    raw_path: str,
    output_dir: str,
    channel: int,
    timepoint: int,
    mode: str,
    norm: str,
    p_low: float,
    p_high: float,
    raw_max: Optional[int] = None,
    p99: Optional[int] = None,
    out_min: Optional[float] = None,
    out_max: Optional[float] = None,
    black_offset: int = 100,
    eval_mode: str = "slice",
    save_raw: bool = False,
    scene_idx: Optional[int] = None,
    cp3_python: Optional[str] = None,
    cp3_env_name: str = "cellpose3",
) -> tuple[int, str]:
    """
    Denoise a single (channel, timepoint) combination.

    Parameters
    ----------
    raw_path : str
        Path to raw image file
    output_dir : str
        Output directory
    channel : int
        Channel index
    timepoint : int
        Timepoint index
    mode : str
        "dynamic" or "constant"
    norm : str
        Normalization: "none", "minmax", "percentile"
    p_low : float
        Lower percentile (dynamic mode)
    p_high : float
        Upper percentile (dynamic mode)
    raw_max : int, optional
        Raw max (constant mode)
    p99 : int, optional
        99th percentile (constant mode)
    out_min : float, optional
        Output min for rescaling (constant mode)
    out_max : float, optional
        Output max for rescaling (constant mode)
    black_offset : int
        Black offset
    eval_mode : str
        "slice" or "3d"
    save_raw : bool
        Save raw data
    scene_idx : int, optional
        Scene index
    cp3_python : str, optional
        CP3 python executable
    cp3_env_name : str
        CP3 conda environment

    Returns
    -------
    Tuple[int, str]
        (exit_code, output_message)
    """
    task_id = f"C{channel}_T{timepoint:04d}"

    # Build command for single (C, T) combination
    runner_script = Path(__file__).parent / "denoise_cp3_runner.py"

    base_args = [
        "--raw", str(raw_path),
        "--out", str(output_dir),
        "--channels", str(channel),  # Single channel only
        "--max_workers", "1",  # No parallelism at runner level
        "--file_workers", "1",
        "--black_offset", str(black_offset),
        "--eval_mode", eval_mode,
        "--tp_start", str(timepoint),
        "--tp_end", str(timepoint),  # Process only this timepoint
    ]

    if save_raw:
        base_args.append("--save_raw")

    # Add mode-specific parameters
    if mode == "constant":
        base_args.extend([
            "--mode", "constant",
            "--raw_max", str(raw_max or 2000),
            "--p99", str(p99 or 8000),
            "--out_min", str(out_min or 0),
            "--out_max", str(out_max or 65535),
        ])
    else:
        base_args.extend([
            "--mode", "dynamic",
            "--norm", norm,
            "--p_low", str(p_low),
            "--p_high", str(p_high),
        ])

    if scene_idx is not None:
        base_args.extend(["--scene", str(scene_idx)])

    # Build command
    if cp3_python and Path(cp3_python).exists():
        cmd = [cp3_python, str(runner_script)] + base_args
    else:
        cmd = ["conda", "run", "-n", cp3_env_name, "python", str(runner_script)] + base_args

    # Calculate expected output file path for validation
    expected_filename = get_expected_output_filename(raw_path, channel, timepoint, scene_idx)
    expected_output_path = Path(output_dir) / expected_filename

    # Log the command and expected output (both logger and print for visibility)
    logger.info(f"[{task_id}] Running denoise subprocess")
    logger.info(f"[{task_id}] Output dir: {output_dir}")
    logger.info(f"[{task_id}] Expected output: {expected_output_path}")
    logger.debug(f"[{task_id}] Full command: {' '.join(cmd)}")
    print(f"[{task_id}] Expected output: {expected_output_path}", flush=True)

    try:
        # Run subprocess
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300  # 5 minute timeout per task
        )

        # Log subprocess output for debugging
        if result.stdout:
            logger.debug(f"[{task_id}] STDOUT:\n{result.stdout[-500:]}")  # Last 500 chars
        if result.stderr:
            logger.debug(f"[{task_id}] STDERR:\n{result.stderr[-500:]}")

        if result.returncode != 0:
            error_msg = result.stderr if result.stderr else result.stdout
            logger.error(f"[{task_id}] Subprocess failed with code {result.returncode}")
            logger.error(f"[{task_id}] Error output: {error_msg[:500]}")
            return 1, f"✗ {task_id} failed (exit code {result.returncode}): {error_msg[:200]}"

        # CRITICAL: Verify the output file actually exists
        if expected_output_path.exists():
            file_size = expected_output_path.stat().st_size
            logger.info(f"[{task_id}] ✓ Output file verified: {expected_output_path} ({file_size} bytes)")
            print(f"[{task_id}] ✓ VERIFIED: {expected_output_path} ({file_size} bytes)", flush=True)
            return 0, f"✓ {task_id} completed -> {expected_output_path.name}"
        else:
            # Subprocess returned 0 but file doesn't exist - this is the bug!
            print(f"[{task_id}] ✗ FILE NOT FOUND: {expected_output_path}", flush=True)
            logger.error(f"[{task_id}] ✗ Subprocess succeeded but OUTPUT FILE NOT FOUND: {expected_output_path}")
            logger.error(f"[{task_id}] Checking output directory contents...")

            # List what's actually in the output directory
            output_dir_path = Path(output_dir)
            if output_dir_path.exists():
                files_in_dir = list(output_dir_path.glob("*"))
                dir_contents = [f.name for f in files_in_dir[:20]]
                logger.error(f"[{task_id}] Files in {output_dir}: {dir_contents}")
                print(f"[{task_id}] Directory contains: {dir_contents}", flush=True)
            else:
                logger.error(f"[{task_id}] Output directory does not exist: {output_dir}")
                print(f"[{task_id}] ✗ Output directory does not exist: {output_dir}", flush=True)

            # Also log the subprocess output to help debug
            if result.stdout:
                logger.error(f"[{task_id}] Subprocess STDOUT:\n{result.stdout}")
                print(f"[{task_id}] Subprocess output:\n{result.stdout[-1000:]}", flush=True)

            return 1, f"✗ {task_id} subprocess OK but file missing: {expected_output_path}"

    except subprocess.TimeoutExpired:
        logger.error(f"[{task_id}] Subprocess timed out after 300s")
        return 1, f"✗ {task_id} timeout"
    except Exception as e:
        logger.error(f"[{task_id}] Exception: {str(e)}")
        return 1, f"✗ {task_id} error: {str(e)[:200]}"


def denoise_cp3_parallel(
    raw_path: str,
    output_dir: str,
    params: dict[str, Any],
    scene_idx: Optional[int] = None,
    cp3_python: Optional[str] = None,
    cp3_env_name: str = "cellpose3",
    max_workers: int = 4,
    output_callback=None,
) -> tuple[int, Path]:
    """
    Run CP3 denoising with parallelization over (channel, timepoint) combinations.

    Parameters
    ----------
    raw_path : str
        Path to raw image
    output_dir : str
        Output directory
    params : Dict[str, Any]
        Denoising parameters
    scene_idx : int, optional
        Scene index
    cp3_python : str, optional
        CP3 python executable
    cp3_env_name : str
        CP3 conda environment
    max_workers : int
        Number of parallel workers (default: 4)
    output_callback : callable, optional
        Callback for progress updates

    Returns
    -------
    Tuple[int, Path]
        (exit_code, output_directory)
    """
    # Ensure output directory exists
    # CP3 runner will create Denoised/ and Raw/ subdirectories
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse parameters
    mode = params.get("denoise_method", "Dynamic Rescaling")
    is_constant = "Constant" in mode
    mode_str = "constant" if is_constant else "dynamic"

    norm = params.get("denoise_norm", "percentile") if not is_constant else "none"
    p_low = float(params.get("denoise_p_low", 1.0))
    p_high = float(params.get("denoise_p_high", 99.0))

    channels_str = params.get("denoise_channels", "0").strip()

    # DEBUG: Log parameter values received
    logger.info("[Parallel Denoise] Parameters received:")
    logger.info(f"  denoise_channels: '{channels_str}'")
    logger.info(f"  tp_range: '{params.get('tp_range', '')}'")
    if output_callback:
        output_callback(f"[DEBUG] Channels param: '{channels_str}', TP range param: '{params.get('tp_range', '')}'")

    # Parse channels
    if channels_str.lower() == "all":
        # Get actual channel count from metadata
        if BIOIO_AVAILABLE:
            try:
                img = BioImage(raw_path, scene=scene_idx if scene_idx is not None else 0)
                n_channels = img.dims.C
                channels = list(range(n_channels))
                logger.info(f"  'all' channels resolved to {n_channels} channels from metadata: {channels}")
                if output_callback:
                    output_callback(f"[DEBUG] Detected {n_channels} channels in file, processing all: {channels}")
            except Exception as e:
                logger.error(f"  Failed to get channel count from metadata: {e}")
                logger.warning("  Falling back to channels [0] only")
                channels = [0]  # Safe fallback to single channel
                if output_callback:
                    output_callback("[WARNING] Could not detect channels, defaulting to [0]")
        else:
            logger.error("  'all' channels specified but bioio not available")
            channels = [0]  # Safe fallback
            if output_callback:
                output_callback("[ERROR] bioio not available, defaulting to channel [0]")
    else:
        channels = [int(c.strip()) for c in channels_str.split(",") if c.strip()]
        logger.info(f"  Explicit channels: {channels}")

    # Parse timepoints
    tp_range = parse_timepoint_range(params.get("tp_range", ""))
    if tp_range:
        timepoints = list(range(tp_range[0], tp_range[1] + 1))
        logger.info(f"  Timepoint range: {tp_range[0]}-{tp_range[1]} = {len(timepoints)} timepoint(s)")
    else:
        # No timepoint range specified - process timepoint 0 only as safe default
        timepoints = [0]
        logger.warning("  No tp_range specified, defaulting to timepoint [0]")
        if output_callback:
            output_callback("[WARNING] No timepoint range specified, defaulting to [0]")

    # Build full task list: (channel, timepoint) pairs
    all_tasks = [(ch, tp) for ch in channels for tp in timepoints]

    # Smart filtering: skip tasks that already have output
    tasks_to_skip = []
    tasks_to_process = []

    for ch, tp in all_tasks:
        # Check if this specific (channel, timepoint) has output
        task_range = (tp, tp)  # Single timepoint as range
        if check_denoise_output_exists(output_dir, str(ch), task_range):
            tasks_to_skip.append((ch, tp))
        else:
            tasks_to_process.append((ch, tp))

    # Log detailed status (both to logger and callback)
    task_analysis_msg = "[Parallel Denoise] Task analysis:"
    logger.info(task_analysis_msg)
    if output_callback:
        output_callback(task_analysis_msg)

    total_msg = f"  Total possible tasks: {len(all_tasks)} ({len(channels)} channels × {len(timepoints)} timepoints)"
    logger.info(total_msg)
    if output_callback:
        output_callback(total_msg)

    skip_header = f"  Tasks to skip (output exists): {len(tasks_to_skip)}"
    logger.info(skip_header)
    if output_callback:
        output_callback(skip_header)

    if tasks_to_skip:
        for ch, tp in tasks_to_skip:
            skip_detail = f"    - Skipping C{ch}_T{tp:04d} (output exists)"
            logger.info(skip_detail)
            if output_callback:
                output_callback(skip_detail)

    process_header = f"  Tasks to process (need denoising): {len(tasks_to_process)}"
    logger.info(process_header)
    if output_callback:
        output_callback(process_header)

    if tasks_to_process:
        for ch, tp in tasks_to_process:
            process_detail = f"    - Processing C{ch}_T{tp:04d}"
            logger.info(process_detail)
            if output_callback:
                output_callback(process_detail)

    if output_callback:
        output_callback(f"[Parallel Denoise] Skipping {len(tasks_to_skip)}, processing {len(tasks_to_process)} tasks")
        if len(tasks_to_process) > 0:
            # Adjust max_workers based on actual tasks needed
            workers_to_use = min(max_workers, len(tasks_to_process))
            output_callback(f"[Parallel Denoise] Using {workers_to_use} workers for {len(tasks_to_process)} tasks")
        else:
            output_callback("[Parallel Denoise] All tasks complete - skipping denoising")

    # Execute tasks in parallel
    completed = 0
    failed = 0
    skipped = len(tasks_to_skip)

    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks_to_process))) as executor:
        # Submit only tasks that need processing
        futures = {}
        for ch, tp in tasks_to_process:
            future = executor.submit(
                denoise_single_task,
                raw_path=raw_path,
                output_dir=str(output_dir),
                channel=ch,
                timepoint=tp,
                mode=mode_str,
                norm=norm,
                p_low=p_low,
                p_high=p_high,
                raw_max=int(params.get("const_raw_max", 2000)) if is_constant else None,
                p99=int(params.get("const_p99", 8000)) if is_constant else None,
                out_min=float(params.get("const_out_min", 0.0)) if is_constant else None,
                out_max=float(params.get("const_out_max", 65535.0)) if is_constant else None,
                black_offset=int(params.get("denoise_black_offset", 100)),
                eval_mode=params.get("denoise_eval_mode", "slice"),
                save_raw=False,  # denoise_save_raw is for Raw Extraction only, not denoise
                scene_idx=scene_idx,
                cp3_python=cp3_python,
                cp3_env_name=cp3_env_name,
            )
            futures[future] = (ch, tp)

        # Process results as they complete
        for future in as_completed(futures):
            ch, tp = futures[future]
            try:
                exit_code, message = future.result()
                if exit_code == 0:
                    completed += 1
                    total_processed = skipped + completed + failed
                    logger.info(f"[Progress] {total_processed}/{len(all_tasks)} - {message}")
                    if output_callback:
                        output_callback(f"[Progress] {total_processed}/{len(all_tasks)} - {message}")
                else:
                    failed += 1
                    logger.error(message)
                    if output_callback:
                        output_callback(f"[Error] {message}")
            except Exception as e:
                failed += 1
                logger.error(f"Task C{ch}_T{tp} exception: {e}")
                if output_callback:
                    output_callback(f"[Error] C{ch}_T{tp} exception: {e}")

    # Summary with detailed breakdown
    summary = f"[Parallel Denoise] Complete: {skipped} skipped, {completed} succeeded, {failed} failed (total {len(all_tasks)})"
    logger.info(summary)
    if output_callback:
        output_callback(summary)

    exit_code = 0 if failed == 0 else 1
    return exit_code, output_dir
