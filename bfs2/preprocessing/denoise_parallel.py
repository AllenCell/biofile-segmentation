"""
Parallel denoising wrapper for CP3.

The original CP3 runner processes sequentially (for ch, for t_idx).
This module parallelizes processing of (channel, timepoint) combinations
using concurrent.futures.ThreadPoolExecutor.
"""

import logging
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .denoise import check_denoise_output_exists, parse_timepoint_range

logger = logging.getLogger(__name__)


def get_available_channels_from_tiff_dir(tiff_dir: Path) -> set[int]:
    """
    Detect which channels are available in a TIFF directory.

    Looks for files matching pattern *_C{channel}_T*.tif and returns
    the set of channel indices found.

    Parameters
    ----------
    tiff_dir : Path
        Directory containing TIFF files

    Returns
    -------
    set[int]
        Set of channel indices found in the directory
    """
    if not tiff_dir.is_dir():
        return set()

    channels_found = set()
    pattern = re.compile(r'_C(\d+)_T\d+\.tif', re.IGNORECASE)

    for tiff_file in tiff_dir.glob("*.tif"):
        match = pattern.search(tiff_file.name)
        if match:
            channels_found.add(int(match.group(1)))

    return channels_found

# Try to import bioio for metadata extraction
try:
    from bioio import BioImage
    BIOIO_AVAILABLE = True
except ImportError:
    BIOIO_AVAILABLE = False
    logger.warning("bioio not available - 'all' channels mode will not work correctly")


def get_expected_output_filename(raw_path: str, channel: int, timepoint: int, scene_idx: int | None) -> str:
    """
    Generate the expected output filename for a denoise task.

    Matches the naming convention in denoise_cp3_runner.py:
    {raw_stem}{scene_suffix}_C{ch}_T{t_idx:04d}.tif

    For TIFF directories: uses directory name as stem, scene already embedded in name
    For raw files: uses file stem with scene suffix added
    """
    import re

    path = Path(raw_path)
    is_tiff_dir = path.is_dir()

    if is_tiff_dir:
        # For TIFF directories, use the full directory name as the stem
        # (dots are part of the name, not extensions)
        raw_stem = path.name

        # Check if scene is already in the directory name (e.g., "filename_S0")
        # If so, don't add scene suffix again
        if re.search(r'_S\d+$', raw_stem):
            scene_suffix = ""
        else:
            scene_suffix = f"_S{scene_idx}" if scene_idx is not None else ""
    else:
        # For raw files, use file stem and strip extension suffixes like .ome
        raw_stem = path.stem
        while '.' in raw_stem:
            raw_stem, _ = raw_stem.rsplit('.', 1)
        scene_suffix = f"_S{scene_idx}" if scene_idx is not None else ""

    return f"{raw_stem}{scene_suffix}_C{channel}_T{timepoint:04d}.tif"


def denoise_all_channels_task(
    raw_path: str,
    output_dir: str,
    channels: list[int],
    tp_start: int,
    tp_end: int,
    mode: str,
    norm: str,
    p_low: float,
    p_high: float,
    channel_params: dict,  # {ch: (raw_max, out_min, out_max)}
    black_offset: int = 100,
    eval_mode: str = "slice",
    save_raw: bool = False,
    scene_idx: int | None = None,
    cp3_python: str | None = None,
    cp3_env_name: str = "bfs2-cp3",
    threaded_workers: int = 4,
) -> tuple[int, str, int]:
    """
    Denoise ALL channels and ALL timepoints in a SINGLE subprocess.

    This is the most memory-efficient mode: loads the DenoiseModel once
    and reuses it for all channels and timepoints.

    Parameters
    ----------
    raw_path : str
        Path to raw image file or TIFF directory
    output_dir : str
        Output directory
    channels : list[int]
        List of channels to process
    tp_start : int
        First timepoint (1-based)
    tp_end : int
        Last timepoint (1-based)
    mode : str
        "dynamic" or "constant"
    norm : str
        Normalization method
    p_low, p_high : float
        Percentile bounds for dynamic mode
    channel_params : dict
        Per-channel parameters: {ch: (raw_max, out_min, out_max)}
    black_offset : int
        Black offset value
    eval_mode : str
        "slice" or "3d"
    save_raw : bool
        Whether to save raw data
    scene_idx : int, optional
        Scene index
    cp3_python : str, optional
        Path to CP3 Python executable
    cp3_env_name : str
        CP3 conda environment name

    Returns
    -------
    tuple[int, str, int]
        (exit_code, message, num_timepoints_processed)
    """
    task_id = "all_channels"
    num_timepoints = (tp_end - tp_start + 1) * len(channels)
    channels_str = ",".join(str(ch) for ch in channels)

    runner_script = Path(__file__).parent / "denoise_cp3_runner.py"

    base_args = [
        "--raw", str(raw_path),
        "--out", str(output_dir),
        "--channels", channels_str,  # ALL channels in one call
        "--max_workers", str(threaded_workers),  # Enable threaded workers inside subprocess
        "--file_workers", "2",
        "--black_offset", str(black_offset),
        "--eval_mode", eval_mode,
        "--tp_start", str(tp_start),
        "--tp_end", str(tp_end),
        "--threaded",  # Enable multithreaded mode with shared model
    ]

    if save_raw:
        base_args.append("--save_raw")

    if mode == "constant":
        base_args.extend(["--mode", "constant"])
        # Add per-channel parameters
        for ch, (raw_max, out_min, out_max) in channel_params.items():
            base_args.extend([
                f"--ch{ch}_raw_max", str(raw_max or 2000),
                f"--ch{ch}_out_min", str(out_min or 0),
                f"--ch{ch}_out_max", str(out_max or 65535),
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

    logger.info(f"[{task_id}] Running SINGLE subprocess with {threaded_workers} threaded workers for {len(channels)} channels, {tp_end - tp_start + 1} timepoints")
    logger.info(f"[{task_id}] Channels: {channels_str}, Timepoints: T{tp_start:04d}-T{tp_end:04d}")
    logger.info(f"[{task_id}] This loads the model ONCE and uses {threaded_workers} threads for parallel I/O with GPU inference")
    print(f"[{task_id}] Processing {len(channels)} channels x {tp_end - tp_start + 1} timepoints with {threaded_workers} threaded workers", flush=True)

    try:
        if not runner_script.exists():
            logger.error(f"[{task_id}] Runner script not found: {runner_script}")
            return 1, f"[X] Runner script not found: {runner_script}", 0

        import platform
        use_shell = platform.system() == "Windows" and cmd[0] == "conda"

        # Generous timeout: 30 seconds per timepoint per channel
        timeout_seconds = max(600, num_timepoints * 30)

        if use_shell:
            cmd_str = subprocess.list2cmdline(cmd)
            result = subprocess.run(
                cmd_str,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                shell=True
            )
        else:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds
            )

        if result.stdout:
            logger.debug(f"[{task_id}] STDOUT:\n{result.stdout[-2000:]}")
        if result.stderr:
            logger.debug(f"[{task_id}] STDERR:\n{result.stderr[-500:]}")

        if result.returncode != 0:
            error_msg = result.stderr if result.stderr else result.stdout
            logger.error(f"[{task_id}] Subprocess failed with code {result.returncode}")
            return 1, f"[X] Subprocess failed (exit code {result.returncode}): {error_msg[:200]}", 0

        # Verify output files
        output_dir_path = Path(output_dir)
        files_found = 0
        for ch in channels:
            for tp in range(tp_start, tp_end + 1):
                expected_filename = get_expected_output_filename(raw_path, ch, tp, scene_idx)
                if (output_dir_path / expected_filename).exists():
                    files_found += 1

        expected_total = len(channels) * (tp_end - tp_start + 1)
        if files_found == expected_total:
            logger.info(f"[{task_id}] [OK] All {files_found} output files verified")
            print(f"[{task_id}] [OK] All {files_found} files completed", flush=True)
            return 0, f"[OK] Completed {files_found} files ({len(channels)} channels x {tp_end - tp_start + 1} timepoints)", files_found
        elif files_found > 0:
            logger.warning(f"[{task_id}] Partial: {files_found}/{expected_total} files created")
            return 0, f"[PARTIAL] {files_found}/{expected_total} files created", files_found
        else:
            logger.error(f"[{task_id}] No output files created")
            if result.stdout:
                print(f"[{task_id}] Subprocess output:\n{result.stdout[-1500:]}", flush=True)
            return 1, "[X] No output files created", 0

    except subprocess.TimeoutExpired:
        logger.error(f"[{task_id}] Subprocess timed out after {timeout_seconds}s")
        return 1, f"[X] Timeout after {timeout_seconds}s", 0
    except FileNotFoundError:
        cmd_preview = ' '.join(cmd[:3]) if len(cmd) > 3 else ' '.join(cmd)
        logger.error(f"[{task_id}] Command not found: {cmd_preview}...")
        return 1, f"[X] Command not found: {cmd_preview}... (set cp3_python in params)", 0
    except Exception as e:
        logger.error(f"[{task_id}] Exception: {str(e)}")
        return 1, f"[X] Error: {str(e)[:200]}", 0


def denoise_channel_task(
    raw_path: str,
    output_dir: str,
    channel: int,
    tp_start: int,
    tp_end: int,
    mode: str,
    norm: str,
    p_low: float,
    p_high: float,
    raw_max: int | None = None,
    p99: int | None = None,
    out_min: float | None = None,
    out_max: float | None = None,
    black_offset: int = 100,
    eval_mode: str = "slice",
    save_raw: bool = False,
    scene_idx: int | None = None,
    cp3_python: str | None = None,
    cp3_env_name: str = "bfs2-cp3",
    threaded_workers: int = 4,
) -> tuple[int, str, int]:
    """
    Denoise ALL timepoints for a single channel in one subprocess.

    This loads the DenoiseModel once and reuses it for all timepoints,
    which is much more memory efficient than spawning separate subprocesses.

    Parameters
    ----------
    raw_path : str
        Path to raw image file or TIFF directory
    output_dir : str
        Output directory
    channel : int
        Channel index
    tp_start : int
        First timepoint to process (1-based)
    tp_end : int
        Last timepoint to process (1-based)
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
    Tuple[int, str, int]
        (exit_code, output_message, num_timepoints_processed)
    """
    task_id = f"C{channel}"
    num_timepoints = tp_end - tp_start + 1

    # Build command for channel with timepoint range
    runner_script = Path(__file__).parent / "denoise_cp3_runner.py"

    base_args = [
        "--raw", str(raw_path),
        "--out", str(output_dir),
        "--channels", str(channel),
        "--max_workers", str(threaded_workers),  # Enable threaded workers inside subprocess
        "--file_workers", "2",
        "--black_offset", str(black_offset),
        "--eval_mode", eval_mode,
        "--tp_start", str(tp_start),
        "--tp_end", str(tp_end),  # Process ALL timepoints in range
        "--threaded",  # Enable multithreaded mode with shared model
    ]

    if save_raw:
        base_args.append("--save_raw")

    # Add mode-specific parameters
    if mode == "constant":
        base_args.extend([
            "--mode", "constant",
            f"--ch{channel}_raw_max", str(raw_max or 2000),
            f"--ch{channel}_out_min", str(out_min or 0),
            f"--ch{channel}_out_max", str(out_max or 65535),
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

    # Log the command
    logger.info(f"[{task_id}] Running denoise subprocess with {threaded_workers} threaded workers for {num_timepoints} timepoints (T{tp_start:04d}-T{tp_end:04d})")
    logger.info(f"[{task_id}] Output dir: {output_dir}")
    logger.info(f"[{task_id}] Command: {' '.join(cmd[:5])}...")
    logger.debug(f"[{task_id}] Full command: {' '.join(cmd)}")
    print(f"[{task_id}] Processing {num_timepoints} timepoints (T{tp_start:04d}-T{tp_end:04d}) with {threaded_workers} threads", flush=True)

    try:
        # Check if runner script exists
        if not runner_script.exists():
            logger.error(f"[{task_id}] Runner script not found: {runner_script}")
            return 1, f"[X] {task_id} runner script not found: {runner_script}", 0

        # Run subprocess
        # On Windows, shell=True may be needed for conda commands
        import platform
        use_shell = platform.system() == "Windows" and cmd[0] == "conda"

        # Timeout scales with number of timepoints (30 seconds per timepoint, minimum 5 minutes)
        timeout_seconds = max(300, num_timepoints * 30)

        # When using shell=True on Windows, convert command list to string
        if use_shell:
            cmd_str = subprocess.list2cmdline(cmd)
            result = subprocess.run(
                cmd_str,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                shell=True
            )
        else:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds
            )

        # Log subprocess output for debugging
        if result.stdout:
            logger.debug(f"[{task_id}] STDOUT:\n{result.stdout[-1000:]}")
        if result.stderr:
            logger.debug(f"[{task_id}] STDERR:\n{result.stderr[-500:]}")

        if result.returncode != 0:
            error_msg = result.stderr if result.stderr else result.stdout
            logger.error(f"[{task_id}] Subprocess failed with code {result.returncode}")
            logger.error(f"[{task_id}] Error output: {error_msg[:500]}")
            return 1, f"[X] {task_id} failed (exit code {result.returncode}): {error_msg[:200]}", 0

        # Verify output files exist for all timepoints
        output_dir_path = Path(output_dir)
        files_found = 0
        files_missing = []

        for tp in range(tp_start, tp_end + 1):
            expected_filename = get_expected_output_filename(raw_path, channel, tp, scene_idx)
            expected_path = output_dir_path / expected_filename
            if expected_path.exists():
                files_found += 1
            else:
                files_missing.append(tp)

        if files_found == num_timepoints:
            logger.info(f"[{task_id}] [OK] All {num_timepoints} output files verified")
            print(f"[{task_id}] [OK] All {num_timepoints} timepoints completed", flush=True)
            return 0, f"[OK] {task_id} completed {num_timepoints} timepoints", num_timepoints
        elif files_found > 0:
            # Partial success
            logger.warning(f"[{task_id}] Partial: {files_found}/{num_timepoints} files created, missing T{files_missing[:5]}")
            print(f"[{task_id}] [PARTIAL] {files_found}/{num_timepoints} files created", flush=True)
            return 0, f"[PARTIAL] {task_id}: {files_found}/{num_timepoints} files", files_found
        else:
            # No files created
            logger.error(f"[{task_id}] [X] No output files created")
            if result.stdout:
                logger.error(f"[{task_id}] Subprocess STDOUT:\n{result.stdout}")
                print(f"[{task_id}] Subprocess output:\n{result.stdout[-1000:]}", flush=True)
            return 1, f"[X] {task_id} no output files created", 0

    except subprocess.TimeoutExpired:
        logger.error(f"[{task_id}] Subprocess timed out after {timeout_seconds}s")
        return 1, f"[X] {task_id} timeout after {timeout_seconds}s", 0
    except FileNotFoundError as e:
        cmd_preview = ' '.join(cmd[:3]) if len(cmd) > 3 else ' '.join(cmd)
        logger.error(f"[{task_id}] Command not found: {cmd_preview}...")
        logger.error(f"[{task_id}] FileNotFoundError: {str(e)}")
        logger.error(f"[{task_id}] Tip: Set 'cp3_python' parameter to direct path to Python in your bfs2-cp3 environment")
        return 1, f"[X] {task_id} command not found: {cmd_preview}... (set cp3_python in params)", 0
    except Exception as e:
        logger.error(f"[{task_id}] Exception: {str(e)}")
        logger.error(f"[{task_id}] Command was: {' '.join(cmd[:5])}...")
        return 1, f"[X] {task_id} error: {str(e)[:200]}", 0


def denoise_cp3_parallel(
    raw_path: str,
    output_dir: str,
    params: dict[str, Any],
    scene_idx: int | None = None,
    cp3_python: str | None = None,
    cp3_env_name: str = "bfs2-cp3",
    max_workers: int = 4,
    output_callback=None,
) -> tuple[int, Path]:
    """
    Run CP3 denoising with parallelization.

    By default (max_workers=4), parallelizes by channel with each worker
    loading its own model. This maximizes GPU utilization but uses more memory.

    Set max_workers=1 for memory-constrained systems - this spawns a SINGLE
    subprocess that loads the model once and processes sequentially.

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

    # Resolve CP3 Python executable based on environment type settings in params
    # Priority: 1) explicit cp3_python arg, 2) cp3_python from params, 3) cp3_env_type settings
    # Debug: log relevant params
    logger.info(f"[Parallel Denoise] cp3_python arg: '{cp3_python}'")
    logger.info(f"[Parallel Denoise] params cp3_python: '{params.get('cp3_python', '')}'")
    logger.info(f"[Parallel Denoise] params cp3_env_type: '{params.get('cp3_env_type', 'conda')}'")
    logger.info(f"[Parallel Denoise] params cp3_env_name: '{params.get('cp3_env_name', 'bfs2-cp3')}'")

    if not cp3_python or not Path(cp3_python).exists():
        # Check params for Python path
        params_cp3_python = params.get("cp3_python", "")
        if params_cp3_python and Path(params_cp3_python).exists():
            cp3_python = params_cp3_python
            logger.info(f"[Parallel Denoise] Using cp3_python from params: {cp3_python}")
        else:
            # Check environment type
            cp3_env_type = str(params.get("cp3_env_type", "conda")).lower()
            if cp3_env_type == "direct":
                # Direct mode but no valid path - error
                logger.error(f"[Parallel Denoise] cp3_env_type is 'direct' but cp3_python not set or invalid: {params_cp3_python}")
            elif cp3_env_type in ("uv", "venv"):
                # Try to construct Python path from env_path
                env_path = params.get("cp3_env_path", "")
                if env_path:
                    import platform
                    if platform.system() == "Windows":
                        candidate = Path(env_path) / "Scripts" / "python.exe"
                    else:
                        candidate = Path(env_path) / "bin" / "python"
                    if candidate.exists():
                        cp3_python = str(candidate)
                        logger.info(f"[Parallel Denoise] Using Python from {cp3_env_type} env: {cp3_python}")
            elif cp3_env_type == "conda":
                # Use cp3_env_name with conda run (cp3_python stays None)
                cp3_env_name = params.get("cp3_env_name", cp3_env_name)
                logger.info(f"[Parallel Denoise] Using conda environment: {cp3_env_name}")

    if cp3_python:
        logger.info(f"[Parallel Denoise] Resolved cp3_python: {cp3_python}")
    else:
        logger.info(f"[Parallel Denoise] Will use conda run with env: {cp3_env_name}")

    # Parse parameters (case-insensitive check)
    mode = str(params.get("denoise_method", "dynamic")).strip().lower()
    is_constant = "constant" in mode
    mode_str = "constant" if is_constant else "dynamic"

    norm = params.get("denoise_norm", "percentile") if not is_constant else "none"
    p_low = float(params.get("denoise_p_low", 1.0))
    p_high = float(params.get("denoise_p_high", 99.0))

    # Allow max_workers override from params (denoise_max_workers)
    # Default is 4 for good GPU utilization; set to 1 for memory-constrained systems
    params_max_workers = params.get("denoise_max_workers", None)
    if params_max_workers is not None:
        try:
            max_workers = int(params_max_workers)
            logger.info(f"[Parallel Denoise] Using denoise_max_workers from params: {max_workers}")
        except (ValueError, TypeError):
            pass  # Keep the default/passed value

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

    # For TIFF directory inputs, validate which channels actually exist
    input_path = Path(raw_path)
    if input_path.is_dir():
        available_channels = get_available_channels_from_tiff_dir(input_path)
        if available_channels:
            logger.info(f"  Available channels in TIFF directory: {sorted(available_channels)}")
            if output_callback:
                output_callback(f"[DEBUG] Available channels in input: {sorted(available_channels)}")

            # Filter out channels that don't exist
            missing_channels = [ch for ch in channels if ch not in available_channels]
            if missing_channels:
                logger.warning(f"  Channels {missing_channels} not found in input directory, skipping them")
                if output_callback:
                    output_callback(f"[WARNING] Channels {missing_channels} not found in input, skipping")
                channels = [ch for ch in channels if ch in available_channels]

            if not channels:
                logger.error("  No valid channels to process after filtering")
                if output_callback:
                    output_callback("[ERROR] No valid channels to process")
                return 1, output_dir
        else:
            logger.warning(f"  Could not detect channels in TIFF directory: {input_path}")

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

    # Build channel-based task list (one task per channel, processing all timepoints)
    # This is more memory efficient: each subprocess loads the model ONCE and reuses it
    total_timepoints = len(channels) * len(timepoints)

    # For each channel, determine which timepoints need processing
    channel_tasks = {}  # channel -> list of timepoints to process
    skipped_count = 0

    for ch in channels:
        tps_to_process = []
        for tp in timepoints:
            task_range = (tp, tp)
            if check_denoise_output_exists(output_dir, str(ch), task_range):
                skipped_count += 1
            else:
                tps_to_process.append(tp)
        if tps_to_process:
            channel_tasks[ch] = tps_to_process

    # Log task analysis
    task_analysis_msg = "[Parallel Denoise] Task analysis (channel-based for memory efficiency):"
    logger.info(task_analysis_msg)
    if output_callback:
        output_callback(task_analysis_msg)

    total_msg = f"  Total timepoints: {total_timepoints} ({len(channels)} channels x {len(timepoints)} timepoints)"
    logger.info(total_msg)
    if output_callback:
        output_callback(total_msg)

    skip_msg = f"  Skipped (output exists): {skipped_count}"
    logger.info(skip_msg)
    if output_callback:
        output_callback(skip_msg)

    to_process_count = sum(len(tps) for tps in channel_tasks.values())
    process_msg = f"  To process: {to_process_count} timepoints across {len(channel_tasks)} channel(s)"
    logger.info(process_msg)
    if output_callback:
        output_callback(process_msg)

    for ch, tps in channel_tasks.items():
        ch_detail = f"    - Channel {ch}: {len(tps)} timepoints (T{min(tps):04d}-T{max(tps):04d})"
        logger.info(ch_detail)
        if output_callback:
            output_callback(ch_detail)

    if not channel_tasks:
        if output_callback:
            output_callback("[Parallel Denoise] All tasks complete - skipping denoising")
        return 0, output_dir

    # Build per-channel parameters for constant mode
    channel_params = {}
    for ch in channel_tasks.keys():
        if is_constant:
            ch_raw_max = int(params.get(f"const_ch{ch}_raw_max", 2000))
            ch_out_min = float(params.get(f"const_ch{ch}_out_min", 0.0))
            ch_out_max = float(params.get(f"const_ch{ch}_out_max", 65535.0))
            channel_params[ch] = (ch_raw_max, ch_out_min, ch_out_max)
            logger.info(f"[Parallel Denoise] Ch{ch}: raw_max={ch_raw_max}, out_min={ch_out_min}, out_max={ch_out_max}")

    # Determine execution mode
    if max_workers == 1 or len(channel_tasks) == 1:
        # SINGLE SUBPROCESS MODE: Most memory efficient
        # Loads model ONCE and processes all channels/timepoints with threaded I/O
        # Use denoise_max_workers param for threaded workers (default: 4)
        threaded_workers = int(params.get("denoise_max_workers", 4))

        efficiency_msg = f"[Parallel Denoise] Using SINGLE subprocess mode with {threaded_workers} threaded workers (shared model)"
        logger.info(efficiency_msg)
        if output_callback:
            output_callback(efficiency_msg)
            output_callback("[Parallel Denoise] Model loaded ONCE - threads parallelize I/O while GPU inference runs")

        # Get global timepoint range across all channels
        all_tps = [tp for tps in channel_tasks.values() for tp in tps]
        global_tp_start = min(all_tps)
        global_tp_end = max(all_tps)
        channels_to_process = list(channel_tasks.keys())

        exit_code, message, completed_timepoints = denoise_all_channels_task(
            raw_path=raw_path,
            output_dir=str(output_dir),
            channels=channels_to_process,
            tp_start=global_tp_start,
            tp_end=global_tp_end,
            mode=mode_str,
            norm=norm,
            p_low=p_low,
            p_high=p_high,
            channel_params=channel_params,
            black_offset=int(params.get("denoise_black_offset", 100)),
            eval_mode=params.get("denoise_eval_mode", "slice"),
            save_raw=False,
            scene_idx=scene_idx,
            cp3_python=cp3_python,
            cp3_env_name=cp3_env_name,
            threaded_workers=threaded_workers,
        )

        if exit_code == 0:
            if output_callback:
                output_callback(f"[Progress] {message}")
        else:
            if output_callback:
                output_callback(f"[Error] {message}")

        # Summary
        summary = f"[Parallel Denoise] Complete: {skipped_count} skipped, {completed_timepoints} processed"
        logger.info(summary)
        if output_callback:
            output_callback(summary)

        return exit_code, output_dir

    else:
        # PARALLEL MODE: One subprocess per channel (trades memory for speed)
        # Each subprocess still uses threaded workers internally for parallel I/O
        workers_to_use = min(max_workers, len(channel_tasks))
        threaded_workers = int(params.get("denoise_max_workers", 4))
        efficiency_msg = f"[Parallel Denoise] Using {workers_to_use} parallel subprocesses for {len(channel_tasks)} channel(s), each with {threaded_workers} threaded workers"
        logger.info(efficiency_msg)
        if output_callback:
            output_callback(efficiency_msg)

        completed_timepoints = 0
        failed_channels = 0

        with ThreadPoolExecutor(max_workers=workers_to_use) as executor:
            futures = {}
            for ch, tps in channel_tasks.items():
                tp_start = min(tps)
                tp_end = max(tps)
                ch_params = channel_params.get(ch, (None, None, None))

                future = executor.submit(
                    denoise_channel_task,
                    raw_path=raw_path,
                    output_dir=str(output_dir),
                    channel=ch,
                    tp_start=tp_start,
                    tp_end=tp_end,
                    mode=mode_str,
                    norm=norm,
                    p_low=p_low,
                    p_high=p_high,
                    raw_max=ch_params[0],
                    p99=None,
                    out_min=ch_params[1],
                    out_max=ch_params[2],
                    black_offset=int(params.get("denoise_black_offset", 100)),
                    eval_mode=params.get("denoise_eval_mode", "slice"),
                    save_raw=False,
                    scene_idx=scene_idx,
                    cp3_python=cp3_python,
                    cp3_env_name=cp3_env_name,
                    threaded_workers=threaded_workers,
                )
                futures[future] = (ch, len(tps))

            for future in as_completed(futures):
                ch, expected_count = futures[future]
                try:
                    exit_code, message, actual_count = future.result()
                    if exit_code == 0:
                        completed_timepoints += actual_count
                        progress_msg = f"[Progress] C{ch}: {message}"
                        logger.info(progress_msg)
                        if output_callback:
                            output_callback(progress_msg)
                    else:
                        failed_channels += 1
                        logger.error(message)
                        if output_callback:
                            output_callback(f"[Error] {message}")
                except Exception as e:
                    failed_channels += 1
                    logger.error(f"Channel C{ch} exception: {e}")
                    if output_callback:
                        output_callback(f"[Error] C{ch} exception: {e}")

        # Summary
        summary = f"[Parallel Denoise] Complete: {skipped_count} skipped, {completed_timepoints} processed, {failed_channels} channel(s) failed"
        logger.info(summary)
        if output_callback:
            output_callback(summary)

    exit_code = 0 if failed_channels == 0 else 1
    return exit_code, output_dir
