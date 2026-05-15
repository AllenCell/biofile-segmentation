"""
Batch processing orchestration for multi-timepoint feature extraction.

This module provides the main entry point for processing multiple timepoints
in parallel with memory-aware scheduling, GPU concurrency control, and
streaming CSV output.

Functions
---------
run_feature_extraction : Main batch processing function
estimate_tp_bytes : Estimate memory footprint per timepoint
parse_channels : Parse channel specification string
parse_gpu_metrics : Parse and validate GPU metrics string

Dependencies
------------
numpy : Array operations
pandas : DataFrame operations
multiprocessing : Process pool and semaphore management
concurrent.futures : Parallel execution and task management
tqdm : Progress bar
glob : File pattern matching
psutil : RAM detection (optional)

Notes
-----
Extracted from original cp_measure_extract_async_memaware_gpu_only_v2.py
lines 527-706. All scheduling and I/O logic preserved exactly.

Key Features:
- Memory-aware in-flight task limiting
- GPU concurrency control via semaphore
- Ordered CSV output despite parallel processing
- Progress tracking with tqdm
"""

from __future__ import annotations

import glob
import multiprocessing as mp
import os
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..utils.stop_flag import StopProcessing, is_stop_requested
from .image_readers import MaskReader, RawReader
from .image_utils import _extract_timepoint_from_filename
from .measurement_pipeline import process_timepoint

# GPU semaphore to control concurrent GPU access from multiple threads
# Using a Semaphore(2) allows 2 concurrent GPU users while preventing OOM
# This provides better parallelism than a single Lock while still controlling memory
_gpu_semaphore = threading.BoundedSemaphore(2)

# CellProfiler measurement integration
try:
    from .cp_measure_wrapper import (
        CPMeasureConfig,
        check_cp_measure_available,
        convert_cp_results_to_dataframe,
        run_cp_measurements,
    )

    _HAS_CP_WRAPPER = True
except ImportError:
    _HAS_CP_WRAPPER = False

# Optional psutil for RAM detection
try:
    import psutil

    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False


# Supported GPU metrics (imported from gpu_measurements)
_GPU_METRIC_KEYS = {"voxels", "int_mean", "int_std", "min", "max", "centroid", "bbox"}


def _sanitize_metric_list(stored_value: str, valid_options: set[str], fallback: str) -> str:
    """
    Sanitize a comma-separated metric list, filtering to valid options only.

    Handles corrupted values like accidentally stringified lists (e.g., "['voxels', 'int_mean']")
    and values with extraneous quotes/brackets.

    Parameters
    ----------
    stored_value : str
        The raw stored value (potentially corrupted)
    valid_options : set[str]
        Set of valid metric names
    fallback : str
        Default comma-separated string to use if no valid metrics found

    Returns
    -------
    str
        Clean comma-separated string of valid metrics
    """
    if not stored_value:
        return fallback

    # Handle stringified list format like "['voxels', 'int_mean']"
    if stored_value.startswith("[") and stored_value.endswith("]"):
        import ast

        try:
            parsed = ast.literal_eval(stored_value)
            if isinstance(parsed, list):
                stored_value = ",".join(str(v) for v in parsed)
        except (ValueError, SyntaxError):
            stored_value = fallback

    # Split by comma and clean up each value (remove quotes, brackets, whitespace)
    values = []
    for v in stored_value.split(","):
        # Strip whitespace and common quote/bracket characters
        clean = v.strip().strip("'\"[]")
        if clean:
            values.append(clean)

    # Filter to only valid options
    valid_values = [v for v in values if v in valid_options]

    # If nothing valid, use fallback
    if not valid_values:
        valid_values = [v.strip() for v in fallback.split(",") if v.strip() in valid_options]

    return ",".join(valid_values)


def estimate_tp_bytes(raw_args: tuple, mask_args: tuple, t_probe: int, probe_channel: int) -> int:
    """
    Estimate memory footprint (bytes) for a single timepoint.

    Loads one timepoint's mask and raw image to determine typical memory usage.
    Used for calculating memory-aware in-flight task limits.

    Parameters
    ----------
    raw_args : tuple
        Arguments for RawReader constructor: (raw, raw_pattern, norm, p_low, p_high)
    mask_args : tuple
        Arguments for MaskReader constructor: (masks, mask_pattern)
    t_probe : int
        Timepoint index to probe (typically t_start)
    probe_channel : int
        Channel index to probe (typically channels[0])

    Returns
    -------
    int
        Estimated bytes per timepoint (minimum 1)
        Sum of raw image and mask array sizes

    Notes
    -----
    Original: lines 527-534

    Uses ThreadPoolExecutor to load mask and image in parallel.
    Returns sum of nbytes for both arrays.

    Examples
    --------
    >>> raw_args = ("/data/raw", "T{t:03d}.tif", "none", 1.0, 99.0)
    >>> mask_args = ("/data/masks", "mask_T{t:03d}.tif")
    >>> bytes_tp = estimate_tp_bytes(raw_args, mask_args, 0, 0)
    >>> print(f"Estimated: {bytes_tp / 1e6:.1f} MB")
    """
    raw_reader = RawReader(*raw_args)
    mask_reader = MaskReader(*mask_args)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fi = pool.submit(raw_reader.get_channel, t_probe, probe_channel)
        fm = pool.submit(mask_reader.get, t_probe)
        img = fi.result()
        msk = fm.result()

    bytes_tp = int(img.nbytes + msk.nbytes)
    return max(bytes_tp, 1)


def parse_channels(arg: str) -> list[int]:
    """
    Parse channel specification string into list of channel indices.

    Supports individual channels, ranges, and comma-separated combinations.
    Removes duplicates while preserving order.

    Parameters
    ----------
    arg : str
        Channel specification, e.g.:
        - "0" → [0]
        - "0,1,3" → [0, 1, 3]
        - "0-2,5" → [0, 1, 2, 5]
        - "2-0" → [0, 1, 2] (order normalized)

    Returns
    -------
    list of int
        Channel indices with duplicates removed, order preserved

    Notes
    -----
    Original: lines 537-549

    Range syntax: "a-b" includes both endpoints and handles reversed ranges.
    Empty or whitespace-only parts are ignored.

    Examples
    --------
    >>> parse_channels("0,1,3")
    [0, 1, 3]
    >>> parse_channels("0-2")
    [0, 1, 2]
    >>> parse_channels("2-0,1")  # Duplicate removed
    [0, 1, 2]
    """
    out, seen = [], set()

    for part in str(arg).split(","):
        s = part.strip()
        if not s:
            continue

        if "-" in s:
            # Range: "a-b"
            a, b = s.split("-", 1)
            a, b = int(a), int(b)
            for x in range(min(a, b), max(a, b) + 1):
                if x not in seen:
                    out.append(x)
                    seen.add(x)
        else:
            # Single channel
            x = int(s)
            if x not in seen:
                out.append(x)
                seen.add(x)

    return out


def parse_gpu_metrics(arg: str) -> list[str]:
    """
    Parse and validate GPU metrics specification string.

    Parameters
    ----------
    arg : str
        Comma-separated metric names, e.g., "voxels,int_mean,centroid"
        Empty string or whitespace → defaults to "voxels,int_mean"

    Returns
    -------
    list of str
        Validated metric names

    Raises
    ------
    SystemExit
        If any metric is not in allowed set

    Notes
    -----
    Original: lines 552-559

    Allowed metrics: voxels, int_mean, int_std, min, max, centroid, bbox

    Examples
    --------
    >>> parse_gpu_metrics("voxels,int_mean")
    ['voxels', 'int_mean']
    >>> parse_gpu_metrics("")
    ['voxels', 'int_mean']
    >>> parse_gpu_metrics("invalid")  # Raises SystemExit
    """
    raw = [s.strip() for s in str(arg).split(",") if s.strip()]

    if not raw:
        return ["voxels", "int_mean"]

    for m in raw:
        if m not in _GPU_METRIC_KEYS:
            raise SystemExit(f"Unknown GPU metric '{m}'. Allowed: {_GPU_METRIC_KEYS}")

    return raw


def run_feature_extraction(args) -> None:
    """
    Run parallel feature extraction across multiple timepoints with streaming output.

    This is the main batch processing function. It orchestrates:
    1. Parsing and validating arguments
    2. Probing memory footprint
    3. Setting up memory-aware in-flight limits
    4. Creating process pool and GPU semaphore
    5. Submitting timepoints for parallel processing
    6. Collecting results in timepoint order
    7. Streaming results to CSV with voxel→µm³ conversion

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments with attributes:

        Input/Output:
        - raw : str, path to raw images (file or directory)
        - raw_pattern : str or None, filename pattern for directory
        - masks : str, directory of mask files
        - mask_pattern : str, mask filename pattern
        - channels : str, channel specification (parsed by parse_channels)
        - out : str, output CSV path
        - append : bool, append to existing CSV

        Timepoint Range:
        - t_start : int, first timepoint (inclusive)
        - t_stop : int or None, last timepoint (inclusive)

        Normalization:
        - norm : str, 'none', 'minmax', or 'percentile'
        - p_low : float, low percentile for 'percentile' mode
        - p_high : float, high percentile for 'percentile' mode

        GPU Settings:
        - gpu : str, 'auto' or 'off'
        - require_gpu : bool, exit if GPU unavailable
        - gpu_metrics : str, comma-separated metric names
        - gpu_slots : int, max concurrent GPU users
        - free_gpu_between_tp : bool, free GPU memory between timepoints

        Parallelism:
        - workers : int, process pool size
        - channels_threads : int, threads per process for channel loading
        - prefetch : int or None, max in-flight tasks

        Memory:
        - mem_budget_gb : float or None, RAM budget in GB

        Physical Calibration:
        - voxel_xy_um : float, XY pixel size in micrometers
        - voxel_z_um : float, Z step size in micrometers

    Returns
    -------
    None
        Writes results to args.out, prints info to stderr

    Notes
    -----
    Original: lines 562-706 (extracted from main())

    Algorithm:
    1. Parse channels and GPU metrics
    2. Check GPU availability
    3. Probe first timepoint to estimate memory
    4. Calculate in-flight cap from RAM budget or defaults
    5. Open output file (append or overwrite)
    6. Create GPU semaphore (if gpu_slots > 0)
    7. Create process pool with spawn context (Windows-safe)
    8. Submit initial batch of timepoints
    9. As each completes:
       - Convert voxels → µm³
       - Round numeric columns
       - Buffer until ready to write in order
       - Write to CSV with proper sorting
       - Submit next timepoint if available
    10. Close progress bar and file

    Memory Management:
    - Probes first timepoint to estimate typical memory usage
    - Calculates max in-flight based on available RAM
    - Limits to min(RAM limit, user prefetch, 4*workers)
    - Default budget: 40% of available RAM if psutil available, else 8 GB

    GPU Concurrency:
    - BoundedSemaphore limits concurrent GPU users
    - Independent from CPU worker pool size
    - Prevents GPU OOM from too many simultaneous loads

    CSV Output:
    - Streams results with minimal buffering
    - Maintains global timepoint ordering
    - Converts voxels to µm³ based on physical calibration
    - Rounds volume and mean intensity to 3 decimals
    - Sorts within each timepoint by object_id

    Progress:
    - tqdm progress bar shows completed timepoints
    - Total known if t_stop < 10^9, otherwise unknown

    Examples
    --------
    See original script lines 2-80 for full CLI examples.
    """
    # Parse channel specification
    channels = parse_channels(args.channels)
    if not channels:
        raise SystemExit("No channels parsed from --channels")

    # Parse and validate GPU metrics
    gpu_metrics = parse_gpu_metrics(args.gpu_metrics)

    # Check GPU availability
    import importlib.util

    _CUPY_AVAILABLE = importlib.util.find_spec("cupy") is not None
    gpu = _CUPY_AVAILABLE if args.gpu == "auto" else False

    if args.require_gpu and not gpu:
        raise SystemExit("GPU requested but CuPy is not available. Install a CUDA-enabled CuPy build.")

    # Prepare reader arguments
    raw_args = (args.raw, args.raw_pattern, args.norm, args.p_low, args.p_high)
    mask_args = (args.masks, args.mask_pattern)

    # Determine timepoints to process FIRST (before probing)
    # For glob patterns without {t}, extract actual timepoints from filenames
    explicit_timepoints: list[int] | None = None
    t_probe = args.t_start  # Default probe timepoint
    matches: list[str] = []  # Initialize for later use

    # ALWAYS try to detect actual timepoints from glob for proper t_probe
    # (even if t_stop is set, we need to know which timepoints actually exist)
    if "{t" not in args.mask_pattern:
        # Glob fallback - extract actual timepoints from filenames
        # Use recursive=True to handle ** patterns for files in subdirectories
        matches = sorted(glob.glob(os.path.join(args.masks, args.mask_pattern), recursive=True))
        if matches:
            # Try to extract timepoints from filenames
            extracted_timepoints = []
            for filepath in matches:
                filename = os.path.basename(filepath)
                tp = _extract_timepoint_from_filename(filename)
                if tp is not None:
                    extracted_timepoints.append(tp)

            if extracted_timepoints:
                # Use extracted timepoints
                extracted_timepoints = sorted(set(extracted_timepoints))
                original_count = len(extracted_timepoints)

                # Filter by t_start and t_stop range
                if args.t_stop is not None:
                    # Both t_start and t_stop specified - filter by full range
                    explicit_timepoints = [tp for tp in extracted_timepoints if args.t_start <= tp <= args.t_stop]
                elif args.t_start > 0:
                    # Only t_start specified (filter from start)
                    explicit_timepoints = [tp for tp in extracted_timepoints if tp >= args.t_start]
                else:
                    # No range specified - use all detected timepoints
                    explicit_timepoints = extracted_timepoints

                # Log filtering if any timepoints were excluded
                if len(explicit_timepoints) < original_count:
                    t_range_str = f"t={args.t_start}-{args.t_stop if args.t_stop else 'end'}"
                    sys.stderr.write(
                        f"[info] Filtered timepoints by range ({t_range_str}): {original_count} -> {len(explicit_timepoints)}\n"
                    )

                # Use first detected timepoint for probing (critical fix!)
                t_probe = min(explicit_timepoints) if explicit_timepoints else args.t_start
                sys.stderr.write(
                    f"[info] Detected timepoints from filenames: {explicit_timepoints[:10]}{'...' if len(explicit_timepoints) > 10 else ''} "
                    f"(total: {len(explicit_timepoints)}, probe: t={t_probe})\n"
                )

    # Determine t_stop
    if args.t_stop is not None:
        t_stop = args.t_stop
    elif "{t" in args.mask_pattern:
        t_stop = 10**9  # Effectively unbounded for template patterns
    elif explicit_timepoints:
        t_stop = max(explicit_timepoints)
    elif "{t" not in args.mask_pattern and matches:
        # No timepoint patterns found, fall back to index-based
        t_stop = len(matches) - 1
    else:
        t_stop = args.t_start  # No files found

    # Open output file (newline='' avoids extra blank rows on Windows CSV)
    need_header = (not args.append) or (not os.path.exists(args.out))
    fout = open(args.out, "a" if args.append else "w", buffering=1, newline="")

    # Probe memory footprint using detected probe timepoint
    try:
        bytes_per_tp = estimate_tp_bytes(raw_args, mask_args, t_probe, channels[0])
    except Exception as e:
        sys.stderr.write(f"[warn] probe failed: {e}; inflight == workers\n")
        bytes_per_tp = None

    # Calculate in-flight cap
    if bytes_per_tp is None:
        inflight_cap = max(1, args.workers)
    else:
        if args.mem_budget_gb is not None:
            budget_bytes = int(args.mem_budget_gb * (1024**3))
        else:
            if _PSUTIL_AVAILABLE:
                budget_bytes = int(0.40 * psutil.virtual_memory().available)
            else:
                budget_bytes = int(8 * (1024**3))

        max_by_ram = max(1, budget_bytes // bytes_per_tp)
        user_prefetch = args.prefetch if args.prefetch is not None else 2 * max(1, args.workers)
        inflight_cap = max(1, min(max_by_ram, user_prefetch))

    # Cap to reasonable maximum
    inflight_cap = max(1, min(inflight_cap, max(1, args.workers) * 4))

    sys.stderr.write(f"[info] in-flight cap: {inflight_cap} (workers={args.workers}, channels={channels}, gpu={gpu})\n")
    sys.stderr.write(
        f"[info] metrics: {', '.join(['gpu_' + m if not m.startswith('gpu_') else m for m in gpu_metrics])}\n"
    )

    # Create GPU concurrency semaphore
    manager = mp.Manager()
    gpu_sema = manager.BoundedSemaphore(args.gpu_slots) if gpu and args.gpu_slots > 0 else None

    # Build list of timepoints to process
    if explicit_timepoints is not None:
        # Use explicitly detected timepoints from filenames
        timepoints_to_process = explicit_timepoints
    else:
        # Sequential range from t_start to t_stop (inclusive)
        if t_stop < 10**9:
            timepoints_to_process = list(range(args.t_start, t_stop + 1))
        else:
            timepoints_to_process = None  # Unbounded, will iterate until FileNotFoundError

    # Skip-if-exists: filter out timepoints that already have features
    skip_timepoints = getattr(args, "skip_timepoints", set())
    if skip_timepoints and timepoints_to_process is not None:
        original_count = len(timepoints_to_process)
        timepoints_to_process = [tp for tp in timepoints_to_process if tp not in skip_timepoints]
        skipped_count = original_count - len(timepoints_to_process)
        if skipped_count > 0:
            sys.stderr.write(
                f"[SKIP] Pre-filtered {skipped_count}/{original_count} timepoints (features already exist)\n"
            )
        if not timepoints_to_process:
            sys.stderr.write("[COMPLETE] All timepoints already processed - nothing to do\n")
            return

    # Progress bar setup
    total = len(timepoints_to_process) if timepoints_to_process is not None else None
    pbar = tqdm(total=total, desc="Timepoints", unit="tp", smoothing=0.1)

    # Index into timepoints_to_process (or sequential counter for unbounded)
    next_idx = 0
    next_t = timepoints_to_process[0] if timepoints_to_process else args.t_start

    # Process pool with spawn context (Windows-safe)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        pending = set()

        # Get mask_type for column naming (before submit function is defined)
        mask_type_param = getattr(args, "mask_type", "nuclei")

        def submit(tp: int):
            """Submit a timepoint for processing."""
            return pool.submit(
                process_timepoint,
                tp,
                raw_args,
                mask_args,
                channels,
                gpu_metrics,
                gpu,
                args.channels_threads,
                gpu_sema,
                args.free_gpu_between_tp,
                mask_type_param,  # Compartment type for column naming
            )

        def get_next_timepoint():
            """Get the next timepoint to process, or None if done."""
            nonlocal next_idx, next_t
            if timepoints_to_process is not None:
                if next_idx < len(timepoints_to_process):
                    tp = timepoints_to_process[next_idx]
                    next_idx += 1
                    return tp
                return None
            else:
                # Unbounded: sequential iteration
                if next_t <= t_stop:
                    tp = next_t
                    next_t += 1
                    return tp
                return None

        # Submit initial batch
        while len(pending) < inflight_cap:
            tp = get_next_timepoint()
            if tp is None:
                break
            pending.add(submit(tp))

        # Buffer to enforce global sort by timepoint
        pending_by_tp: dict[int, pd.DataFrame] = {}
        # Track which timepoint to write next (index into timepoints_to_process or sequential)
        write_idx = 0
        next_write_tp = timepoints_to_process[0] if timepoints_to_process else args.t_start

        # Physical voxel volume conversion factor
        voxel_um3 = float(args.voxel_xy_um) * float(args.voxel_xy_um) * float(args.voxel_z_um)

        # Get optional scene_id, input_source, and mask_type for column naming
        scene_id = getattr(args, "scene_id", None)
        input_source = getattr(args, "input_source", None)
        getattr(args, "mask_type", "nuclei")  # Default to nuclei
        # Clean up input_source for column suffix (e.g., "FixedOffsetCorrected" -> "_FixedOffsetCorrected")
        source_suffix = f"_{input_source}" if input_source else ""

        # Get project root for stop flag checking
        project_root = getattr(args, "project_root", None)

        # Process completed tasks
        while pending:
            # Check for stop request at the start of each iteration
            if is_stop_requested(project_root):
                sys.stderr.write("\n[STOP] Stop requested by user. Cancelling pending tasks...\n")
                # Cancel any pending futures
                for fut in pending:
                    fut.cancel()
                raise StopProcessing("Processing stopped by user request")

            done, pending = wait(pending, return_when=FIRST_COMPLETED)

            for fut in done:
                df = fut.result()
                pbar.update(1)

                if df is None:
                    continue

                # Add scene_id column if provided
                if scene_id:
                    df.insert(0, "scene_id", scene_id)

                # Convert voxels → µm³ and drop voxels columns
                # Include source suffix in column name
                voxel_cols = [c for c in df.columns if c.startswith("gpu_voxels_C")]
                for c in voxel_cols:
                    ch_suffix = c.split("_C", 1)[1]
                    new_col = f"gpu_volume_um3_C{ch_suffix}{source_suffix}"
                    df[new_col] = df[c].astype(np.float64) * voxel_um3
                    df.drop(columns=[c], inplace=True)

                # Rename other gpu_* columns to include source suffix
                if source_suffix:
                    rename_map = {}
                    for c in df.columns:
                        if c.startswith("gpu_") and "_C" in c and not c.endswith(source_suffix):
                            rename_map[c] = f"{c}{source_suffix}"
                    if rename_map:
                        df.rename(columns=rename_map, inplace=True)

                # Round numeric columns to 3 decimals for requested keys
                round_cols = [c for c in df.columns if "gpu_volume_um3_C" in c or "gpu_int_mean_C" in c]
                for c in round_cols:
                    df[c] = pd.to_numeric(df[c], errors="coerce").round(3)

                # Ensure integer object_id for stable sort
                if df["object_id"].dtype != np.int64 and df["object_id"].dtype != np.int32:
                    df["object_id"] = (
                        pd.to_numeric(df["object_id"], errors="coerce").astype("Int64").astype("float").astype(np.int64)
                    )

                # Sort within the timepoint by object_id
                sort_cols = ["scene_id", "timepoint", "object_id"] if scene_id else ["timepoint", "object_id"]
                df.sort_values(by=sort_cols, inplace=True)

                tp = int(df["timepoint"].iloc[0])
                pending_by_tp[tp] = df

            # Write any ready timepoints in order
            while next_write_tp in pending_by_tp:
                dfw = pending_by_tp.pop(next_write_tp)
                dfw.to_csv(fout, index=False, header=need_header, lineterminator="\n")
                need_header = False
                # Advance to next timepoint in sequence
                write_idx += 1
                if timepoints_to_process is not None and write_idx < len(timepoints_to_process):
                    next_write_tp = timepoints_to_process[write_idx]
                else:
                    next_write_tp += 1

            # Submit next timepoints as capacity allows (if not stopping)
            if not is_stop_requested(project_root):
                while len(pending) < inflight_cap:
                    tp = get_next_timepoint()
                    if tp is None:
                        break
                    pending.add(submit(tp))

        # Flush any remaining buffered (should be none, but just in case)
        for tp in sorted(pending_by_tp.keys()):
            dfw = pending_by_tp[tp]
            dfw.to_csv(fout, index=False, header=need_header, lineterminator="\n")
            need_header = False

    # Cleanup
    pbar.close()
    fout.flush()
    fout.close()
    sys.stderr.write(f"[info] Done. Wrote: {args.out}\n")


# ==================== NEW API BRIDGE ====================


class _FeatureArgs:
    """Namespace-like class to bridge typed request to argparse args."""

    pass


def _detect_scenes(masks_dir: Path, raw_dir: Path) -> list[str]:
    """
    Detect scene subdirectories that exist in both masks and raw directories.

    Returns list of scene names (subdirectory names) that have content in both locations.
    """
    from pathlib import Path

    masks_dir = Path(masks_dir)
    raw_dir = Path(raw_dir)

    # Check if directories exist
    if not masks_dir.exists():
        sys.stderr.write(f"[warn] Masks directory does not exist: {masks_dir}\n")
        return []
    if not raw_dir.exists():
        sys.stderr.write(f"[warn] Raw directory does not exist: {raw_dir}\n")
        return []

    # Find scene subdirectories in masks_dir
    mask_scenes = set()
    mask_subdirs = [d for d in masks_dir.iterdir() if d.is_dir()]
    sys.stderr.write(f"[debug] Mask subdirs in {masks_dir}: {[d.name for d in mask_subdirs]}\n")

    for subdir in mask_subdirs:
        # Check if it has mask files (cp_masks pattern)
        mask_files = (
            list(subdir.glob("*_cp_masks*.tif")) or list(subdir.glob("*_masks*.tif")) or list(subdir.glob("*.tif"))
        )
        if mask_files:
            mask_scenes.add(subdir.name)
            sys.stderr.write(f"[debug] Found {len(mask_files)} mask files in {subdir.name}\n")

    # Find scene subdirectories in raw_dir
    raw_scenes = set()
    raw_subdirs = [d for d in raw_dir.iterdir() if d.is_dir()]
    sys.stderr.write(f"[debug] Raw subdirs in {raw_dir}: {[d.name for d in raw_subdirs]}\n")

    for subdir in raw_subdirs:
        # Check if it has raw files
        raw_files = list(subdir.glob("*.tif"))
        if raw_files:
            raw_scenes.add(subdir.name)
            sys.stderr.write(f"[debug] Found {len(raw_files)} raw files in {subdir.name}\n")

    sys.stderr.write(f"[debug] Mask scenes: {mask_scenes}, Raw scenes: {raw_scenes}\n")

    # Return scenes that exist in both (sorted for consistent ordering)
    common_scenes = sorted(mask_scenes & raw_scenes)

    # If no common scenes found, check if files are directly in root (no scene subdirs)
    if not common_scenes:
        sys.stderr.write("[debug] No common scenes, checking root directories for files...\n")
        # Check for files directly in the directories
        mask_root_files = (
            list(masks_dir.glob("*_cp_masks*.tif"))
            or list(masks_dir.glob("*_masks*.tif"))
            or list(masks_dir.glob("*.tif"))
        )
        raw_root_files = list(raw_dir.glob("*.tif"))
        sys.stderr.write(f"[debug] Root mask files: {len(mask_root_files)}, Root raw files: {len(raw_root_files)}\n")

        if mask_root_files and raw_root_files:
            return [""]  # Empty string means no scene subdirectory

    return common_scenes


def _process_single_timepoint_cp(args_tuple):
    """Process a single timepoint for CP measurements (for parallel execution)."""
    import re

    import tifffile

    mask_file, scene_raw_dir, channel_idx, channel_name, cp_config, scene_id = args_tuple

    try:
        # Extract timepoint from filename
        t = _extract_timepoint_from_filename(mask_file.name)
        if t is None:
            match = re.search(r"T(\d+)", mask_file.stem)
            t = int(match.group(1)) if match else 0

        # Load mask
        mask = tifffile.imread(str(mask_file))
        while mask.ndim > 3 and mask.shape[0] == 1:
            mask = mask[0]
        if mask.ndim == 2:
            mask = mask[np.newaxis, :, :]

        # Find and load corresponding raw image for the correct channel
        # Try patterns in order of specificity:
        # 1. Channel INDEX patterns with both orderings (C before T, T before C)
        # 2. Channel NAME patterns
        # 3. General patterns (fallback - NOT recommended as may get wrong channel)
        raw_patterns = []

        # Add channel INDEX patterns - try both orderings (C_T and T_C)
        # Format: *_C1_T0001* (channel before timepoint - most common)
        raw_patterns.extend(
            [
                f"*C{channel_idx}_T{t:04d}*.tif",
                f"*C{channel_idx}_T{t:03d}*.tif",
                f"*C{channel_idx}_T{t:02d}*.tif",
                f"*C{channel_idx}*T{t:04d}*.tif",
                f"*C{channel_idx}*T{t:03d}*.tif",
            ]
        )
        # Format: *_T0001_C1* (timepoint before channel)
        raw_patterns.extend(
            [
                f"*T{t:04d}*C{channel_idx}*.tif",
                f"*T{t:03d}*C{channel_idx}*.tif",
                f"*T{t:02d}*C{channel_idx}*.tif",
            ]
        )

        # Add channel NAME patterns (e.g., *mEGFP*T001*)
        if channel_name:
            raw_patterns.extend(
                [
                    f"*{channel_name}*T{t:04d}*.tif",
                    f"*{channel_name}*T{t:03d}*.tif",
                    f"*T{t:04d}*{channel_name}*.tif",
                    f"*T{t:03d}*{channel_name}*.tif",
                ]
            )

        # General patterns as LAST resort (may get wrong channel!)
        # Only use if no channel-specific files found
        raw_patterns.extend(
            [
                f"*T{t:04d}*.tif",
                f"*T{t:03d}*.tif",
                f"*T{t:02d}*.tif",
            ]
        )

        raw_file = None
        is_channel_specific = False
        # Count: 5 (C_T patterns) + 3 (T_C patterns) + 4 (name patterns if provided) = 8 or 12
        n_channel_patterns = 8 + (4 if channel_name else 0)

        for i, pattern in enumerate(raw_patterns):
            matches = list(scene_raw_dir.glob(pattern))
            if matches:
                raw_file = matches[0]
                is_channel_specific = i < n_channel_patterns
                break

        if raw_file is None:
            return None

        # Debug: show which file was matched
        import sys

        sys.stderr.write(f"[debug] CP loading raw: {raw_file.name} (channel_specific={is_channel_specific})\n")

        image = tifffile.imread(str(raw_file))
        while image.ndim > 3 and image.shape[0] == 1:
            image = image[0]

        # Select correct channel from multi-channel TIFF
        if not is_channel_specific and image.ndim == 4:
            if image.shape[0] > channel_idx:
                image = image[channel_idx]
            elif image.shape[1] > channel_idx:
                image = image[:, channel_idx, :, :]
            else:
                return None
        elif not is_channel_specific and image.ndim == 3:
            if image.shape[0] <= 10 and image.shape[0] > channel_idx:
                image = image[channel_idx]
                image = image[np.newaxis, :, :]

        if image.ndim == 2:
            image = image[np.newaxis, :, :]

        # Run CP measurements (GPU-accelerated internally)
        # Use GPU semaphore to control concurrent GPU access from multiple threads
        # Semaphore(2) allows 2 concurrent GPU users for better parallelism
        with _gpu_semaphore:
            cp_results = run_cp_measurements(
                mask=mask,
                image=image,
                config=cp_config,
                second_image=None,
                second_mask=None,
            )

            # Free GPU memory after measurement completes
            try:
                import cupy as cp_module

                mempool = cp_module.get_default_memory_pool()
                pinned_mempool = cp_module.get_default_pinned_memory_pool()
                mempool.free_all_blocks()
                pinned_mempool.free_all_blocks()
            except (ImportError, Exception):
                pass

        # Convert to dataframe (CPU operation, no lock needed)
        cp_df = convert_cp_results_to_dataframe(
            cp_results,
            mask,
            timepoint=t,
            channel=channel_idx,
            mask_type="nuclei",
            scene_id=scene_id,
        )

        return cp_df if len(cp_df) > 0 else None

    except Exception as e:
        import logging

        logging.getLogger(__name__).warning(f"CellProfiler measurement failed: {e}")
        return None


def _run_cp_for_scene(
    scene_masks_dir: Path,
    scene_raw_dir: Path,
    output_file: Path,
    cp_config: CPMeasureConfig,
    scene_id: str,
    channel_idx: int = 0,
    channel_name: str | None = None,
    t_start: int | None = None,
    t_stop: int | None = None,
) -> None:
    """
    Run CellProfiler measurements for a single scene and merge with GPU features.

    Uses parallel processing for faster execution.

    Parameters
    ----------
    t_start : int, optional
        First timepoint to process (inclusive). If None, process from first available.
    t_stop : int, optional
        Last timepoint to process (inclusive). If None, process to last available.
    """
    if not _HAS_CP_WRAPPER:
        sys.stderr.write("[warn] CP wrapper not available, skipping CP measurements\n")
        return

    # Find mask files - filter by channel to avoid double-counting
    # Try channel-specific patterns first, then fall back to generic
    mask_files = sorted(
        list(scene_masks_dir.glob(f"*_C{channel_idx}_*_cp_masks*.tif"))
        or list(scene_masks_dir.glob(f"*_C{channel_idx}_*_masks*.tif"))
        or list(scene_masks_dir.glob(f"*C{channel_idx}*_cp_masks*.tif"))
        or list(scene_masks_dir.glob(f"*C{channel_idx}*_masks*.tif"))
        or
        # Fallback: if no channel-specific masks, use all (single-channel data)
        list(scene_masks_dir.glob("*_cp_masks*.tif"))
        or list(scene_masks_dir.glob("*_masks*.tif"))
        or list(scene_masks_dir.glob("*.tif"))
    )

    if not mask_files:
        sys.stderr.write(f"[warn] No mask files found in {scene_masks_dir}\n")
        return

    # Filter by timepoint range if specified
    if t_start is not None or t_stop is not None:
        filtered_files = []
        for mask_file in mask_files:
            tp = _extract_timepoint_from_filename(mask_file.name)
            if tp is not None:
                if t_start is not None and tp < t_start:
                    continue
                if t_stop is not None and tp > t_stop:
                    continue
            filtered_files.append(mask_file)
        mask_files = filtered_files

    if not mask_files:
        sys.stderr.write(f"[warn] No mask files in timepoint range [{t_start}, {t_stop}]\n")
        return

    channel_info = f"C{channel_idx}" + (f" ({channel_name})" if channel_name else "")
    time_info = f" (t={t_start}-{t_stop})" if t_start is not None or t_stop is not None else ""
    sys.stderr.write(
        f"[info] Running CellProfiler measurements for {len(mask_files)} timepoints{time_info}, channel {channel_info} (parallel)...\n"
    )

    # Prepare arguments for parallel processing
    args_list = [(mask_file, scene_raw_dir, channel_idx, channel_name, cp_config, scene_id) for mask_file in mask_files]

    # Process in parallel using ThreadPoolExecutor
    # Use threads (not processes) since GPU work is the bottleneck
    # Use 4 workers: 2 can do GPU work (controlled by semaphore), 2 can do I/O prefetching
    n_workers = min(4, len(mask_files))
    all_cp_results = []

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = list(
            tqdm(
                executor.map(_process_single_timepoint_cp, args_list),
                total=len(args_list),
                desc="CP measurements",
                file=sys.stderr,
            )
        )
        all_cp_results = [f for f in futures if f is not None]

    if not all_cp_results:
        sys.stderr.write("[warn] No CP measurements computed\n")
        return

    # Concatenate all CP results
    cp_df = pd.concat(all_cp_results, ignore_index=True)
    sys.stderr.write(f"[info] Computed {len(cp_df)} CP measurements\n")

    # Merge with GPU features
    if output_file.exists():
        try:
            full_df = pd.read_csv(output_file)

            # Determine merge keys
            merge_keys = ["timepoint", "object_id"]
            has_scene_id = "scene_id" in full_df.columns and "scene_id" in cp_df.columns
            if has_scene_id:
                merge_keys = ["scene_id", "timepoint", "object_id"]

            # Ensure consistent dtypes
            for key in merge_keys:
                if key in full_df.columns:
                    full_df[key] = full_df[key].astype(str)
                if key in cp_df.columns:
                    cp_df[key] = cp_df[key].astype(str)

            # CRITICAL: Only update CP columns for THIS scene, preserve other scenes' CP data
            if has_scene_id:
                # Split: current scene vs other scenes
                current_scene_mask = full_df["scene_id"] == scene_id
                current_scene_df = full_df[current_scene_mask].copy()
                other_scenes_df = full_df[~current_scene_mask].copy()

                # Drop cp_ columns only from current scene (allow re-run)
                existing_cp_cols = [c for c in current_scene_df.columns if c.startswith("cp_")]
                if existing_cp_cols:
                    current_scene_df = current_scene_df.drop(columns=existing_cp_cols)

                # Merge CP features into current scene only
                current_scene_df = current_scene_df.merge(cp_df, on=merge_keys, how="left")

                # Recombine with other scenes
                # Ensure both have same columns (add missing cp_ columns as NaN)
                all_cp_cols = {c for c in current_scene_df.columns if c.startswith("cp_")}
                all_cp_cols.update(c for c in other_scenes_df.columns if c.startswith("cp_"))
                for col in all_cp_cols:
                    if col not in current_scene_df.columns:
                        current_scene_df[col] = np.nan
                    if col not in other_scenes_df.columns:
                        other_scenes_df[col] = np.nan

                merged_df = pd.concat([current_scene_df, other_scenes_df], ignore_index=True)
            else:
                # No scene_id - simple merge
                existing_cp_cols = [c for c in full_df.columns if c.startswith("cp_")]
                if existing_cp_cols:
                    full_df = full_df.drop(columns=existing_cp_cols)
                merged_df = full_df.merge(cp_df, on=merge_keys, how="left")

            merged_df = merged_df.sort_values(merge_keys).reset_index(drop=True)

            # Save back
            merged_df.to_csv(output_file, index=False)
            sys.stderr.write(f"[info] Merged CP measurements for {scene_id} into {output_file}\n")

        except Exception as e:
            # Save CP results separately on merge failure
            cp_output = output_file.parent / f"cp_features_{scene_id}.csv"
            cp_df.to_csv(cp_output, index=False)
            sys.stderr.write(f"[warn] Merge failed ({e}), saved CP results to {cp_output}\n")
    else:
        # No GPU features file, save CP results separately
        cp_output = output_file.parent / f"cp_features_{scene_id}.csv"
        cp_df.to_csv(cp_output, index=False)
        sys.stderr.write(f"[info] Saved CP measurements to {cp_output}\n")


def run_feature_extraction_pipeline(
    masks_dir: Path,
    raw_dir: Path,
    output_dir: Path,
    channels: list[str],
    measurements: list[str] | None = None,
    use_gpu: bool = True,
    batch_size: int = 32,
    progress_callback=None,
    params: dict | None = None,
) -> dict:
    """
    Bridge function for the new typed API.

    This function adapts the existing run_feature_extraction function to work
    with the new bfs2.api interface. Processes each scene subdirectory separately
    and includes scene_id in the output.

    Parameters
    ----------
    masks_dir : Path
        Directory containing segmentation masks
    raw_dir : Path
        Directory containing raw/preprocessed images
    output_dir : Path
        Output directory for features
    channels : list[str]
        List of channel names to extract features from
    measurements : list[str], optional
        List of measurements to compute (intensity, shape, texture)
    use_gpu : bool
        Use GPU acceleration
    batch_size : int
        Batch size for processing
    progress_callback : callable, optional
        Progress callback(current, total, message)
    params : dict, optional
        Additional parameters for feature extraction configuration

    Returns
    -------
    dict
        Result dictionary with:
        - num_objects: int
        - num_features: int
        - feature_names: list[str]
        - output_path: Path
    """
    # Initialize params dict if not provided
    if params is None:
        params = {}
    import os
    from pathlib import Path

    # Convert to Path objects
    masks_dir = Path(masks_dir)
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Detect scenes (subdirectories) to process
    scenes = _detect_scenes(masks_dir, raw_dir)
    if not scenes:
        sys.stderr.write(f"[warn] No scenes found in {masks_dir} and {raw_dir}\n")
        return {
            "num_objects": 0,
            "num_features": 0,
            "feature_names": [],
            "output_path": output_dir / "features.csv",
        }

    sys.stderr.write(f"[info] Detected {len(scenes)} scene(s): {scenes}\n")

    # Check for shape and percentile metrics - these require CellProfiler
    shape_basic = params.get("shape_basic", "") or params.get("feat_shape_basic", "")
    shape_advanced = params.get("shape_advanced", "") or params.get("feat_shape_advanced", "")
    percentiles = params.get("percentiles", "") or params.get("feat_percentiles", "")
    # Sanitize position_metrics to handle corrupted values
    _position_metric_keys = {"centroid", "bbox"}
    position_metrics_raw = params.get("position_metrics", "") or params.get("feat_position_metrics", "centroid,bbox")
    position_metrics = _sanitize_metric_list(position_metrics_raw, _position_metric_keys, "centroid,bbox")

    # Auto-enable CP sizeshape if shape metrics requested
    needs_cp_sizeshape = bool(shape_basic) or bool(shape_advanced)
    # Auto-enable CP intensity if percentiles requested (CP provides quartiles)
    needs_cp_intensity = bool(percentiles)

    # Check for CellProfiler measurements
    cp_enabled = params.get("cp_enabled", False) or needs_cp_sizeshape or needs_cp_intensity
    cp_config = None
    if cp_enabled:
        if _HAS_CP_WRAPPER and check_cp_measure_available():
            # Build CP config from params - check both enable checkboxes and legacy param names
            # The UI sets cp_enable_* (True/False), while legacy code used cp_* (feature lists)
            # Handle both boolean strings ("true"/"false") and actual booleans
            def is_enabled(val):
                if isinstance(val, bool):
                    return val
                if isinstance(val, str):
                    return val.lower() == "true"
                return bool(val)

            has_intensity = is_enabled(params.get("cp_enable_intensity", False)) or bool(
                params.get("cp_intensity", "") or params.get("feat_cp_intensity", "")
            )
            has_sizeshape = is_enabled(params.get("cp_enable_sizeshape", False)) or bool(
                params.get("cp_areashape", "") or params.get("feat_cp_areashape", "")
            )
            has_texture = is_enabled(params.get("cp_enable_texture", False)) or bool(
                params.get("cp_texture", "") or params.get("feat_cp_texture", "")
            )
            has_granularity = is_enabled(params.get("cp_enable_granularity", False))
            has_neighbors = is_enabled(params.get("cp_enable_neighbors", False)) or bool(
                params.get("cp_neighbors", "") or params.get("feat_cp_neighbors", "")
            )

            # Advanced shape measurements
            has_zernike = is_enabled(params.get("cp_enable_zernike", False))
            has_ferret = is_enabled(params.get("cp_enable_ferret", False))
            has_radial_distribution = is_enabled(params.get("cp_enable_radial_distribution", False))
            has_radial_zernikes = is_enabled(params.get("cp_enable_radial_zernikes", False))
            has_overlap = is_enabled(params.get("cp_enable_overlap", False))

            # Colocalization measurements
            has_pearson = is_enabled(params.get("cp_enable_pearson", False))
            has_manders = is_enabled(params.get("cp_enable_manders", False))
            has_costes = is_enabled(params.get("cp_enable_costes", False))
            has_rwc = is_enabled(params.get("cp_enable_rwc", False))

            cp_config = CPMeasureConfig(
                enable_intensity=has_intensity or needs_cp_intensity,
                enable_sizeshape=has_sizeshape or needs_cp_sizeshape,
                enable_texture=has_texture,
                enable_granularity=has_granularity,
                enable_zernike=has_zernike,
                enable_ferret=has_ferret,
                enable_radial_distribution=has_radial_distribution,
                enable_radial_zernikes=has_radial_zernikes,
                enable_neighbors=has_neighbors,
                enable_overlap=has_overlap,
                enable_pearson=has_pearson,
                enable_manders=has_manders,
                enable_costes=has_costes,
                enable_rwc=has_rwc,
                use_gpu=is_enabled(params.get("cp_use_gpu", True)),
                texture_scales=params.get("cp_texture_scales", "3"),
                texture_gray_levels=params.get("cp_texture_gray_levels", 256),
                granularity_subsample=params.get("cp_granularity_subsample", 0.25),
                granularity_image_sample=params.get("cp_granularity_image_sample", 0.25),
                granularity_element_size=params.get("cp_granularity_element_size", 10),
                granularity_spectrum_length=params.get("cp_granularity_spectrum_length", 16),
                sizeshape_advanced=bool(shape_advanced) or is_enabled(params.get("cp_sizeshape_advanced", True)),
                sizeshape_new_features=is_enabled(params.get("cp_sizeshape_new_features", True)),
                zernike_degree=params.get("cp_zernike_degree", 9),
                radial_scaled=is_enabled(params.get("cp_radial_scaled", True)),
                radial_bin_count=params.get("cp_radial_bin_count", 4),
                radial_max_radius=params.get("cp_radial_max_radius", 100),
                coloc_threshold=params.get("cp_coloc_threshold", 15),
            )
            sys.stderr.write(f"[info] CellProfiler measurements enabled: {cp_config.get_enabled_measurements()}\n")
            sys.stderr.write(
                f"[debug] CP config: intensity={cp_config.enable_intensity}, sizeshape={cp_config.enable_sizeshape}, texture={cp_config.enable_texture}, neighbors={cp_config.enable_neighbors}\n"
            )
            sys.stderr.write(
                f"[debug] has_texture={has_texture}, feat_cp_texture='{params.get('feat_cp_texture', '')}'\n"
            )
            if needs_cp_sizeshape:
                sys.stderr.write(f"[info] Shape metrics requested: basic={shape_basic}, advanced={shape_advanced}\n")
            if needs_cp_intensity:
                sys.stderr.write(f"[info] Percentile metrics requested: {percentiles}\n")
        else:
            sys.stderr.write(
                "[warn] CellProfiler measurements requested but cp_measure package not available. "
                "Install with: pip install cp_measure\n"
            )
            cp_enabled = False

    # Determine channel indices
    selected_channel_indices = params.get("selected_channel_indices", "")
    if selected_channel_indices:
        channel_str = selected_channel_indices
        sys.stderr.write(f"[info] Using selected channel indices: {channel_str}\n")
    elif channels:
        channel_str = ",".join(str(i) for i in range(len(channels)))
        sys.stderr.write(f"[info] Using channel indices from names: {channel_str}\n")
    else:
        channel_str = "0"
        sys.stderr.write(f"[info] Using default channel index: {channel_str}\n")

    # Output file path
    output_file = output_dir / "features.csv"
    first_scene = True
    total_objects = 0
    feature_names = []

    # Skip-if-exists: read existing (scene_id, timepoint) pairs from CSV
    skip_if_exists = str(params.get("feat_skip_if_exists", "False")).lower() in ("true", "1", "yes")
    existing_scene_timepoints: set[tuple[str, int]] = set()
    if skip_if_exists and output_file.exists():
        try:
            # Note: pd is already imported at module level, don't re-import locally
            existing_df = pd.read_csv(output_file, usecols=["scene_id", "timepoint"])
            existing_scene_timepoints = {
                (str(row["scene_id"]), int(row["timepoint"])) for _, row in existing_df.iterrows()
            }
            if existing_scene_timepoints:
                sys.stderr.write(
                    f"[info] Skip-if-exists: found {len(existing_scene_timepoints)} existing (scene, timepoint) combinations\n"
                )
            del existing_df  # Free memory
        except Exception as e:
            sys.stderr.write(f"[warn] Could not read existing features CSV for skip check: {e}\n")
            existing_scene_timepoints = set()

    # Process each scene
    for scene_idx, scene in enumerate(scenes):
        if scene:
            scene_masks_dir = masks_dir / scene
            scene_raw_dir = raw_dir / scene
            sys.stderr.write(f"\n[info] Processing scene {scene_idx + 1}/{len(scenes)}: {scene}\n")
        else:
            # No scene subdirectories - use root directories
            scene_masks_dir = masks_dir
            scene_raw_dir = raw_dir
            scene = "default"
            sys.stderr.write("\n[info] Processing single scene (no subdirectories)\n")

        # Build args namespace for this scene
        args = _FeatureArgs()

        # Input/Output for this scene (use non-recursive patterns since we're in scene dir)
        args.raw = str(scene_raw_dir)
        args.raw_pattern = "*.tif"
        args.masks = str(scene_masks_dir)
        # Use mask pattern from params (selected in UI), with fallback to generic pattern
        args.mask_pattern = params.get("mask_pattern_nuclei_seg", params.get("mask_pattern_nuclei", "*_cp_masks*.tif"))
        # Handle glob patterns that include channel wildcards
        if "*_C" in args.mask_pattern and "_*_cp_masks" in args.mask_pattern:
            # Pattern like "*_C1_*_cp_masks*.tif" - keep it as-is for channel-specific matching
            pass
        elif "*" not in args.mask_pattern:
            # If no wildcard, add one
            args.mask_pattern = f"*{args.mask_pattern}*"
        sys.stderr.write(f"[debug] Using mask pattern: {args.mask_pattern}\n")
        args.out = str(output_file)
        args.append = not first_scene  # Append after first scene

        # Set scene_id for output
        args.scene_id = scene

        # Channels
        args.channels = channel_str

        # Timepoint range (from params or defaults)
        # Check both feat_t_start/feat_t_stop (UI params) and start_timepoint/end_timepoint (legacy)
        args.t_start = int(params.get("feat_t_start", params.get("start_timepoint", 0)))
        t_stop_raw = params.get("feat_t_stop", params.get("end_timepoint", -1))
        if str(t_stop_raw).lower() in ("auto", "-1", "", "none"):
            args.t_stop = None  # Auto-detect
        else:
            args.t_stop = int(t_stop_raw)

        # Normalization - default to "none" to preserve raw intensity values
        args.norm = params.get("norm", "none")
        args.p_low = params.get("p_low", 1.0)
        args.p_high = params.get("p_high", 99.0)

        # GPU settings (from params or defaults)
        args.gpu = "auto" if use_gpu else "off"
        args.require_gpu = False

        # Build GPU metrics from basic_metrics + position_metrics (only if enabled)
        # Check both UI param names (feat_*) and direct param names
        gpu_basic_enabled = params.get("feat_gpu_basic_enabled", params.get("gpu_basic_enabled", True))
        if isinstance(gpu_basic_enabled, str):
            gpu_basic_enabled = gpu_basic_enabled.lower() == "true"

        if gpu_basic_enabled:
            basic_metrics = params.get(
                "feat_basic_metrics", params.get("basic_metrics", "voxels,int_mean,int_std,min,max")
            )
            # Sanitize basic_metrics - handle corrupted values (e.g., stringified lists)
            basic_metrics = _sanitize_metric_list(basic_metrics, _GPU_METRIC_KEYS, "voxels,int_mean,int_std")
            # Add position metrics (centroid, bbox) - these ARE supported by GPU
            all_gpu_metrics = {m.strip() for m in basic_metrics.split(",") if m.strip()}
            if position_metrics:
                for m in position_metrics.split(","):
                    m = m.strip()
                    if m in _GPU_METRIC_KEYS:
                        all_gpu_metrics.add(m)
            args.gpu_metrics = ",".join(sorted(all_gpu_metrics))
            sys.stderr.write(f"[info] GPU basic metrics enabled: {args.gpu_metrics}\n")
        else:
            args.gpu_metrics = ""
            sys.stderr.write("[info] GPU basic metrics disabled\n")

        # GPU settings - auto-detect sensible defaults
        args.gpu_slots = 2 if use_gpu else 0
        args.free_gpu_between_tp = True  # Always clear GPU cache between timepoints
        args.gpu_device = 0  # Always use first GPU (multi-GPU is rare)
        args.gpu_batch_size = 10000  # Fixed optimal batch size

        # Parallelism - auto-detect optimal based on CPU cores
        cpu_count = os.cpu_count() or 4
        args.workers = min(cpu_count, 8)  # I/O workers: up to 8
        args.channels_threads = min(cpu_count // 2, 4)  # Compute threads: half of cores, max 4
        args.prefetch = args.workers * 2  # Prefetch: 2x workers

        # Memory - auto-detect from system (None = auto)
        args.mem_budget_gb = None  # Let the system auto-detect available RAM

        # Physical calibration (from params or defaults)
        args.voxel_xy_um = params.get("voxel_xy_um", 0.65)
        args.voxel_z_um = params.get("voxel_z_um", 2.0)

        # Skip-if-exists: pass existing timepoints for this scene to filter
        if skip_if_exists and existing_scene_timepoints:
            # Extract timepoints that exist for this scene
            scene_key = scene if scene else "default"
            args.skip_timepoints = {tp for (s, tp) in existing_scene_timepoints if s == scene_key}
            if args.skip_timepoints:
                sys.stderr.write(
                    f"[info] Skip-if-exists: {len(args.skip_timepoints)} timepoints already processed for scene {scene_key}\n"
                )
        else:
            args.skip_timepoints = set()

        try:
            # Run feature extraction for this scene
            run_feature_extraction(args)
            first_scene = False  # After first scene, append to output file

            # Run CellProfiler measurements if enabled
            if cp_enabled and cp_config is not None and cp_config.any_enabled():
                # Get all channel indices to process
                channel_indices = [int(c.strip()) for c in channel_str.split(",") if c.strip()]

                # Get compartments (mask directories) to process
                compartments = params.get("compartments", ["nuclei"])
                if isinstance(compartments, str):
                    compartments = [c.strip() for c in compartments.split(",") if c.strip()]

                # Process ALL channels
                for channel_idx in channel_indices:
                    channel_name = channels[channel_idx] if channels and channel_idx < len(channels) else None

                    # Process ALL compartments/mask sources
                    for compartment in compartments:
                        # Determine mask directory for this compartment
                        # Compartment names like "_2d_stitched", "_tracked", "_cyto" are subdirs
                        if compartment.startswith("_"):
                            compartment_masks_dir = masks_dir.parent / compartment
                        else:
                            # Try common patterns
                            compartment_masks_dir = masks_dir.parent / f"_{compartment}"
                            if not compartment_masks_dir.exists():
                                compartment_masks_dir = masks_dir.parent / compartment
                            if not compartment_masks_dir.exists():
                                # Fall back to scene_masks_dir
                                compartment_masks_dir = scene_masks_dir

                        # Add scene subdirectory if applicable
                        if scene and scene != "default" and (compartment_masks_dir / scene).exists():
                            compartment_masks_dir = compartment_masks_dir / scene

                        if not compartment_masks_dir.exists():
                            sys.stderr.write(f"[warn] Compartment mask directory not found: {compartment_masks_dir}\n")
                            continue

                        sys.stderr.write(f"[info] Processing compartment '{compartment}' for channel C{channel_idx}\n")

                        _run_cp_for_scene(
                            scene_masks_dir=compartment_masks_dir,
                            scene_raw_dir=scene_raw_dir,
                            output_file=output_file,
                            cp_config=cp_config,
                            scene_id=scene,
                            channel_idx=channel_idx,
                            channel_name=channel_name,
                            t_start=args.t_start,
                            t_stop=args.t_stop,
                        )

        except Exception as e:
            import logging

            logging.getLogger(__name__).error(f"Feature extraction failed for scene {scene}: {e}")
            # Continue to next scene instead of failing completely
            continue

    # Read final output to get statistics
    if output_file.exists():
        df = pd.read_csv(output_file, nrows=100)  # Sample for stats
        feature_names = [c for c in df.columns if c.startswith("gpu_")]
        num_features = len(feature_names)

        # Get full count
        with open(output_file) as f:
            total_objects = sum(1 for _ in f) - 1  # Subtract header
    else:
        total_objects = 0
        num_features = 0
        feature_names = []

    return {
        "num_objects": total_objects,
        "num_features": num_features,
        "feature_names": feature_names,
        "output_path": output_file,
    }
