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
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait

import numpy as np
import pandas as pd
from tqdm import tqdm

from .image_readers import MaskReader, RawReader
from .image_utils import _extract_timepoint_from_filename
from .measurement_pipeline import process_timepoint

# Optional psutil for RAM detection
try:
    import psutil
    _PSUTIL_AVAILABLE = True
except ImportError:
    _PSUTIL_AVAILABLE = False


# Supported GPU metrics (imported from gpu_measurements)
_GPU_METRIC_KEYS = {"voxels", "int_mean", "int_std", "min", "max", "centroid", "bbox"}


def estimate_tp_bytes(
    raw_args: tuple,
    mask_args: tuple,
    t_probe: int,
    probe_channel: int
) -> int:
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
            raise SystemExit(
                f"Unknown GPU metric '{m}'. Allowed: {_GPU_METRIC_KEYS}"
            )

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
    - Sorts within each timepoint by track_id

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
        raise SystemExit(
            "GPU requested but CuPy is not available. "
            "Install a CUDA-enabled CuPy build."
        )

    # Prepare reader arguments
    raw_args = (args.raw, args.raw_pattern, args.norm, args.p_low, args.p_high)
    mask_args = (args.masks, args.mask_pattern)

    # Determine timepoints to process
    # For glob patterns without {t}, extract actual timepoints from filenames
    explicit_timepoints: list[int] | None = None

    if args.t_stop is not None:
        t_stop = args.t_stop
    else:
        # Try to auto-detect from mask pattern
        if "{t" in args.mask_pattern:
            t_stop = 10**9  # Effectively unbounded
        else:
            # Glob fallback - extract actual timepoints from filenames
            matches = sorted(glob.glob(os.path.join(args.masks, args.mask_pattern)))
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
                    explicit_timepoints = [
                        tp for tp in extracted_timepoints if tp >= args.t_start
                    ]
                    t_stop = max(explicit_timepoints) if explicit_timepoints else args.t_start
                    sys.stderr.write(
                        f"[info] Detected timepoints from filenames: {explicit_timepoints}\n"
                    )
                else:
                    # No timepoint patterns found, fall back to index-based
                    t_stop = len(matches) - 1
            else:
                t_stop = args.t_start  # No files found

    # Open output file (newline='' avoids extra blank rows on Windows CSV)
    need_header = (not args.append) or (not os.path.exists(args.out))
    fout = open(args.out, "a" if args.append else "w", buffering=1, newline="")

    # Probe memory footprint
    try:
        bytes_per_tp = estimate_tp_bytes(
            raw_args, mask_args, args.t_start, channels[0]
        )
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
        user_prefetch = (
            args.prefetch if args.prefetch is not None
            else 2 * max(1, args.workers)
        )
        inflight_cap = max(1, min(max_by_ram, user_prefetch))

    # Cap to reasonable maximum
    inflight_cap = max(1, min(inflight_cap, max(1, args.workers) * 4))

    sys.stderr.write(
        f"[info] in-flight cap: {inflight_cap} "
        f"(workers={args.workers}, channels={channels}, gpu={gpu})\n"
    )
    sys.stderr.write(
        f"[info] metrics: "
        f"{', '.join(['gpu_' + m if not m.startswith('gpu_') else m for m in gpu_metrics])}\n"
    )

    # Create GPU concurrency semaphore
    manager = mp.Manager()
    gpu_sema = (
        manager.BoundedSemaphore(args.gpu_slots)
        if gpu and args.gpu_slots > 0
        else None
    )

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
        voxel_um3 = (
            float(args.voxel_xy_um) * float(args.voxel_xy_um) * float(args.voxel_z_um)
        )

        # Get optional scene_id and input_source for column naming
        scene_id = getattr(args, 'scene_id', None)
        input_source = getattr(args, 'input_source', None)
        # Clean up input_source for column suffix (e.g., "FixedOffsetCorrected" -> "_FixedOffsetCorrected")
        source_suffix = f"_{input_source}" if input_source else ""

        # Process completed tasks
        while pending:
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
                round_cols = [
                    c for c in df.columns
                    if "gpu_volume_um3_C" in c or "gpu_int_mean_C" in c
                ]
                for c in round_cols:
                    df[c] = pd.to_numeric(df[c], errors="coerce").round(3)

                # Ensure integer track_id for stable sort
                if df["track_id"].dtype != np.int64 and df["track_id"].dtype != np.int32:
                    df["track_id"] = (
                        pd.to_numeric(df["track_id"], errors="coerce")
                        .astype("Int64")
                        .astype("float")
                        .astype(np.int64)
                    )

                # Sort within the timepoint by track_id
                sort_cols = ["scene_id", "timepoint", "track_id"] if scene_id else ["timepoint", "track_id"]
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

            # Submit next timepoints as capacity allows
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
