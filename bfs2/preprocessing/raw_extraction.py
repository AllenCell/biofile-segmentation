"""
Raw image extraction module.

Extracts scenes from ND2/CZI/TIF/OME-ZARR files to single-channel TIFF Z-stacks.
Used by both "Save Raw" and "Black Reference" operations.
"""

import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import numpy as np
import tifffile
from bioio import BioImage

logger = logging.getLogger(__name__)

# Import debug utilities
try:
    from ..utils.debug_utils import BatchProgressLogger, PerformanceTimer, log_array_operation, log_file_io, log_step
except ImportError:
    # Fallback if debug_utils not available
    def log_step(msg, debug_mode=True): pass
    def log_file_io(*args, **kwargs): pass
    def log_array_operation(*args, **kwargs): pass
    class PerformanceTimer:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
    class BatchProgressLogger:
        def __init__(self, *args, **kwargs): pass
        def update(self, *args): pass
        def finish(self): pass


def parse_scene_selection(scene_str: str, num_scenes: int) -> list[int]:
    """Parse scene selection string into list of scene indices.

    Parameters
    ----------
    scene_str : str
        Scene selection ("all", "0", "0,2,4", etc.)
    num_scenes : int
        Total number of scenes available

    Returns
    -------
    List[int]
        List of 0-based scene indices
    """
    if not scene_str or scene_str.lower() == "all":
        return list(range(num_scenes))

    # Parse comma-separated indices
    try:
        indices = [int(s.strip()) for s in scene_str.split(',')]
        # Filter out invalid indices
        return [i for i in indices if 0 <= i < num_scenes]
    except ValueError:
        logger.warning(f"Invalid scene selection '{scene_str}', defaulting to all scenes")
        return list(range(num_scenes))


def _extract_single_channel_timepoint(
    raw_path_str: str,
    raw_path_stem: str,
    output_dir: Path,
    scene_idx: int,
    ch: int,
    tp: int,
    num_scenes: int,
    crop_enabled: bool,
    crop_params: dict[str, int],
    apply_offset: Optional[int],
    br_image: Optional[np.ndarray],
    skip_if_exists: bool,
    debug_mode: bool = False,
) -> tuple[str, bool]:
    """Worker function to extract a single (scene, channel, timepoint) combination.

    Parameters
    ----------
    raw_path_str : str
        Path to the raw input file (each thread creates its own BioImage for thread-safety)
    raw_path_stem : str
        Stem of raw input file (filename without extension)
    output_dir : Path
        Base output directory
    scene_idx : int
        Scene index
    ch : int
        Channel index
    tp : int
        Timepoint index
    num_scenes : int
        Total number of scenes
    crop_enabled : bool
        Whether to apply crop
    crop_params : Dict[str, int]
        Crop parameters (x_start, x_end, y_start, y_end)
    apply_offset : Optional[int]
        Fixed pixel offset to subtract
    br_image : Optional[np.ndarray]
        Black reference image to subtract
    skip_if_exists : bool
        Skip if output file already exists
    debug_mode : bool
        Enable verbose debug logging with wall-clock timestamps

    Returns
    -------
    Tuple[str, bool]
        (output_filename, was_skipped)
    """
    log_step(f"Extracting S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)

    # Create scene subfolder
    scene_folder = output_dir / f"{raw_path_stem}_S{scene_idx}"
    scene_folder.mkdir(parents=True, exist_ok=True)

    # Output file path
    output_file = scene_folder / f"{raw_path_stem}_S{scene_idx}_C{ch}_T{tp+1:04d}.tif"

    # Skip if exists and skip_if_exists is enabled
    if skip_if_exists and output_file.exists():
        logger.debug(f"Skipping (exists): {output_file.name}")
        return (output_file.name, True)

    # Create thread-local BioImage instance (ND2 readers are not thread-safe)
    log_step(f"Opening BioImage for thread: {raw_path_str}", debug_mode)
    img = BioImage(raw_path_str)

    # Set scene if needed
    if num_scenes > 1:
        log_step(f"Setting scene to {scene_idx}", debug_mode)
        img.set_scene(scene_idx)

    # Get Z-stack for this channel/timepoint
    t_start = time.time()
    log_step(f"Loading Z-stack data for S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)
    z_stack = img.get_image_dask_data("ZYX", C=ch, T=tp).compute()
    log_array_operation(
        f"Loaded Z-stack S{scene_idx}_C{ch}_T{tp+1:04d}",
        z_stack.shape, str(z_stack.dtype),
        time.time() - t_start, debug_mode
    )

    # Apply crop if enabled
    if crop_enabled:
        t_start = time.time()
        log_step(f"Applying crop to S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)
        z_stack = z_stack[
            :,
            crop_params['y_start']:crop_params['y_end'],
            crop_params['x_start']:crop_params['x_end']
        ]
        log_array_operation(
            f"Cropped S{scene_idx}_C{ch}_T{tp+1:04d}",
            z_stack.shape, str(z_stack.dtype),
            time.time() - t_start, debug_mode
        )

    # Apply corrections
    t_start = time.time()
    if apply_offset is not None:
        # Fixed pixel offset correction
        log_step(f"Applying fixed offset ({apply_offset}) to S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)
        z_stack = np.clip(z_stack.astype(np.int32) - apply_offset, 0, 65535).astype(np.uint16)
        log_array_operation(
            f"Offset-corrected S{scene_idx}_C{ch}_T{tp+1:04d}",
            z_stack.shape, str(z_stack.dtype),
            time.time() - t_start, debug_mode
        )
    elif br_image is not None:
        # Black reference image subtraction
        log_step(f"Applying BR subtraction to S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)
        z_stack = np.clip(z_stack.astype(np.int32) - br_image, 0, 65535).astype(np.uint16)
        log_array_operation(
            f"BR-corrected S{scene_idx}_C{ch}_T{tp+1:04d}",
            z_stack.shape, str(z_stack.dtype),
            time.time() - t_start, debug_mode
        )
    else:
        # No correction - ensure uint16
        z_stack = z_stack.astype(np.uint16)

    # Save as TIFF
    t_start = time.time()
    log_step(f"Writing TIFF for S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)
    tifffile.imwrite(
        str(output_file),
        z_stack,
        bigtiff=True,
        compression='zstd',
        compressionargs={'level': 3},  # zstd level 3 ≈ zlib level 6 ratio, 4x faster
        metadata={'axes': 'ZYX'}
    )

    # Log file I/O with throughput
    if debug_mode:
        file_size_mb = output_file.stat().st_size / (1024**2)
        log_file_io("Wrote", output_file, file_size_mb, time.time() - t_start, debug_mode)

    logger.debug(f"Saved: {output_file.name}")
    return (output_file.name, False)


def extract_scenes_to_tiff(
    raw_path: str,
    output_dir: Path,
    params: dict[str, Any],
    scenes: Optional[str] = None,
    apply_offset: Optional[int] = None,
    br_image: Optional[np.ndarray] = None,
) -> None:
    """Extract scenes from raw files to single-channel TIFF Z-stacks.

    Parameters
    ----------
    raw_path : str
        Path to ND2/CZI/TIF/OME-ZARR file (local path or URL)
    output_dir : Path
        Base output directory (e.g., project/Raw/, project/FixedOffsetCorrected/)
    params : Dict[str, Any]
        Processing parameters (crop, channels, timepoints, etc.)
    scenes : Optional[str]
        Scene selection string ("all", "0", "0,2,4", etc.)
    apply_offset : Optional[int]
        If provided, subtract this constant value from all pixels
    br_image : Optional[np.ndarray]
        If provided, subtract this black reference image
    """
    # Check if it's a URL - if so, keep as string; otherwise convert to Path
    is_url = str(raw_path).lower().startswith(('http://', 'https://', 's3://'))

    if is_url:
        # Keep URLs as strings for BioImage
        raw_path_str = str(raw_path)
        # Extract filename from URL for folder naming
        raw_path_stem = raw_path_str.rstrip('/').split('/')[-1].replace('.ome.zarr', '')
    else:
        # Local file - convert to Path
        raw_path = Path(raw_path)
        raw_path_str = str(raw_path)
        raw_path_stem = raw_path.stem

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get worker and skip-if-exists settings (need early for debug_mode)
    max_workers = int(params.get("raw_workers", 16))
    skip_if_exists = str(params.get("raw_skip_if_exists", "False")).lower() in ("true", "1", "yes")
    debug_mode = str(params.get("debug_mode", "False")).lower() in ("true", "1", "yes")

    logger.info(f"Extracting scenes from: {raw_path_str}")
    logger.info(f"Output directory: {output_dir}")

    # Load image using BioIO (works with both local paths and URLs)
    with PerformanceTimer("Loading BioImage metadata", debug_mode):
        img = BioImage(raw_path_str)

    # Get dimensions
    with PerformanceTimer("Reading image dimensions", debug_mode):
        dims = img.dims
        num_scenes = len(img.scenes) if hasattr(img, 'scenes') else 1
        num_channels = dims.C if hasattr(dims, 'C') else 1
        num_timepoints = dims.T if hasattr(dims, 'T') else 1
        num_z = dims.Z if hasattr(dims, 'Z') else 1

    logger.info(f"File info: {num_scenes} scene(s), {num_channels} channel(s), {num_timepoints} timepoint(s), {num_z} Z-slices")

    # Parse scene selection
    scene_indices = parse_scene_selection(scenes or "all", num_scenes)
    logger.info(f"Extracting scenes: {scene_indices}")

    # Get crop parameters
    crop_enabled = str(params.get("crop_enabled", "False")).lower() in ("true", "1", "yes")
    crop_params = {}
    if crop_enabled:
        crop_params = {
            'x_start': int(params.get("crop_x_start", 0)),
            'x_end': int(params.get("crop_x_end", dims.X)),
            'y_start': int(params.get("crop_y_start", 0)),
            'y_end': int(params.get("crop_y_end", dims.Y)),
        }
        logger.info(f"Crop enabled: X[{crop_params['x_start']}:{crop_params['x_end']}], Y[{crop_params['y_start']}:{crop_params['y_end']}]")

    logger.info(f"Multithreaded extraction: {max_workers} workers, skip_if_exists={skip_if_exists}, debug_mode={debug_mode}")

    # Parse timepoint range parameter (CRITICAL FIX)
    from .denoise import parse_timepoint_range
    tp_range_str = params.get("tp_range", "")
    tp_range = parse_timepoint_range(tp_range_str)

    if tp_range:
        # Filter to specified timepoint range (1-based input, convert to 0-based indices)
        timepoints = list(range(tp_range[0] - 1, tp_range[1]))
        logger.info(f"✓ Timepoint filtering: tp_range='{tp_range_str}' → Processing 0-based indices {timepoints} ({len(timepoints)} timepoint(s))")
        if debug_mode:
            logger.info(f"[DEBUG] tp_range parsed: {tp_range} (1-based inclusive from user)")
            logger.info(f"[DEBUG] timepoints list (0-based for BioImage): {timepoints}")
            logger.info(f"[DEBUG] Output filenames will use T{timepoints[0]+1:04d} to T{timepoints[-1]+1:04d}")
    else:
        # No timepoint range specified - process ALL timepoints
        timepoints = list(range(num_timepoints))
        logger.info(f"⚠ No tp_range specified → Processing ALL {num_timepoints} timepoint(s): {timepoints}")

    # Parse channel selection parameter (CRITICAL FIX)
    channels_str = params.get("channels_to_process", "all").strip()

    if channels_str.lower() == "all":
        # Process all channels
        channels = list(range(num_channels))
        logger.info(f"✓ Channel filtering: channels_to_process='all' → Processing all channels {channels} ({num_channels} channel(s))")
    elif channels_str:
        # Parse comma-separated channel indices
        try:
            channels = [int(c.strip()) for c in channels_str.split(",") if c.strip()]
            # Validate channel indices
            channels = [c for c in channels if 0 <= c < num_channels]
            logger.info(f"✓ Channel filtering: channels_to_process='{channels_str}' → Processing channels {channels} ({len(channels)} channel(s))")
            if debug_mode:
                logger.info(f"[DEBUG] channels parsed from '{channels_str}': {channels}")
        except ValueError as e:
            logger.warning(f"⚠ Invalid channels_to_process='{channels_str}', defaulting to all channels: {e}")
            channels = list(range(num_channels))
    else:
        # Empty or missing - process all channels
        channels = list(range(num_channels))
        logger.info(f"⚠ No channels_to_process specified → Processing ALL {num_channels} channel(s): {channels}")

    if debug_mode:
        logger.info(f"[DEBUG] File has {num_timepoints} total timepoints, filtering to: {timepoints}")
        logger.info(f"[DEBUG] File has {num_channels} total channels, filtering to: {channels}")

    # Build list of all (scene, channel, timepoint) tasks using FILTERED lists
    tasks = []
    for scene_idx in scene_indices:
        for ch in channels:  # ← FIXED: Use filtered channels
            for tp in timepoints:  # ← FIXED: Use filtered timepoints
                tasks.append((scene_idx, ch, tp))

    total_tasks = len(tasks)
    logger.info(f"✓ Total tasks: {total_tasks} (scenes={len(scene_indices)}, channels={len(channels)}, timepoints={len(timepoints)})")

    if debug_mode:
        logger.info(f"[DEBUG] Task breakdown: {len(scene_indices)} scenes × {len(channels)} channels × {len(timepoints)} timepoints = {total_tasks} tasks")
        logger.info(f"[DEBUG] First few tasks: {tasks[:min(5, len(tasks))]}")

    # Process tasks in parallel using ThreadPoolExecutor with retry logic
    completed_count = 0
    skipped_count = 0
    failed_tasks = []  # Track failed tasks for retry
    max_retries = 3

    import time

    for retry_attempt in range(max_retries + 1):
        if retry_attempt > 0:
            if not failed_tasks:
                break  # No failed tasks to retry
            logger.warning(f"Retry attempt {retry_attempt}/{max_retries} for {len(failed_tasks)} failed task(s)")
            tasks_to_process = failed_tasks
            failed_tasks = []
            # Exponential backoff before retry
            time.sleep(2 ** retry_attempt)
        else:
            tasks_to_process = tasks

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            # Note: Pass raw_path_str instead of img - each thread creates its own
            # BioImage instance for thread-safety (ND2 readers are not thread-safe)
            future_to_task = {
                executor.submit(
                    _extract_single_channel_timepoint,
                    raw_path_str=raw_path_str,
                    raw_path_stem=raw_path_stem,
                    output_dir=output_dir,
                    scene_idx=scene_idx,
                    ch=ch,
                    tp=tp,
                    num_scenes=num_scenes,
                    crop_enabled=crop_enabled,
                    crop_params=crop_params,
                    apply_offset=apply_offset,
                    br_image=br_image,
                    skip_if_exists=skip_if_exists,
                    debug_mode=debug_mode,
                ): (scene_idx, ch, tp)
                for scene_idx, ch, tp in tasks_to_process
            }

            # Process completed tasks as they finish
            for future in as_completed(future_to_task):
                scene_idx, ch, tp = future_to_task[future]
                try:
                    output_filename, was_skipped = future.result()
                    if was_skipped:
                        skipped_count += 1
                    else:
                        completed_count += 1

                    # Log progress every 10 files or on completion
                    total_processed = completed_count + skipped_count
                    if total_processed % 10 == 0 or total_processed == total_tasks:
                        logger.info(f"Progress: {total_processed}/{total_tasks} ({completed_count} written, {skipped_count} skipped)")

                except Exception as exc:
                    logger.error(f"Task failed for scene={scene_idx}, ch={ch}, tp={tp}: {exc}")
                    # Add to failed tasks for retry instead of raising immediately
                    if retry_attempt < max_retries:
                        failed_tasks.append((scene_idx, ch, tp))
                    else:
                        # Final retry failed - log but continue processing other files
                        logger.error(f"PERMANENT FAILURE after {max_retries} retries: scene={scene_idx}, ch={ch}, tp={tp}")

    # Validate that all expected files were created
    logger.info("Validating extraction results...")
    missing_files = []
    for scene_idx, ch, tp in tasks:
        scene_folder = output_dir / f"{raw_path_stem}_S{scene_idx}"
        expected_file = scene_folder / f"{raw_path_stem}_S{scene_idx}_C{ch}_T{tp+1:04d}.tif"
        if not expected_file.exists():
            missing_files.append((scene_idx, ch, tp, expected_file.name))

    # Report results
    if missing_files:
        logger.error(f"✗ Extraction incomplete: {len(missing_files)} file(s) missing out of {total_tasks}")
        logger.error("Missing files:")
        for scene_idx, ch, tp, filename in missing_files[:10]:  # Show first 10
            logger.error(f"  - {filename} (scene={scene_idx}, ch={ch}, tp={tp})")
        if len(missing_files) > 10:
            logger.error(f"  ... and {len(missing_files) - 10} more")
        raise RuntimeError(f"Extraction failed: {len(missing_files)} file(s) missing. Check logs for details.")
    else:
        logger.info(f"✓ Extraction complete: {len(scene_indices)} scene(s), {completed_count} files written, {skipped_count} skipped")
        logger.info(f"✓ Validation passed: All {total_tasks} expected files exist")
