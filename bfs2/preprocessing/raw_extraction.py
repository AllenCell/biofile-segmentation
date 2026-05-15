"""
Raw image extraction module.

Extracts scenes from ND2/CZI/TIF/OME-ZARR files to single-channel TIFF Z-stacks.
Used by both "Save Raw" and "Black Reference" operations.
"""

import gc
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from bioio import BioImage

from bfs2.io.remote_file_utils import RemoteND2Reader, get_bioimage_kwargs, get_file_extension

# Import cross-platform path utilities
from bfs2.utils.path_utils import (
    get_path_stem,
    is_url_path,
)

logger = logging.getLogger(__name__)

# Module-level metadata cache to avoid reloading for same file
# Key: file path, Value: dict with dims, num_scenes, num_channels, num_timepoints, num_z
_METADATA_CACHE: dict[str, dict[str, Any]] = {}


def get_cached_metadata(file_path: str) -> dict[str, Any] | None:
    """Get cached metadata for a file if available."""
    return _METADATA_CACHE.get(file_path)


def cache_metadata(file_path: str, metadata: dict[str, Any]) -> None:
    """Cache metadata for a file."""
    _METADATA_CACHE[file_path] = metadata


def clear_metadata_cache() -> None:
    """Clear the metadata cache."""
    _METADATA_CACHE.clear()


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
    apply_offset: int | None,
    br_image: np.ndarray | None,
    skip_if_exists: bool,
    debug_mode: bool = False,
    use_nd2_reader_local: bool = True,
    nd2_reader_threads: int = 8,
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
    use_nd2_reader_local : bool
        Use RemoteND2Reader for local ND2 files (faster parallel I/O). Default True.
    nd2_reader_threads : int
        Number of threads per RemoteND2Reader job. Default 8 (optimal for parallel x4).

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

    # Determine file type and optimal reader
    is_nd2 = get_file_extension(raw_path_str) == 'nd2'
    is_remote = is_url_path(raw_path_str)

    # Use RemoteND2Reader for:
    # 1. Remote ND2 files (S3/HTTP) - streaming without full download
    # 2. Local ND2 files when use_nd2_reader_local=True - faster parallel I/O (3.24 Gbit/s vs 2.45 Gbit/s)
    use_nd2_reader = is_nd2 and (is_remote or use_nd2_reader_local)

    # Get Z-stack for this channel/timepoint
    t_start = time.time()
    log_step(f"Loading Z-stack data for S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)

    img = None  # Track BioImage for cleanup
    try:
        if use_nd2_reader:
            # Use RemoteND2Reader for ND2 files (local or remote)
            # Local: 3.24 Gbit/s with parallel x4 @ 8 threads (vs BioIO's 2.45 Gbit/s sequential)
            # Remote: Streaming without full file download
            reader_type = "remote" if is_remote else "local"
            log_step(f"Using RemoteND2Reader ({reader_type}, {nd2_reader_threads} threads): {raw_path_str}", debug_mode)

            # Build crop tuple if crop is enabled - reduces Z-slice I/O and memory usage
            # Format: (z_min, z_max, y_min, y_max, x_min, x_max)
            nd2_crop = None
            if crop_enabled and crop_params:
                z_start = crop_params.get('z_start', 0)
                z_end = crop_params.get('z_end')  # None means full Z
                y_start = crop_params.get('y_start', 0)
                y_end = crop_params.get('y_end')
                x_start = crop_params.get('x_start', 0)
                x_end = crop_params.get('x_end')
                # Only use crop if we have valid bounds
                if z_end is not None and y_end is not None and x_end is not None:
                    nd2_crop = (z_start, z_end, y_start, y_end, x_start, x_end)
                    # Always log crop optimization (important for bandwidth debugging)
                    logger.info(f"[CROP_OPT] Using 3D crop for read_zstack: Z[{z_start}:{z_end}], Y[{y_start}:{y_end}], X[{x_start}:{x_end}]")
                else:
                    logger.warning(f"[CROP_OPT] Crop params incomplete - z_end={z_end}, y_end={y_end}, x_end={x_end}. Reading full volume.")

            with RemoteND2Reader(raw_path_str) as reader:
                z_stack = reader.read_zstack(t=tp, c=ch, s=scene_idx, max_workers=nd2_reader_threads, crop=nd2_crop)
        else:
            # Use BioImage for non-ND2 files (CZI, TIF, etc.) or when nd2_reader disabled
            log_step(f"Opening BioImage for thread: {raw_path_str}", debug_mode)
            remote_kwargs = get_bioimage_kwargs(raw_path_str)
            img = BioImage(raw_path_str, **remote_kwargs)

            # Set scene if needed
            if num_scenes > 1:
                log_step(f"Setting scene to {scene_idx}", debug_mode)
                img.set_scene(scene_idx)

            z_stack = img.get_image_dask_data("ZYX", C=ch, T=tp).compute()
    finally:
        # Cleanup BioImage to release file handles and memory
        if img is not None:
            try:
                del img
            except Exception:
                pass

    log_array_operation(
        f"Loaded Z-stack S{scene_idx}_C{ch}_T{tp+1:04d}",
        z_stack.shape, str(z_stack.dtype),
        time.time() - t_start, debug_mode
    )

    # Apply crop if enabled
    # Skip if crop was already applied during read_zstack (ND2 with crop parameter)
    # We can detect this by checking if the shape matches expected crop dimensions
    if crop_enabled and crop_params:
        expected_z = crop_params.get('z_end', z_stack.shape[0]) - crop_params.get('z_start', 0)
        expected_y = crop_params.get('y_end', z_stack.shape[1]) - crop_params.get('y_start', 0)
        expected_x = crop_params.get('x_end', z_stack.shape[2]) - crop_params.get('x_start', 0)

        # Check if already cropped (shape matches expected crop dimensions)
        already_cropped = (
            z_stack.shape[0] == expected_z and
            z_stack.shape[1] == expected_y and
            z_stack.shape[2] == expected_x
        )

        if already_cropped:
            log_step(f"Crop already applied during read for S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)
        else:
            # Apply crop (for BioImage reader or when read_zstack crop wasn't used)
            t_start = time.time()
            log_step(f"Applying crop to S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)
            # Get Z crop bounds (default to full Z range if not specified)
            z_start = crop_params.get('z_start', 0)
            z_end = crop_params.get('z_end', z_stack.shape[0])
            # CRITICAL: Use .copy() to release reference to full pre-crop array
            # Without .copy(), the slice is a VIEW that holds the entire 1+ GB original in memory
            # Store reference to original for explicit deletion
            original_z_stack = z_stack
            z_stack = z_stack[
                z_start:z_end,
                crop_params['y_start']:crop_params['y_end'],
                crop_params['x_start']:crop_params['x_end']
            ].copy()
            # Explicitly delete original to help GC release ~1GB immediately
            del original_z_stack
            log_array_operation(
                f"Cropped S{scene_idx}_C{ch}_T{tp+1:04d}",
                z_stack.shape, str(z_stack.dtype),
                time.time() - t_start, debug_mode
            )

    # Apply corrections
    # Use memory-efficient in-place operations to minimize intermediate array allocation
    t_start = time.time()
    if apply_offset is not None:
        # Fixed pixel offset correction with in-place operations
        log_step(f"Applying fixed offset ({apply_offset}) to S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)
        z_stack_32 = z_stack.astype(np.int32)
        del z_stack  # Free original uint16 array immediately
        z_stack_32 -= apply_offset  # In-place subtraction
        np.clip(z_stack_32, 0, 65535, out=z_stack_32)  # In-place clip
        z_stack = z_stack_32.astype(np.uint16)
        del z_stack_32  # Free int32 array immediately
        log_array_operation(
            f"Offset-corrected S{scene_idx}_C{ch}_T{tp+1:04d}",
            z_stack.shape, str(z_stack.dtype),
            time.time() - t_start, debug_mode
        )
    elif br_image is not None:
        # Black reference image subtraction with in-place operations
        log_step(f"Applying BR subtraction to S{scene_idx}_C{ch}_T{tp+1:04d}", debug_mode)
        z_stack_32 = z_stack.astype(np.int32)
        del z_stack  # Free original uint16 array immediately
        z_stack_32 -= br_image  # In-place subtraction
        np.clip(z_stack_32, 0, 65535, out=z_stack_32)  # In-place clip
        z_stack = z_stack_32.astype(np.uint16)
        del z_stack_32  # Free int32 array immediately
        log_array_operation(
            f"BR-corrected S{scene_idx}_C{ch}_T{tp+1:04d}",
            z_stack.shape, str(z_stack.dtype),
            time.time() - t_start, debug_mode
        )
    else:
        # No correction - ensure uint16 (copy to release any view reference)
        z_stack = z_stack.astype(np.uint16, copy=True)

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

    # Cleanup: delete large array (gc.collect called periodically in main loop)
    del z_stack

    return (output_file.name, False)


def extract_scenes_to_tiff(
    raw_path: str,
    output_dir: Path,
    params: dict[str, Any],
    scenes: str | None = None,
    apply_offset: int | None = None,
    br_image: np.ndarray | None = None,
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
    is_url = is_url_path(raw_path)

    if is_url:
        # Keep URLs as strings for BioImage
        raw_path_str = str(raw_path)
        # Extract filename from URL for folder naming (cross-platform)
        raw_path_stem = get_path_stem(raw_path_str).replace('.ome', '')
    else:
        # Local file - convert to Path
        raw_path = Path(raw_path)
        raw_path_str = str(raw_path)
        raw_path_stem = raw_path.stem

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get worker and skip-if-exists settings (need early for debug_mode)
    # For ND2 files: optimal is 4 parallel jobs x 4 threads = 1.34 Gbit/s (benchmark tested)
    # Benchmark results: 4x4=1.34, 8x4=1.31, 4x8=1.27, 8x8=1.27 Gbit/s
    # For other files: use configurable workers (default 16)
    is_nd2 = get_file_extension(raw_path_str) == 'nd2'
    use_nd2_reader_local = str(params.get("use_nd2_reader_local", "True")).lower() in ("true", "1", "yes")
    nd2_reader_threads = int(params.get("nd2_reader_threads", 4))  # Optimal: 4 threads per job

    if is_nd2 and use_nd2_reader_local:
        # Optimal for ND2: 4 parallel jobs x 4 threads each = 1.34 Gbit/s (16 total threads)
        max_workers = int(params.get("raw_workers", 4))
        logger.info(f"ND2 file detected: Using optimized parallel config ({max_workers} jobs x {nd2_reader_threads} threads)")
    else:
        max_workers = int(params.get("raw_workers", 16))

    # Default to True - skip existing outputs by default
    skip_if_exists = str(params.get("raw_skip_if_exists", "True")).lower() in ("true", "1", "yes")
    debug_mode = str(params.get("debug_mode", "False")).lower() in ("true", "1", "yes")

    # EARLY EXIT: Check if output already exists before expensive metadata loading
    # This avoids loading BioIO, crop calculation, etc. when outputs are already done
    if skip_if_exists:
        # Parse scene selection to determine expected output folders
        # Use simple pattern: {stem}_S{idx}/*.tif
        scenes_to_check = scenes or "all"
        if scenes_to_check.lower() == "all":
            # Check for ANY scene folder with TIFFs (we don't know count yet)
            existing_scene_dirs = list(output_dir.glob(f"{raw_path_stem}_S*"))
            if existing_scene_dirs and all(
                any(d.glob("*.tif")) for d in existing_scene_dirs if d.is_dir()
            ):
                logger.info(f"[SKIP] All {len(existing_scene_dirs)} scene folder(s) already have TIFFs - skipping extraction")
                return
        else:
            # Check specific scenes
            try:
                scene_indices_check = [int(s.strip()) for s in str(scenes_to_check).split(",") if s.strip()]
                all_exist = True
                for s_idx in scene_indices_check:
                    scene_dir = output_dir / f"{raw_path_stem}_S{s_idx}"
                    if not scene_dir.exists() or not any(scene_dir.glob("*.tif")):
                        all_exist = False
                        break
                if all_exist:
                    logger.info(f"[SKIP] All requested scene folders already have TIFFs - skipping extraction")
                    return
            except (ValueError, AttributeError):
                pass  # Can't parse scenes, continue with normal flow

    logger.info(f"Extracting scenes from: {raw_path_str}")
    logger.info(f"Output directory: {output_dir}")

    # Check if this is a remote ND2 file
    is_remote_nd2 = (
        is_url_path(raw_path_str) and
        get_file_extension(raw_path_str) == 'nd2'
    )

    # Check metadata cache first to avoid expensive reload
    cached_meta = get_cached_metadata(raw_path_str)
    if cached_meta:
        logger.info(f"[CACHE HIT] Using cached metadata for {Path(raw_path_str).name}")
        dims = cached_meta["dims"]
        num_scenes = cached_meta["num_scenes"]
        num_channels = cached_meta["num_channels"]
        num_timepoints = cached_meta["num_timepoints"]
        num_z = cached_meta["num_z"]
        img = None  # Don't need img when using cache
    else:
        # Load image metadata
        # For remote ND2: use RemoteND2Reader (streams metadata via HTTP byte-range)
        # For local files and remote CZI: use BioImage
        if is_remote_nd2:
            with PerformanceTimer("Loading remote ND2 metadata via byte-range", debug_mode):
                logger.info("Using RemoteND2Reader for S3/HTTP streaming (no file download)")
                nd2_reader = RemoteND2Reader(raw_path_str)
                num_scenes = nd2_reader.num_scenes
                num_channels = nd2_reader.num_channels
                num_timepoints = nd2_reader.num_timepoints
                num_z = nd2_reader.num_z

                # Create a simple dims-like object for compatibility with crop code
                class SimpleDims:
                    def __init__(self, c, t, z, y, x):
                        self.C = c
                        self.T = t
                        self.Z = z
                        self.Y = y
                        self.X = x

                dims = SimpleDims(num_channels, num_timepoints, num_z, nd2_reader.height, nd2_reader.width)
                nd2_reader.close()
                img = None  # Not used for remote ND2
        else:
            with PerformanceTimer("Loading BioImage metadata", debug_mode):
                remote_kwargs = get_bioimage_kwargs(raw_path_str)
                img = BioImage(raw_path_str, **remote_kwargs)

            # Get dimensions
            with PerformanceTimer("Reading image dimensions", debug_mode):
                dims = img.dims
                num_scenes = len(img.scenes) if hasattr(img, 'scenes') else 1
                num_channels = dims.C if hasattr(dims, 'C') else 1
                num_timepoints = dims.T if hasattr(dims, 'T') else 1
                num_z = dims.Z if hasattr(dims, 'Z') else 1

        # Cache the metadata for future calls
        cache_metadata(raw_path_str, {
            "dims": dims,
            "num_scenes": num_scenes,
            "num_channels": num_channels,
            "num_timepoints": num_timepoints,
            "num_z": num_z,
        })
        logger.info(f"[CACHE MISS] Cached metadata for {Path(raw_path_str).name}")

    logger.info(f"File info: {num_scenes} scene(s), {num_channels} channel(s), {num_timepoints} timepoint(s), {num_z} Z-slices")

    # Parse scene selection
    scene_indices = parse_scene_selection(scenes or "all", num_scenes)
    logger.info(f"Extracting scenes: {scene_indices}")

    # Get crop parameters - supports per-scene coordinates from file_list CSV
    crop_enabled = str(params.get("crop_enabled", "False")).lower() in ("true", "1", "yes")
    crop_params = {}  # Default (same for all scenes)
    crop_params_by_scene = {}  # Per-scene coordinates (takes precedence)

    if crop_enabled:
        # First, check for file_list CSV with per-scene crop coordinates
        file_list_csv = params.get("file_list_csv", "")
        if file_list_csv and Path(file_list_csv).exists():
            try:
                file_list_df = pd.read_csv(file_list_csv)
                # Filter to rows matching this file
                file_rows = file_list_df[file_list_df["path"] == raw_path_str]

                if len(file_rows) > 0 and "crop_z_min" in file_rows.columns:
                    for _, row in file_rows.iterrows():
                        scene_idx = int(row.get("scene", 0))
                        # Check if crop coords are valid for this scene
                        z_min = row.get("crop_z_min")
                        z_max = row.get("crop_z_max")
                        y_min = row.get("crop_y_min")
                        y_max = row.get("crop_y_max")
                        x_min = row.get("crop_x_min")
                        x_max = row.get("crop_x_max")

                        # Check if coordinates are valid (not NaN or empty)
                        coords_valid = all(
                            v is not None and not (isinstance(v, float) and pd.isna(v))
                            for v in [x_min, x_max, y_min, y_max]
                        )

                        if coords_valid:
                            crop_params_by_scene[scene_idx] = {
                                'x_start': int(x_min),
                                'x_end': int(x_max),
                                'y_start': int(y_min),
                                'y_end': int(y_max),
                                'z_start': int(z_min) if z_min is not None and not pd.isna(z_min) else 0,
                                'z_end': int(z_max) if z_max is not None and not pd.isna(z_max) else dims.Z,
                            }
                            logger.info(f"Scene {scene_idx} crop (from file_list): "
                                       f"Z[{crop_params_by_scene[scene_idx]['z_start']}:{crop_params_by_scene[scene_idx]['z_end']}], "
                                       f"Y[{crop_params_by_scene[scene_idx]['y_start']}:{crop_params_by_scene[scene_idx]['y_end']}], "
                                       f"X[{crop_params_by_scene[scene_idx]['x_start']}:{crop_params_by_scene[scene_idx]['x_end']}]")

                    if crop_params_by_scene:
                        logger.info(f"Loaded per-scene crop coordinates for {len(crop_params_by_scene)} scene(s) from file_list CSV")
            except Exception as e:
                logger.warning(f"Failed to load crop coordinates from file_list CSV: {e}")

        # If no per-scene coords loaded, check for single coords in params (legacy support)
        if not crop_params_by_scene:
            crop_x_min = params.get("crop_x_min", params.get("crop_x_start", ""))
            crop_x_max = params.get("crop_x_max", params.get("crop_x_end", ""))
            crop_y_min = params.get("crop_y_min", params.get("crop_y_start", ""))
            crop_y_max = params.get("crop_y_max", params.get("crop_y_end", ""))
            crop_z_min = params.get("crop_z_min", "")
            crop_z_max = params.get("crop_z_max", "")

            has_explicit_coords = all([
                crop_x_min not in ("", None),
                crop_x_max not in ("", None),
                crop_y_min not in ("", None),
                crop_y_max not in ("", None),
            ])

            if has_explicit_coords:
                crop_params = {
                    'x_start': int(crop_x_min),
                    'x_end': int(crop_x_max),
                    'y_start': int(crop_y_min),
                    'y_end': int(crop_y_max),
                    'z_start': int(crop_z_min) if crop_z_min not in ("", None) else 0,
                    'z_end': int(crop_z_max) if crop_z_max not in ("", None) else dims.Z,
                }
                logger.info(f"Crop enabled (pre-calculated): Z[{crop_params['z_start']}:{crop_params['z_end']}], "
                           f"Y[{crop_params['y_start']}:{crop_params['y_end']}], X[{crop_params['x_start']}:{crop_params['x_end']}]")
            else:
                # Calculate crop coordinates automatically using ROI detection
                logger.info("Crop enabled but no coordinates provided - calculating automatically...")
                crop_percentage = int(params.get("crop_percentage", 20))
                crop_xy_only = str(params.get("crop_xy_only", "True")).lower() in ("true", "1", "yes")
                crop_roi_channel = int(params.get("crop_roi_channel", 0))
                crop_timepoint = int(params.get("crop_timepoint", 0))

                try:
                    from .crop import calculate_test_crop_coords

                    ref_scene = scene_indices[0] if scene_indices else 0
                    logger.info(f"Loading reference volume for crop calculation (scene={ref_scene}, ch={crop_roi_channel}, tp={crop_timepoint})...")

                    if is_remote_nd2:
                        with RemoteND2Reader(raw_path_str) as reader:
                            ref_volume = reader.read_zstack(t=crop_timepoint, c=crop_roi_channel)
                    else:
                        if num_scenes > 1:
                            img.set_scene(ref_scene)
                        ref_volume = img.get_image_dask_data("ZYX", C=crop_roi_channel, T=crop_timepoint).compute()

                    crop_coords, orig_dims, cropped_dims = calculate_test_crop_coords(
                        ref_volume,
                        crop_percentage=crop_percentage,
                        crop_xy_only=crop_xy_only,
                        params=params
                    )

                    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                    crop_params = {
                        'x_start': x_min,
                        'x_end': x_max,
                        'y_start': y_min,
                        'y_end': y_max,
                        'z_start': z_min,
                        'z_end': z_max,
                    }

                    logger.info(f"Crop calculated ({crop_percentage}% of ROI): Z[{z_min}:{z_max}], Y[{y_min}:{y_max}], X[{x_min}:{x_max}]")
                    logger.info(f"Volume reduction: {orig_dims} -> {cropped_dims}")

                except Exception as e:
                    logger.error(f"Failed to calculate crop coordinates: {e}")
                    logger.warning("Falling back to full volume (no cropping)")
                    crop_enabled = False
                    crop_params = {}

    logger.info(f"Multithreaded extraction: {max_workers} workers, skip_if_exists={skip_if_exists}, debug_mode={debug_mode}")

    # Parse timepoint range parameter (CRITICAL FIX)
    from .denoise import parse_timepoint_range
    tp_range_str = params.get("tp_range", "")
    tp_range = parse_timepoint_range(tp_range_str)

    if tp_range:
        # Filter to specified timepoint range (1-based input, convert to 0-based indices)
        timepoints = list(range(tp_range[0] - 1, tp_range[1]))
        logger.info(f"[OK] Timepoint filtering: tp_range='{tp_range_str}' -> Processing 0-based indices {timepoints} ({len(timepoints)} timepoint(s))")
        if debug_mode:
            logger.info(f"[DEBUG] tp_range parsed: {tp_range} (1-based inclusive from user)")
            logger.info(f"[DEBUG] timepoints list (0-based for BioImage): {timepoints}")
            logger.info(f"[DEBUG] Output filenames will use T{timepoints[0]+1:04d} to T{timepoints[-1]+1:04d}")
    else:
        # No timepoint range specified - process ALL timepoints
        timepoints = list(range(num_timepoints))
        logger.info(f"[!] No tp_range specified -> Processing ALL {num_timepoints} timepoint(s): {timepoints}")

    # Parse channel selection parameter (CRITICAL FIX)
    channels_str = params.get("channels_to_process", "all").strip()

    if channels_str.lower() == "all":
        # Process all channels
        channels = list(range(num_channels))
        logger.info(f"[OK] Channel filtering: channels_to_process='all' -> Processing all channels {channels} ({num_channels} channel(s))")
    elif channels_str:
        # Parse comma-separated channel indices
        try:
            channels = [int(c.strip()) for c in channels_str.split(",") if c.strip()]
            # Validate channel indices
            channels = [c for c in channels if 0 <= c < num_channels]
            logger.info(f"[OK] Channel filtering: channels_to_process='{channels_str}' -> Processing channels {channels} ({len(channels)} channel(s))")
            if debug_mode:
                logger.info(f"[DEBUG] channels parsed from '{channels_str}': {channels}")
        except ValueError as e:
            logger.warning(f"[!] Invalid channels_to_process='{channels_str}', defaulting to all channels: {e}")
            channels = list(range(num_channels))
    else:
        # Empty or missing - process all channels
        channels = list(range(num_channels))
        logger.info(f"[!] No channels_to_process specified -> Processing ALL {num_channels} channel(s): {channels}")

    if debug_mode:
        logger.info(f"[DEBUG] File has {num_timepoints} total timepoints, filtering to: {timepoints}")
        logger.info(f"[DEBUG] File has {num_channels} total channels, filtering to: {channels}")

    # Build list of all (scene, channel, timepoint) tasks using FILTERED lists
    # Pre-filter to skip existing outputs BEFORE downloading (much more efficient)
    all_tasks = []
    tasks = []
    skipped_existing = 0

    for scene_idx in scene_indices:
        for ch in channels:  # ← FIXED: Use filtered channels
            for tp in timepoints:  # ← FIXED: Use filtered timepoints
                all_tasks.append((scene_idx, ch, tp))

                # Check if output already exists (pre-filter)
                if skip_if_exists:
                    scene_folder = output_dir / f"{raw_path_stem}_S{scene_idx}"
                    output_file = scene_folder / f"{raw_path_stem}_S{scene_idx}_C{ch}_T{tp+1:04d}.tif"
                    if output_file.exists():
                        skipped_existing += 1
                        continue  # Skip this task - output already exists

                tasks.append((scene_idx, ch, tp))

    total_possible = len(all_tasks)
    total_tasks = len(tasks)

    if skipped_existing > 0:
        logger.info(f"[SKIP] Pre-filtered {skipped_existing}/{total_possible} tasks (outputs already exist)")

    logger.info(f"[OK] Total tasks to process: {total_tasks} (scenes={len(scene_indices)}, channels={len(channels)}, timepoints={len(timepoints)})")

    if debug_mode:
        logger.info(f"[DEBUG] Task breakdown: {len(scene_indices)} scenes x {len(channels)} channels x {len(timepoints)} timepoints = {total_tasks} tasks")
        logger.info(f"[DEBUG] First few tasks: {tasks[:min(5, len(tasks))]}")

    # Early return if all tasks were skipped (all outputs exist)
    if total_tasks == 0:
        logger.info(f"[COMPLETE] All {total_possible} outputs already exist - nothing to do")
        return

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

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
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
                    # Use per-scene crop_params if available, else default crop_params
                    crop_params=crop_params_by_scene.get(scene_idx, crop_params),
                    apply_offset=apply_offset,
                    br_image=br_image,
                    skip_if_exists=skip_if_exists,
                    debug_mode=debug_mode,
                    # ND2 optimization: use RemoteND2Reader with parallel threads
                    use_nd2_reader_local=use_nd2_reader_local,
                    nd2_reader_threads=nd2_reader_threads,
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
                        # Periodic memory cleanup every 10 files
                        gc.collect()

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
        logger.error(f"[X] Extraction incomplete: {len(missing_files)} file(s) missing out of {total_tasks}")
        logger.error("Missing files:")
        for scene_idx, ch, tp, filename in missing_files[:10]:  # Show first 10
            logger.error(f"  - {filename} (scene={scene_idx}, ch={ch}, tp={tp})")
        if len(missing_files) > 10:
            logger.error(f"  ... and {len(missing_files) - 10} more")
        raise RuntimeError(f"Extraction failed: {len(missing_files)} file(s) missing. Check logs for details.")
    else:
        logger.info(f"[OK] Extraction complete: {len(scene_indices)} scene(s), {completed_count} files written, {skipped_count} skipped")
        logger.info(f"[OK] Validation passed: All {total_tasks} expected files exist")
