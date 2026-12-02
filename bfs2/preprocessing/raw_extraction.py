"""
Raw image extraction module.

Extracts scenes from ND2/CZI/TIF/OME-ZARR files to single-channel TIFF Z-stacks.
Used by both "Save Raw" and "Black Reference" operations.
"""

import contextlib
import functools
import gc
import logging
import math
import os
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from bioio import BioImage

from bfs2.io.czi_reader import CZIReader
from bfs2.io.remote_file_utils import (
    RemoteND2Reader,
    czi_url_needs_bioio_plugin,
    get_bioimage_kwargs,
    get_file_extension,
    nd2_readable_by_bioio,
)
from bfs2.utils.channel_naming import parse_channel_index
from bfs2.utils.memory import HOST_RAM_SAFE_FRACTION, get_available_memory

# Import cross-platform path utilities
from bfs2.utils.path_utils import (
    is_url_path,
    safe_path_exists,
    scene_stem,
    win_safe_path,
)
from bfs2.utils.tiff_writer import (
    as_zyx_shape,
    first_incomplete_tiff,
    needs_bigtiff,
    tiff_series_shape,
    verified_existing_output,
)

from ..utils.debug_utils import PerformanceTimer, log_array_operation, log_file_io, log_step

logger = logging.getLogger(__name__)

# Module-level metadata cache to avoid reloading for same file
# Key: file path, Value: dict with dims, num_scenes, num_channels, num_timepoints, num_z
_METADATA_CACHE: dict[str, dict[str, Any]] = {}

# Subblock-cache size (MB) for CZI readers in the extraction path.
#
# Deliberately far below CZIReader's 64 MB default. Extraction is single-pass —
# every subblock is read exactly once — so the cache never gets a hit here, and
# on a remote file its only effect is to starve the parked-reader pool, which is
# bounded by cache memory (_REMOTE_POOL_MAX_MB in bfs2.io.czi_reader). At 64 MB
# only 16 readers park, so an extraction driving ~96 concurrent readers
# (extraction_read_workers x nd2_reader_threads) re-opened most of them every
# cycle and kept paying the subblock-directory parse the pool exists to avoid;
# at 8 MB the pool holds 128 and steady-state reopens drop to zero. Interactive
# paths that re-read the same stack keep the larger default, where the cache
# does earn its memory.
_CZI_EXTRACTION_CACHE_MB = 8

# Target total read threads (outer read workers x inner threads per read).
#
# Local storage tolerates deep oversubscription; a remote object store does not.
# Benchmarked against an S3 CZI with scripts/bench_czi_reader.py, best and median
# of 3 per shape (666 MB z-stack, raw parallel HTTP ceiling 767 MB/s):
#
#     4 x 8 =  32 threads   best  7.69s  median  8.05s  -> 331 MB/s median
#     8 x 8 =  64 threads   best  8.36s  median 39.51s  -> 135 MB/s median
#    12 x 8 =  96 threads   best 29.34s  median 41.65s  -> 192 MB/s median
#
# 32 is the only shape whose best and median agree, i.e. the only one that is
# reproducible; past it the medians collapse, consistent with object-store
# throttling or TCP contention from oversubscription. The old flat target of 96
# was the worst shape measured. Local keeps 96 — it was never the problem, and
# there is no measurement suggesting otherwise.
_LOCAL_TOTAL_READ_THREADS = 96
_REMOTE_TOTAL_READ_THREADS = 32

# Outer read workers for remote reads, capped to the measured optimum.
#
# io_workers is a user-facing knob tuned for local storage, and left uncapped it
# walks both remote readers off their best shape. Measured with
# scripts/bench_{czi,nd2}_reader.py, best of 3, "% of raw" against that run's
# own parallel-HTTP ceiling:
#
#   remote CZI   io_workers=4  -> 4 x 8   427 MB/s  49% of raw
#                io_workers=12 -> 4 x 8   340 MB/s  39%   (uncapped: 12 x 2)
#   remote ND2    4 x 8  191 MB/s     8 x 8  171     (best of 5)
#                 8 x 16 170          16 x 8 169
#
# Re-measured after the transport and double-fetch fixes, which together moved
# remote ND2 from ~54 to ~191 MB/s: 4 x 8 is STILL the optimum, so this cap did
# not need revising. Worth stating because the constant was first derived
# against a broken transport and could easily have gone stale without anyone
# noticing.
#
# An earlier revision carved ND2 out of this with its own pinned inner count and
# an outer cap of 1. That carve-out came from a BROKEN benchmark: the harness
# fetched a fixed 512 MB span, so every stream width past 32 silently measured
# 32-way concurrency and wide shapes looked like they gained nothing.
#
# Where the remote readers actually sit now: ND2's 191 MB/s is DECODED
# single-channel, and a single-channel read of an interleaved file pulls all
# four components, so it moves ~764 MB/s on the wire against a ~900 MB/s
# parallel-HTTP ceiling — about 84% of achievable, with the 4x being a property
# of the format rather than of this shape. Extraction of all channels goes
# through the multichannel path, which fetches each chunk once, so it does not
# pay that 4x at all.
_REMOTE_MAX_READ_WORKERS = 4


def cap_remote_read_workers(read_workers: int, *, use_czi_reader: bool, use_nd2_reader: bool) -> int:
    """Clamp outer read workers to the measured remote optimum.

    Keyed on the reader actually in use, not the file extension: a gs:// CZI
    reads through BioImage, not CZIReader, so the CZIReader measurement does not
    apply to it. Generic remote BioImage paths (remote .tif, OME-Zarr, and
    plugin-backed CZI) are deliberately left alone — nobody has measured them,
    and guessing a cap there could slow a path this change never examined.

    Only ever reduces, so a caller asking for fewer workers than the cap keeps
    the smaller number.
    """
    if use_nd2_reader or use_czi_reader:
        return max(1, min(read_workers, _REMOTE_MAX_READ_WORKERS))
    return read_workers


def total_read_thread_target(is_remote: bool) -> int:
    """Total read threads to spread across outer workers x inner threads."""
    return _REMOTE_TOTAL_READ_THREADS if is_remote else _LOCAL_TOTAL_READ_THREADS


def derive_reader_threads(read_workers: int, *, is_remote: bool, cap: int = 8) -> int:
    """Inner threads per read, so outer x inner lands near the target.

    Capped at *cap* to avoid per-file seek contention, and floored at 1 so a
    large outer count never disables inner parallelism entirely.
    """
    target = total_read_thread_target(is_remote)
    return min(cap, max(1, target // max(1, read_workers)))


def use_tuned_read_workers(*, is_czi: bool, use_czi_reader: bool, use_parallel_reader: bool) -> bool:
    """Whether max_workers should be the RAM-aware count rather than io_workers.

    Plugin-backed CZI (gs://, az://) reads through BioImage, so it is not a
    parallel-reader path and gets no inner thread split — but each worker still
    holds a full Z-stack, so dropping it to the untuned io_workers is how a
    large-volume remote extraction runs out of memory.

    Both worker-selection sites in extract_scenes_to_tiff must agree; they did
    not, which is the bug this exists to prevent recurring.
    """
    return use_parallel_reader or (is_czi and not use_czi_reader)


def get_cached_metadata(file_path: str) -> dict[str, Any] | None:
    """Get cached metadata for a file if available."""
    return _METADATA_CACHE.get(file_path)


def cache_metadata(file_path: str, metadata: dict[str, Any]) -> None:
    """Cache metadata for a file."""
    _METADATA_CACHE[file_path] = metadata


def clear_metadata_cache() -> None:
    """Clear the metadata cache."""
    _METADATA_CACHE.clear()


def _auto_tune_extraction_concurrency(
    read_workers: int,
    reader_threads: int,
    write_buffer: int,
    *,
    height: int,
    width: int,
    num_z: int,
    num_channels: int,
    itemsize: int,
    available_bytes: int,
    concurrent_extractions: int = 1,
    safe_fraction: float = HOST_RAM_SAFE_FRACTION,
    is_remote: bool = False,
) -> tuple[int, int, int]:
    """Reduce extraction concurrency so projected peak RAM fits available memory.

    The defaults assume a single large-RAM workstation. In headless batch mode
    multiple files extract concurrently, each with its own read workers and
    multi-GB write buffer, so the aggregate peak can exceed physical RAM and
    trigger MemoryError. This caps the per-file read workers, inner threads, and
    write buffer to fit a safe fraction of currently-available memory, divided by
    the number of files running at once.

    Only ever *reduces* the inputs; floors at read_workers>=1, reader_threads>=1,
    write_buffer>=1. Returns inputs unchanged when memory cannot be determined or
    dimensions are unusable.

    Returns:
        (read_workers, reader_threads, write_buffer) — possibly reduced.
    """
    single_channel_zstack = height * width * num_z * itemsize
    if available_bytes <= 0 or single_channel_zstack <= 0:
        return read_workers, reader_threads, write_buffer

    # Multichannel read pre-allocates one output array per channel for all Z.
    per_read_worker = single_channel_zstack * max(num_channels, 1)
    budget = int(available_bytes * safe_fraction / max(concurrent_extractions, 1))

    # Cap the write buffer to roughly half the budget (each buffered item is a
    # single-channel z-stack), then spend the remainder on read workers.
    tuned_write_buffer = max(1, min(write_buffer, (budget // 2) // single_channel_zstack))
    remaining = budget - tuned_write_buffer * single_channel_zstack
    tuned_read_workers = max(1, min(read_workers, remaining // per_read_worker))

    # Keep inner threads consistent with the (possibly reduced) worker count,
    # never exceeding the caller's value. Remote reads target a lower total.
    tuned_reader_threads = min(reader_threads, derive_reader_threads(tuned_read_workers, is_remote=is_remote))

    return tuned_read_workers, tuned_reader_threads, tuned_write_buffer


def _tune_extraction_for_dims(
    dims: Any,
    *,
    num_z: int,
    num_channels: int,
    read_workers: int,
    reader_threads: int,
    write_buffer: int,
    concurrent_extractions: int = 1,
    is_remote: bool = False,
) -> tuple[int, int, int]:
    """Resolve RAM-aware extraction concurrency for a file's dimensions.

    Reads frame size from ``dims`` (supports both ``SimpleDims`` with .Y/.X and
    BioImage-style dims), queries currently-available system memory, and returns
    the possibly-reduced ``(read_workers, reader_threads, write_buffer)``. Logs an
    INFO line when it down-tunes so the slowdown is visible.
    """
    itemsize = int(getattr(dims, "itemsize", 2)) or 2  # ND2/CZI are uint16 -> 2 bytes
    height = int(getattr(dims, "Y", 0)) or int(getattr(dims, "height", 0))
    width = int(getattr(dims, "X", 0)) or int(getattr(dims, "width", 0))
    available_bytes = get_available_memory(gpu=False)

    tuned = _auto_tune_extraction_concurrency(
        read_workers,
        reader_threads,
        write_buffer,
        height=height,
        width=width,
        num_z=num_z,
        num_channels=num_channels,
        itemsize=itemsize,
        available_bytes=available_bytes,
        concurrent_extractions=concurrent_extractions,
        is_remote=is_remote,
    )
    if tuned != (read_workers, reader_threads, write_buffer):
        logger.info(
            "Auto-tuned extraction concurrency to fit RAM "
            f"(avail={available_bytes / 1024**3:.0f} GB, concurrent_files={concurrent_extractions}): "
            f"read_workers {read_workers}->{tuned[0]}, "
            f"reader_threads {reader_threads}->{tuned[1]}, "
            f"write_buffer {write_buffer}->{tuned[2]}"
        )
    return tuned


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
        indices = [int(s.strip()) for s in scene_str.split(",")]
        # Filter out invalid indices
        return [i for i in indices if 0 <= i < num_scenes]
    except ValueError:
        logger.warning(f"Invalid scene selection '{scene_str}', defaulting to all scenes")
        return list(range(num_scenes))


def _resolve_channels_to_process(channels_str: Any, num_channels: int, debug_mode: bool = False) -> list[int]:
    """Resolve the ``channels_to_process`` value into a list of channel indices.

    Disambiguates an explicit empty UI selection from a missing config value:
      * ``"none"`` -> ``[]`` — explicit empty selection: process NO channels.
      * ``"all"`` / ``""`` / missing -> ``list(range(num_channels))`` — the
        default, preserving the CLI/CSV "missing == all" contract.
      * ``"0,2"`` -> ``[0, 2]`` — parsed and validated against ``num_channels``.
      * unparseable -> all channels (with a warning), matching prior behavior.
    """
    # Reserve the empty-selection sentinel for the literal string "none" only.
    # A missing value (Python ``None``) means "missing == all", and must not
    # collapse to ``str(None) == "None" -> "none"`` and silently process nothing.
    if channels_str is None:
        channels = list(range(num_channels))
        logger.info(f"[!] No channels_to_process specified -> Processing ALL {num_channels} channel(s): {channels}")
        return channels

    channels_str = str(channels_str).strip().strip("[]")

    if channels_str.lower() == "none":
        logger.info(
            "[OK] Channel filtering: channels_to_process='none' -> Processing NO channels (explicit empty selection)"
        )
        return []
    if channels_str.lower() == "all":
        channels = list(range(num_channels))
        logger.info(
            f"[OK] Channel filtering: channels_to_process='all' -> Processing all channels {channels} ({num_channels} channel(s))"
        )
        return channels
    if channels_str:
        try:
            channels = [int(c.strip()) for c in channels_str.split(",") if c.strip()]
            channels = [c for c in channels if 0 <= c < num_channels]
            # A non-empty spec that yields no valid in-range channels is a
            # malformed/out-of-range selection, not an explicit empty one:
            # fall back to all channels rather than processing nothing.
            if not channels:
                logger.warning(
                    f"[!] channels_to_process='{channels_str}' has no valid in-range channels "
                    f"(0..{num_channels - 1}); defaulting to all channels"
                )
                return list(range(num_channels))
            logger.info(
                f"[OK] Channel filtering: channels_to_process='{channels_str}' -> Processing channels {channels} ({len(channels)} channel(s))"
            )
            if debug_mode:
                logger.info(f"[DEBUG] channels parsed from '{channels_str}': {channels}")
            return channels
        except ValueError as e:
            logger.warning(f"[!] Invalid channels_to_process='{channels_str}', defaulting to all channels: {e}")
            return list(range(num_channels))

    channels = list(range(num_channels))
    logger.info(f"[!] No channels_to_process specified -> Processing ALL {num_channels} channel(s): {channels}")
    return channels


def _resolve_channel_br(
    br_image: "np.ndarray | dict[int, np.ndarray] | None",
    ch: int,
) -> np.ndarray | None:
    """Resolve the black-reference image to subtract for channel ``ch``.

    ``br_image`` may be either:
      * ``None`` — no black-reference subtraction.
      * a single ``np.ndarray`` — legacy single-channel behaviour, applied as-is
        (only correct when one channel is extracted).
      * a ``dict[int, np.ndarray]`` keyed by channel index — the correct
        multi-channel behaviour, where each channel gets its OWN dark-frame.

    Returns the per-channel BR array, or ``None`` when there is no BR for this
    channel (missing dict key) or no BR at all.
    """
    if br_image is None:
        return None
    if isinstance(br_image, dict):
        return br_image.get(ch)
    return br_image


#: Planes per int32 temporary when correcting a stack. The offset/BR arithmetic is per
#: voxel, so correcting slab by slab gives the same result at ~2 bytes per voxel instead
#: of the 6-8 a whole-stack int32 copy took.
_CORRECTION_SLAB_PLANES = 16


def _correct_zstack(z_stack: np.ndarray, correction) -> np.ndarray:
    """``clip(int32(z_stack) - correction, 0, 65535)`` as uint16, one int32 slab at a time.

    ``correction`` is a fixed offset or a black-reference array broadcast against each
    plane (a per-plane (Z, Y, X) reference is sliced with the stack). A writable uint16
    stack is corrected in place.
    """
    n_z = int(z_stack.shape[0]) if z_stack.ndim >= 3 else 1
    per_plane = isinstance(correction, np.ndarray) and correction.ndim == z_stack.ndim and correction.shape[0] == n_z
    if z_stack.ndim < 3:
        z_stack_32 = z_stack.astype(np.int32)
        z_stack_32 -= correction
        np.clip(z_stack_32, 0, 65535, out=z_stack_32)
        return z_stack_32.astype(np.uint16)
    out = z_stack if (z_stack.dtype == np.uint16 and z_stack.flags.writeable) else np.empty(z_stack.shape, np.uint16)
    for z0 in range(0, n_z, _CORRECTION_SLAB_PLANES):
        z1 = min(n_z, z0 + _CORRECTION_SLAB_PLANES)
        slab = z_stack[z0:z1].astype(np.int32)
        slab -= correction[z0:z1] if per_plane else correction
        np.clip(slab, 0, 65535, out=slab)
        out[z0:z1] = slab
    return out


def _read_and_correct_zstack(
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
    br_image: "np.ndarray | dict[int, np.ndarray] | None",
    skip_if_exists: bool,
    debug_mode: bool = False,
    use_nd2_reader_local: bool = True,
    nd2_reader_threads: int = 8,
) -> tuple[Path, np.ndarray | None, bool]:
    """Read and correct a single Z-stack. Does NOT write TIFF.

    Returns
    -------
    tuple[Path, np.ndarray | None, bool]
        (output_file_path, z_stack_or_None, was_skipped)
    """
    log_step(f"Extracting S{scene_idx}_C{ch}_T{tp + 1:04d}", debug_mode)

    # Create scene subfolder
    scene_folder = output_dir / f"{raw_path_stem}_S{scene_idx}"
    scene_folder.mkdir(parents=True, exist_ok=True)

    # Output file path
    output_file = scene_folder / f"{raw_path_stem}_S{scene_idx}_C{ch}_T{tp + 1:04d}.tif"

    # Skip if exists and skip_if_exists is enabled (and the file is a finished stack)
    if skip_if_exists and verified_existing_output(output_file):
        logger.debug(f"Skipping (exists): {output_file.name}")
        return (output_file, None, True)

    # Determine file type and optimal reader
    file_ext = get_file_extension(raw_path_str)
    is_nd2 = file_ext == "nd2"
    is_czi = file_ext == "czi"
    is_remote = is_url_path(raw_path_str)
    use_nd2_reader = is_nd2 and (is_remote or use_nd2_reader_local)
    # libCZI streams local paths and http(s); CZIReader presigns s3:// to https.
    # Other remote schemes (gs://) must go through BioImage + the opt-in
    # bioio-czi plugin, which raises an actionable ImportError when the extra
    # is missing (see #591).
    use_czi_reader = is_czi and not czi_url_needs_bioio_plugin(raw_path_str)

    # Get Z-stack for this channel/timepoint
    t_start = time.time()
    log_step(f"Loading Z-stack data for S{scene_idx}_C{ch}_T{tp + 1:04d}", debug_mode)

    # Build crop tuple if enabled (shared by ND2 and CZI readers)
    read_crop = None
    if crop_enabled and crop_params:
        z_start = crop_params.get("z_start", 0)
        z_end = crop_params.get("z_end")
        y_start = crop_params.get("y_start", 0)
        y_end = crop_params.get("y_end")
        x_start = crop_params.get("x_start", 0)
        x_end = crop_params.get("x_end")
        if z_end is not None and y_end is not None and x_end is not None:
            read_crop = (z_start, z_end, y_start, y_end, x_start, x_end)
            logger.info(
                f"[CROP_OPT] Using 3D crop for read_zstack: Z[{z_start}:{z_end}], Y[{y_start}:{y_end}], X[{x_start}:{x_end}]"
            )
        else:
            logger.warning(
                f"[CROP_OPT] Crop params incomplete - z_end={z_end}, y_end={y_end}, x_end={x_end}. Reading full volume."
            )

    img = None
    try:
        if use_nd2_reader:
            reader_type = "remote" if is_remote else "local"
            log_step(f"Using RemoteND2Reader ({reader_type}, {nd2_reader_threads} threads): {raw_path_str}", debug_mode)
            with RemoteND2Reader(raw_path_str) as reader:
                z_stack = reader.read_zstack(t=tp, c=ch, s=scene_idx, max_workers=nd2_reader_threads, crop=read_crop)
        elif use_czi_reader:
            log_step(f"Using CZIReader ({nd2_reader_threads} threads): {raw_path_str}", debug_mode)
            with CZIReader(raw_path_str, cache_size_mb=_CZI_EXTRACTION_CACHE_MB) as reader:
                z_stack = reader.read_zstack(t=tp, c=ch, s=scene_idx, max_workers=nd2_reader_threads, crop=read_crop)
        else:
            log_step(f"Opening BioImage for thread: {raw_path_str}", debug_mode)
            remote_kwargs = get_bioimage_kwargs(raw_path_str)
            img = BioImage(raw_path_str, **remote_kwargs)
            if num_scenes > 1:
                log_step(f"Setting scene to {scene_idx}", debug_mode)
                img.set_scene(scene_idx)
            z_stack = img.get_image_dask_data("ZYX", C=ch, T=tp).compute()
    finally:
        if img is not None:
            try:
                del img
            except Exception:
                pass

    log_array_operation(
        f"Loaded Z-stack S{scene_idx}_C{ch}_T{tp + 1:04d}",
        z_stack.shape,
        str(z_stack.dtype),
        time.time() - t_start,
        debug_mode,
    )

    # Apply crop if enabled
    if crop_enabled and crop_params:
        expected_z = crop_params.get("z_end", z_stack.shape[0]) - crop_params.get("z_start", 0)
        expected_y = crop_params.get("y_end", z_stack.shape[1]) - crop_params.get("y_start", 0)
        expected_x = crop_params.get("x_end", z_stack.shape[2]) - crop_params.get("x_start", 0)

        already_cropped = (
            z_stack.shape[0] == expected_z and z_stack.shape[1] == expected_y and z_stack.shape[2] == expected_x
        )

        if already_cropped:
            log_step(f"Crop already applied during read for S{scene_idx}_C{ch}_T{tp + 1:04d}", debug_mode)
        else:
            t_start = time.time()
            log_step(f"Applying crop to S{scene_idx}_C{ch}_T{tp + 1:04d}", debug_mode)
            z_start = crop_params.get("z_start", 0)
            z_end = crop_params.get("z_end", z_stack.shape[0])
            original_z_stack = z_stack
            z_stack = z_stack[
                z_start:z_end,
                crop_params["y_start"] : crop_params["y_end"],
                crop_params["x_start"] : crop_params["x_end"],
            ].copy()
            del original_z_stack
            log_array_operation(
                f"Cropped S{scene_idx}_C{ch}_T{tp + 1:04d}",
                z_stack.shape,
                str(z_stack.dtype),
                time.time() - t_start,
                debug_mode,
            )

    # Apply corrections
    t_start = time.time()
    if apply_offset is not None:
        log_step(f"Applying fixed offset ({apply_offset}) to S{scene_idx}_C{ch}_T{tp + 1:04d}", debug_mode)
        z_stack = _correct_zstack(z_stack, apply_offset)
        log_array_operation(
            f"Offset-corrected S{scene_idx}_C{ch}_T{tp + 1:04d}",
            z_stack.shape,
            str(z_stack.dtype),
            time.time() - t_start,
            debug_mode,
        )
    elif _resolve_channel_br(br_image, ch) is not None:
        ch_br = _resolve_channel_br(br_image, ch)
        log_step(f"Applying BR subtraction to S{scene_idx}_C{ch}_T{tp + 1:04d}", debug_mode)
        z_stack = _correct_zstack(z_stack, ch_br)
        log_array_operation(
            f"BR-corrected S{scene_idx}_C{ch}_T{tp + 1:04d}",
            z_stack.shape,
            str(z_stack.dtype),
            time.time() - t_start,
            debug_mode,
        )
    else:
        z_stack = z_stack.astype(np.uint16, copy=True)

    return (output_file, z_stack, False)


def _write_tiff(output_file: Path, z_stack: np.ndarray, debug_mode: bool = False) -> None:
    """Write a Z-stack to TIFF file with zstd compression."""
    t_start = time.time()
    log_step(f"Writing TIFF for {output_file.stem}", debug_mode)
    # Ensure C-contiguous layout (tifffile/zstd compression requires it)
    if not z_stack.flags["C_CONTIGUOUS"]:
        z_stack = np.ascontiguousarray(z_stack)
    tifffile.imwrite(
        win_safe_path(output_file),
        z_stack,
        bigtiff=True,
        compression="zstd",
        compressionargs={"level": 3},
        metadata={"axes": "ZYX"},
    )
    if debug_mode:
        file_size_mb = output_file.stat().st_size / (1024**2)
        log_file_io("Wrote", output_file, file_size_mb, time.time() - t_start, debug_mode)


# Sentinel for write queue shutdown
_WRITE_SENTINEL = None


def _tiff_write_consumer(
    write_queue: queue.Queue,
    debug_mode: bool = False,
) -> int:
    """Consumer thread: pulls (output_file, z_stack) from queue and writes TIFFs.

    Returns number of files written. Stops when it receives _WRITE_SENTINEL.
    """
    files_written = 0
    while True:
        item = write_queue.get()
        if item is _WRITE_SENTINEL:
            write_queue.task_done()
            break
        output_file, z_stack = item
        try:
            _write_tiff(output_file, z_stack, debug_mode)
            files_written += 1
        except Exception as e:
            logger.error(f"Write failed for {output_file}: {e}")
        finally:
            del z_stack
            write_queue.task_done()
    return files_written


class _PlaneSink:
    """Writes one (Z, Y, X) uint16 stack from slabs pushed in z order, on its own thread.

    The file is byte-identical to ``_write_tiff`` of the stacked array: one ``TiffWriter.write``
    over the planes with the same arguments. It is written beside the output and renamed into
    place when complete, so an interrupted stream never leaves a truncated stack under the
    final name (which skip-if-exists would then keep).
    """

    def __init__(self, path: Path, shape: tuple[int, int, int], depth: int = 2) -> None:
        self.path = Path(path)
        self.tmp = self.path.with_name(f".{self.path.name}.partial")
        self.shape = shape
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, depth))
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name=f"plane_sink_{self.path.stem}", daemon=True)
        self._thread.start()

    def _planes(self):
        while True:
            slab = self._queue.get()
            if slab is None:
                return
            yield from slab

    def _run(self) -> None:
        try:
            with tifffile.TiffWriter(win_safe_path(self.tmp), bigtiff=True) as tw:
                tw.write(
                    self._planes(),
                    shape=self.shape,
                    dtype=np.uint16,
                    compression="zstd",
                    compressionargs={"level": 3},
                    metadata={"axes": "ZYX"},
                )
        except BaseException as exc:  # noqa: BLE001 - re-raised by close()
            self._error = exc
            while True:  # unblock the producer
                try:
                    if self._queue.get(timeout=0.1) is None:
                        break
                except queue.Empty:
                    if not self._thread.is_alive():
                        break

    def push(self, slab: np.ndarray) -> None:
        if self._error is not None:
            raise RuntimeError(f"writing {self.path.name} failed: {self._error}") from self._error
        self._queue.put(np.ascontiguousarray(slab, dtype=np.uint16))

    def close(self, *, keep: bool = True) -> None:
        self._queue.put(None)
        self._thread.join()
        if self._error is not None or not keep:
            self.tmp.unlink(missing_ok=True)
            if self._error is not None:
                raise RuntimeError(f"writing {self.path.name} failed: {self._error}") from self._error
            return
        os.replace(win_safe_path(self.tmp), win_safe_path(self.path))


def _extraction_stream_planes(
    *,
    height: int,
    width: int,
    num_z: int,
    num_channels: int,
    read_workers: int,
    available_bytes: int,
    concurrent_extractions: int = 1,
) -> int | None:
    """Planes per slab when one task's stacks cannot be held whole, else None (read them whole).

    A whole-stack task holds its stacks while reading plus one queued for writing, so it
    streams when even ``2 x stacks`` exceed the budget ``_auto_tune_extraction_concurrency``
    sizes against. A slab holds the read planes, their int32 correction and the sink's queue.
    """
    plane = int(height) * int(width) * 2
    if plane <= 0 or available_bytes <= 0 or num_z < _STREAM_MIN_PLANES:
        return None
    budget = int(available_bytes * HOST_RAM_SAFE_FRACTION / max(concurrent_extractions, 1))
    if 2 * plane * int(num_z) * max(1, num_channels) <= budget:
        return None
    per_worker = budget // max(1, read_workers)
    return max(1, per_worker // (plane * max(1, num_channels) * 6))


#: A stack of 3 or 4 planes is written as one RGB-style page, which a plane-by-plane
#: writer cannot reproduce; such stacks never need streaming.
_STREAM_MIN_PLANES = 5


def _read_crop_volumes(
    readers: contextlib.ExitStack,
    *,
    open_reader: Callable[[], Any] | None,
    open_bioimage: Callable[[contextlib.ExitStack], Any] | None,
    t: int,
    roi_channel: int,
    extra_channels: list[int],
    scene: int,
    read_kwargs: dict[str, Any] | None = None,
) -> tuple[Any, list[Any], list[int]]:
    """The crop-detection stacks of one (t, scene): the ROI channel, the Z-detect extras and the extras that loaded.

    Read whole, as before, when detecting on them fits the host-RAM budget;
    otherwise returned as :class:`~bfs2.io.zslab_source.ZSlabSource` s over the
    reader, which ``readers`` keeps open until detection is done. Either way an
    extra channel that cannot be read is skipped with a warning (a source reads
    its first plane up front, so a bad channel still fails here).
    """
    from bfs2.io.zslab_source import dask_zslab_source, reader_zslab_source

    from .crop import crop_stack_streamable_dtype, crop_stack_streams

    n_volumes = 1 + len(extra_channels)
    kwargs = read_kwargs or {}
    if open_reader is not None:
        reader = readers.enter_context(open_reader())
        plane = reader.scene_shape(scene) if hasattr(reader, "scene_shape") else (reader.height, reader.width)
        streams = crop_stack_streams((int(reader.num_z), int(plane[0]), int(plane[1])), n_volumes)

        def read(c: int) -> Any:
            if not streams:
                return reader.read_zstack(t=t, c=c, s=scene, **kwargs)
            source = reader_zslab_source(reader, t=t, c=c, s=scene, **kwargs)
            if not crop_stack_streamable_dtype(source.dtype):
                return reader.read_zstack(t=t, c=c, s=scene, **kwargs)
            source.read(0, 1)
            return source

    else:
        if open_bioimage is None:
            raise ValueError("_read_crop_volumes needs a reader or a BioImage")
        bio = open_bioimage(readers)

        def read(c: int) -> Any:
            data = bio.get_image_dask_data("ZYX", C=c, T=t)
            if not (crop_stack_streams(tuple(data.shape), n_volumes) and crop_stack_streamable_dtype(data.dtype)):
                return data.compute()
            source = dask_zslab_source(data)
            source.read(0, 1)
            return source

    ref_volume = read(roi_channel)
    if not isinstance(ref_volume, np.ndarray):
        logger.info(f"Crop detection reads its {ref_volume.shape} reference stack(s) in z-slabs (larger than RAM)")
    extras: list[Any] = []
    loaded: list[int] = []
    for c in extra_channels:
        try:
            extras.append(read(c))
            loaded.append(c)
        except Exception as exc:  # noqa: BLE001 — a bad extra channel never drops the primary crop
            logger.warning(f"crop Z-channel {c} read failed: {exc}")
    return ref_volume, extras, loaded


def _extract_streamed(
    raw_path_str: str,
    output_files: dict[int, Path],
    scene_idx: int,
    tp: int,
    num_scenes: int,
    crop_enabled: bool,
    crop_params: dict[str, int],
    apply_offset: int | None,
    br_image: "np.ndarray | dict[int, np.ndarray] | None",
    use_nd2_reader_local: bool,
    nd2_reader_threads: int,
    planes: int,
) -> bool:
    """Extract one timepoint's channels in z-slabs straight into their TIFFs.

    Returns False (nothing written) when the stack cannot be streamed exactly: an
    incomplete crop box, or a stack too shallow; the caller then reads it whole.
    """
    channels = list(output_files)
    file_ext = get_file_extension(raw_path_str)
    use_nd2_reader = file_ext == "nd2" and (is_url_path(raw_path_str) or use_nd2_reader_local)
    use_czi_reader = file_ext == "czi" and not czi_url_needs_bioio_plugin(raw_path_str)

    box = None
    if crop_enabled and crop_params:
        keys = ("z_start", "z_end", "y_start", "y_end", "x_start", "x_end")
        if crop_params.get("z_end") is None or crop_params.get("y_end") is None or crop_params.get("x_end") is None:
            return False
        box = tuple(int(crop_params.get(k, 0)) for k in keys)

    if apply_offset is None:
        for ch in channels:
            ch_br = _resolve_channel_br(br_image, ch)
            if ch_br is not None and ch_br.ndim == 3 and ch_br.shape[0] != 1:
                return False  # a per-plane reference is sliced with the whole stack

    def corrected(slab: np.ndarray, ch: int) -> np.ndarray:
        if apply_offset is not None:
            return _correct_zstack(slab, apply_offset)
        ch_br = _resolve_channel_br(br_image, ch)
        if ch_br is not None:
            return _correct_zstack(slab, ch_br)
        return slab.astype(np.uint16, copy=True)

    def run(read_slab, n_z: int, height: int, width: int) -> bool:
        z0, z1, y0, y1, x0, x1 = box if box is not None else (0, n_z, 0, height, 0, width)
        shape = (len(range(n_z)[z0:z1]), len(range(height)[y0:y1]), len(range(width)[x0:x1]))
        if shape[0] < _STREAM_MIN_PLANES:
            return False
        sinks = {ch: _PlaneSink(output_files[ch], shape) for ch in channels}
        ok = False
        try:
            start = range(n_z)[z0:z1].start
            for s0 in range(0, shape[0], planes):
                s1 = min(shape[0], s0 + planes)
                slabs = read_slab((start + s0, start + s1, y0, y1, x0, x1))
                for ch in channels:
                    sinks[ch].push(corrected(slabs[ch], ch))
            ok = True
        finally:
            errors = []
            for sink in sinks.values():
                try:
                    sink.close(keep=ok)
                except Exception as exc:  # noqa: BLE001 - report the first after closing all
                    errors.append(exc)
            if ok and errors:
                raise errors[0]
        return True

    if use_nd2_reader or use_czi_reader:
        reader_cm = (
            RemoteND2Reader(raw_path_str)
            if use_nd2_reader
            else CZIReader(raw_path_str, cache_size_mb=_CZI_EXTRACTION_CACHE_MB)
        )
        with reader_cm as reader:

            def read_slab(crop):
                if len(channels) == 1:
                    ch = channels[0]
                    return {ch: reader.read_zstack(t=tp, c=ch, s=scene_idx, max_workers=nd2_reader_threads, crop=crop)}
                return reader.read_zstack_multichannel(
                    t=tp, channels=channels, s=scene_idx, max_workers=nd2_reader_threads, crop=crop
                )

            # A multi-scene CZI's scenes differ in YX: the box is the scene's, not the reader's frame.
            plane = reader.scene_shape(scene_idx) if hasattr(reader, "scene_shape") else (reader.height, reader.width)
            return run(read_slab, int(reader.num_z), int(plane[0]), int(plane[1]))

    img = BioImage(raw_path_str, **get_bioimage_kwargs(raw_path_str))
    try:
        if num_scenes > 1:
            img.set_scene(scene_idx)
        lazy = {ch: img.get_image_dask_data("ZYX", C=ch, T=tp) for ch in channels}
        n_z, height, width = (int(d) for d in lazy[channels[0]].shape)

        def read_bioio(crop):
            z0, z1, y0, y1, x0, x1 = crop
            return {ch: np.asarray(lazy[ch][z0:z1, y0:y1, x0:x1].compute()) for ch in channels}

        return run(read_bioio, n_z, height, width)
    finally:
        del img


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
    br_image: "np.ndarray | dict[int, np.ndarray] | None",
    skip_if_exists: bool,
    debug_mode: bool = False,
    use_nd2_reader_local: bool = True,
    nd2_reader_threads: int = 8,
    write_queue: queue.Queue | None = None,
    stream_planes: int | None = None,
) -> tuple[str, bool]:
    """Worker function to extract a single (scene, channel, timepoint) combination.

    When write_queue is provided, the z_stack is put on the queue for async writing
    instead of writing synchronously. This decouples network reads from disk writes.
    With ``stream_planes`` (a stack too large to hold whole) the stack is read, corrected
    and written in slabs of that many planes instead.
    """
    if stream_planes:
        scene_folder = output_dir / f"{raw_path_stem}_S{scene_idx}"
        output_file = scene_folder / f"{raw_path_stem}_S{scene_idx}_C{ch}_T{tp + 1:04d}.tif"
        if skip_if_exists and verified_existing_output(output_file):
            return (output_file.name, True)
        scene_folder.mkdir(parents=True, exist_ok=True)
        if _extract_streamed(
            raw_path_str,
            {ch: output_file},
            scene_idx,
            tp,
            num_scenes,
            crop_enabled,
            crop_params,
            apply_offset,
            br_image,
            use_nd2_reader_local,
            nd2_reader_threads,
            stream_planes,
        ):
            return (output_file.name, False)
    output_file, z_stack, was_skipped = _read_and_correct_zstack(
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
        use_nd2_reader_local=use_nd2_reader_local,
        nd2_reader_threads=nd2_reader_threads,
    )

    if was_skipped:
        return (output_file.name, True)

    if write_queue is not None:
        # Async path: put on write queue (blocks if queue full = backpressure)
        write_queue.put((output_file, z_stack))
    else:
        # Sync path: write immediately (legacy behavior)
        _write_tiff(output_file, z_stack, debug_mode)
        del z_stack

    return (output_file.name, False)


def _extract_multi_channel_timepoint(
    raw_path_str: str,
    raw_path_stem: str,
    output_dir: Path,
    scene_idx: int,
    channels: list[int],
    tp: int,
    num_scenes: int,
    crop_enabled: bool,
    crop_params: dict[str, int],
    apply_offset: int | None,
    br_image: "np.ndarray | dict[int, np.ndarray] | None",
    skip_if_exists: bool,
    debug_mode: bool = False,
    use_nd2_reader_local: bool = True,
    nd2_reader_threads: int = 8,
    write_queue: queue.Queue | None = None,
    stream_planes: int | None = None,
) -> list[tuple[str, bool]]:
    """Extract multiple channels for a single timepoint in one read pass.

    For interleaved ND2 data, reads each frame ONCE and extracts all requested
    channels, eliminating redundant I/O. This provides Nx I/O savings where
    N is the number of channels.
    """
    log_step(f"Extracting S{scene_idx}_C{channels}_T{tp + 1:04d} (multi-channel)", debug_mode)

    # Create scene subfolder
    scene_folder = output_dir / f"{raw_path_stem}_S{scene_idx}"
    scene_folder.mkdir(parents=True, exist_ok=True)

    # Check which channels need processing (skip existing)
    channels_to_read = []
    results: list[tuple[str, bool]] = []
    output_files: dict[int, Path] = {}

    for ch in channels:
        output_file = scene_folder / f"{raw_path_stem}_S{scene_idx}_C{ch}_T{tp + 1:04d}.tif"
        output_files[ch] = output_file
        if skip_if_exists and verified_existing_output(output_file):
            logger.debug(f"Skipping (exists): {output_file.name}")
            results.append((output_file.name, True))
        else:
            channels_to_read.append(ch)

    if not channels_to_read:
        return results

    if stream_planes and _extract_streamed(
        raw_path_str,
        {ch: output_files[ch] for ch in channels_to_read},
        scene_idx,
        tp,
        num_scenes,
        crop_enabled,
        crop_params,
        apply_offset,
        br_image,
        use_nd2_reader_local,
        nd2_reader_threads,
        stream_planes,
    ):
        return results + [(output_files[ch].name, False) for ch in channels_to_read]

    # Read all needed channels in a single pass
    file_ext = get_file_extension(raw_path_str)
    is_nd2 = file_ext == "nd2"
    is_czi = file_ext == "czi"
    use_nd2_reader = is_nd2 and use_nd2_reader_local
    # See _extract_single_channel_timepoint: gs://-style CZI URLs need the plugin.
    use_czi_reader = is_czi and not czi_url_needs_bioio_plugin(raw_path_str)

    if not use_nd2_reader and not use_czi_reader:
        # Fall back to individual reads for non-ND2/CZI files
        for ch in channels_to_read:
            result = _extract_single_channel_timepoint(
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
                use_nd2_reader_local=use_nd2_reader_local,
                nd2_reader_threads=nd2_reader_threads,
                write_queue=write_queue,
                stream_planes=stream_planes,
            )
            results.append(result)
        return results

    # Multi-channel read path (ND2 or CZI)
    t_start = time.time()

    read_crop = None
    if crop_enabled and crop_params:
        z_start = crop_params.get("z_start", 0)
        z_end = crop_params.get("z_end")
        y_start = crop_params.get("y_start", 0)
        y_end = crop_params.get("y_end")
        x_start = crop_params.get("x_start", 0)
        x_end = crop_params.get("x_end")
        if z_end is not None and y_end is not None and x_end is not None:
            read_crop = (z_start, z_end, y_start, y_end, x_start, x_end)

    if use_nd2_reader:
        with RemoteND2Reader(raw_path_str) as reader:
            z_stacks = reader.read_zstack_multichannel(
                t=tp,
                channels=channels_to_read,
                s=scene_idx,
                max_workers=nd2_reader_threads,
                crop=read_crop,
            )
    else:
        with CZIReader(raw_path_str, cache_size_mb=_CZI_EXTRACTION_CACHE_MB) as reader:
            z_stacks = reader.read_zstack_multichannel(
                t=tp,
                channels=channels_to_read,
                s=scene_idx,
                max_workers=nd2_reader_threads,
                crop=read_crop,
            )

    log_array_operation(
        f"Multi-channel read S{scene_idx}_C{channels_to_read}_T{tp + 1:04d}",
        next(iter(z_stacks.values())).shape,
        str(next(iter(z_stacks.values())).dtype),
        time.time() - t_start,
        debug_mode,
    )

    # Apply corrections and write each channel
    for ch in channels_to_read:
        z_stack = z_stacks[ch]

        # Apply crop if not already done during read
        if crop_enabled and crop_params:
            expected_z = crop_params.get("z_end", z_stack.shape[0]) - crop_params.get("z_start", 0)
            expected_y = crop_params.get("y_end", z_stack.shape[1]) - crop_params.get("y_start", 0)
            expected_x = crop_params.get("x_end", z_stack.shape[2]) - crop_params.get("x_start", 0)
            already_cropped = (
                z_stack.shape[0] == expected_z and z_stack.shape[1] == expected_y and z_stack.shape[2] == expected_x
            )
            if not already_cropped:
                z_start = crop_params.get("z_start", 0)
                z_end = crop_params.get("z_end", z_stack.shape[0])
                z_stack = z_stack[
                    z_start:z_end,
                    crop_params["y_start"] : crop_params["y_end"],
                    crop_params["x_start"] : crop_params["x_end"],
                ].copy()

        # Apply corrections
        if apply_offset is not None:
            z_stack = _correct_zstack(z_stack, apply_offset)
        elif _resolve_channel_br(br_image, ch) is not None:
            # Per-channel black reference: each channel has its own dark-frame,
            # so resolve the BR for THIS channel rather than reusing a single
            # image across the whole multi-channel batch.
            z_stack = _correct_zstack(z_stack, _resolve_channel_br(br_image, ch))
        else:
            z_stack = z_stack.astype(np.uint16, copy=True)

        output_file = output_files[ch]
        if write_queue is not None:
            write_queue.put((output_file, z_stack))
        else:
            _write_tiff(output_file, z_stack, debug_mode)
            del z_stack

        results.append((output_file.name, False))

    return results


def _read_staging_tiff_plane(f: Any) -> np.ndarray:
    """Read a single TIFF slice for TIFF-folder staging as a 2D (Y, X) plane.

    A leading singleton Z axis (shape ``(1, Y, X)``) is squeezed so the plane
    matches the per-page shape expected by the streamed staging writer (P20).
    """
    arr = tifffile.imread(win_safe_path(f))
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return np.asarray(arr)


#: Z stop for a crop that leaves Z blank; clamped to the stack depth where applied.
_STAGING_FULL_Z = 2**31 - 1


def _staging_crop_box(params: dict[str, Any]) -> tuple[int, int, int, int, int, int] | None:
    """Return ``(z0, z1, y0, y1, x0, x1)`` for staging, or ``None``.

    ``None`` when cropping is off or the XY box is incomplete — a partially filled
    box is a half-configured project, and guessing the missing edges would crop
    to something nobody chose.

    Blank Z bounds are the exception: an XY-only crop (``crop_xy_only``) leaves Z
    blank on purpose, and the extractor reads that as ``z_start=0`` /
    ``z_end=<stack depth>``. The open end is returned as a sentinel that every
    consumer clamps to the stack depth.
    """
    if str(params.get("crop_enabled", "")).strip().lower() not in ("true", "1", "yes"):
        return None
    keys = ("crop_z_min", "crop_z_max", "crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max")
    values: list[int] = []
    for key in keys:
        raw = params.get(key)
        if raw in (None, "", "None"):
            if key == "crop_z_min":
                values.append(0)
                continue
            if key == "crop_z_max":
                values.append(_STAGING_FULL_Z)
                continue
            return None
        try:
            values.append(int(float(raw)))
        except (TypeError, ValueError):
            return None
    return (values[0], values[1], values[2], values[3], values[4], values[5])


def _compute_staging_crop_box(
    src: Path,
    layout: Any,
    df: pd.DataFrame,
    scene_idx: int,
    params: dict[str, Any],
    cache_dir: Path | None,
) -> tuple[int, int, int, int, int, int]:
    """Detect the crop box of one TIFF-folder scene, the way ND2/CZI extraction does headlessly.

    Only the Load Data page used to compute a crop box for a TIFF input, so a headless
    ``bfs preprocess`` / ``bfs batch`` with ``crop_enabled`` and a blank box staged
    full-frame data into ``Raw_Crop`` and logged nothing. Reads the ROI channel (plus
    ``crop_z_detect_channels``) at the crop timepoint and runs the shared
    :func:`~bfs2.preprocessing.crop.br_subtract_and_crop`, so the box matches the GUI's.
    The coords are written into ``params``, as extraction does, so the black-reference
    stages crop to the same box.

    Raises ``ValueError`` when the box cannot be computed: writing full-frame data into a
    folder named ``*_Crop`` is the defect this exists to prevent.
    """
    from bfs2.io.tiff_folder import load_zstack_from_tiff_folder, read_tiff_axis_sizes, resolve_absolute_timepoint

    from .crop import br_subtract_and_crop

    crop_percentage = int(float(params.get("crop_percentage", 115)))
    crop_xy_only = str(params.get("crop_xy_only", "false")).lower() in ("true", "1", "yes")
    roi_channel = int(float(params.get("crop_roi_channel", 0) or 0))
    use_specific_tp = str(params.get("crop_use_specific_timepoint", "false")).lower() in ("true", "1", "yes")
    crop_tp = int(float(params.get("crop_timepoint", 0) or 0)) if use_specific_tp else 0
    # A virtual label-free ROI channel has no file to read; fall back to brightfield as
    # ND2/CZI extraction does. The count comes from the input, not ``channel_count``,
    # which a TIFF project can leave at 0.
    scene_df = df[df["scene_idx"] == scene_idx]
    if scene_df["c"].notna().any():
        n_real_channels = int(scene_df["c"].max()) + 1
    else:
        n_real_channels = int(read_tiff_axis_sizes(Path(scene_df.iloc[0]["file_path"])).get("C", 1))
    if roi_channel >= n_real_channels:
        bf_channel = int(float(params.get("bf_channel_index", 0) or 0))
        logger.info(
            f"crop_roi_channel={roi_channel} is a virtual channel ({src.name} has {n_real_channels} "
            f"channel(s)). Using brightfield C={bf_channel} for crop."
        )
        roi_channel = bf_channel
    z_str = str(params.get("crop_z_detect_channels", "") or "").strip()
    z_detect_channels = [int(c.strip()) for c in z_str.split(",") if c.strip()] if z_str else [roi_channel]
    z_extra_channels = [c for c in z_detect_channels if c != roi_channel]
    t_abs = resolve_absolute_timepoint(df, scene_idx, crop_tp + 1)

    def read(c: int) -> np.ndarray | None:
        vol = load_zstack_from_tiff_folder(src, scene_idx=scene_idx, t=t_abs, c=c, layout=layout, df=df)
        return vol[np.newaxis] if vol is not None and vol.ndim == 2 else vol

    roi_volume = read(roi_channel)
    if roi_volume is None:
        raise ValueError(
            f"crop_enabled is set but the crop box is blank, and it could not be computed: no volume for "
            f"crop_roi_channel={roi_channel} at timepoint {crop_tp} in scene S{scene_idx} of {src}. "
            f"Set crop_roi_channel / crop_timepoint to a channel and timepoint the input holds, fill "
            f"crop_y_min/crop_y_max/crop_x_min/crop_x_max, or set crop_enabled=False."
        )
    extra_volumes: list[np.ndarray] = []
    loaded_extra_channels: list[int] = []
    for c in z_extra_channels:
        try:
            vol = read(c)
        except Exception as exc:  # noqa: BLE001 — a bad extra channel never drops the primary crop
            logger.warning(f"Crop Z-detect channel {c} read failed in {src} ({exc}); detecting without it")
            continue
        if vol is None:
            logger.warning(f"Crop Z-detect channel {c} not found in {src}; detecting without it")
            continue
        extra_volumes.append(vol)
        loaded_extra_channels.append(c)

    br_path = params.get("black_reference_path") or params.get("br_path")
    meta_channels = [str(params.get(f"ch{i}_name", f"C{i}")) for i in range(max([roi_channel, *z_detect_channels]) + 1)]
    logger.info(
        f"Crop enabled but no coordinates provided - calculating from {src.name} "
        f"(scene={scene_idx}, roi_ch={roi_channel}, z_detect={z_detect_channels}, tp={crop_tp})..."
    )
    try:
        crop_coords, orig_dims, cropped_dims = br_subtract_and_crop(
            roi_volume,
            extra_volumes,
            roi_channel,
            loaded_extra_channels,
            str(br_path).strip() if br_path else None,
            meta_channels,
            params,
            crop_percentage,
            crop_xy_only,
            cache_dir=cache_dir,
            obj_diag_tag=f"{scene_stem(str(src))}_S{scene_idx}",
        )
    except Exception as exc:
        raise ValueError(
            f"crop_enabled is set but the crop box is blank, and computing it for {src} failed: {exc}. "
            f"Fill crop_y_min/crop_y_max/crop_x_min/crop_x_max (Load Data computes them), "
            f"or set crop_enabled=False."
        ) from exc

    z_min, z_max, y_min, y_max, x_min, x_max = (int(v) for v in crop_coords)
    params["crop_z_min"], params["crop_z_max"] = z_min, z_max
    params["crop_y_min"], params["crop_y_max"] = y_min, y_max
    params["crop_x_min"], params["crop_x_max"] = x_min, x_max
    logger.info(
        f"Crop calculated ({crop_percentage}% of ROI): Z[{z_min}:{z_max}], Y[{y_min}:{y_max}], "
        f"X[{x_min}:{x_max}] ({orig_dims} -> {cropped_dims})"
    )
    return (z_min, z_max, y_min, y_max, x_min, x_max)


def _apply_staging_crop(
    vol: np.ndarray, box: tuple[int, int, int, int, int, int] | None, *, skip_z: bool = False
) -> np.ndarray:
    """Crop a ``(Z, Y, X)`` stack to ``box``, clamped, or return it unchanged.

    A stack already at the box's XY size is not cropped in XY again, so
    re-staging over cropped output does not crop twice; its Z is still cropped
    unless it already matches the box (or ``skip_z``).

    ``skip_z`` is for callers that already restricted the read to the crop's Z
    range (see ``load_zstack_from_tiff_folder(z_range=...)``): slicing Z again
    here would cut a second window out of the first.
    """
    if box is None or vol.ndim != 3:
        return vol
    z0, z1, y0, y1, x0, x1 = box
    if skip_z:
        z0, z1 = 0, vol.shape[0]
    if vol.shape[1] == y1 - y0 and vol.shape[2] == x1 - x0:
        if skip_z or vol.shape[0] == z1 - z0:
            return vol
        y0, y1, x0, x1 = 0, vol.shape[1], 0, vol.shape[2]
    z0, y0, x0 = max(0, z0), max(0, y0), max(0, x0)
    z1, y1, x1 = min(z1, vol.shape[0]), min(y1, vol.shape[1]), min(x1, vol.shape[2])
    return vol[z0:z1, y0:y1, x0:x1]


def _staging_crop_shape(
    shape: tuple[int, ...], box: tuple[int, int, int, int, int, int] | None, *, skip_z: bool = False
) -> tuple[int, ...]:
    """The shape :func:`_apply_staging_crop` gives a stack of ``shape`` (worked out on a zero-size probe)."""
    probe = np.broadcast_to(np.zeros((), dtype=np.uint8), shape)
    return tuple(int(d) for d in _apply_staging_crop(probe, box, skip_z=skip_z).shape)


def _expected_staged_shape(
    group: Any,
    *,
    z_present: bool,
    in_file_channels: int,
    embed_ome: bool,
    staging_crop: tuple[int, int, int, int, int, int] | None,
) -> tuple[int, ...] | None:
    """The (Z, Y, X) the staging loop writes for one (t, c) ``group``, from source headers only.

    Follows the loop's write branches in the same order (keep the two in step); None
    when a source header cannot be read, in which case skip-if-exists still checks
    the existing file opens cleanly and is complete.
    """
    if z_present and len(group) > 1:
        z_paths = list(group.sort_values("z")["file_path"])
        y_slice = x_slice = slice(None)
        if staging_crop is not None:
            z0, z1, y0, y1, x0, x1 = staging_crop
            z_paths = z_paths[max(0, z0) : z1]
            y_slice, x_slice = slice(max(0, y0), y1), slice(max(0, x0), x1)
        plane = tiff_series_shape(z_paths[0]) if z_paths else None
        if plane is None:
            return None
        plane = plane[1:] if len(plane) == 3 and plane[0] == 1 else plane
        if len(plane) != 2:
            return None
        return (len(z_paths), len(range(plane[0])[y_slice]), len(range(plane[1])[x_slice]))
    source = Path(group.iloc[0]["file_path"])
    if in_file_channels > 1:
        from bfs2.io.tiff_folder import read_tiff_axis_sizes

        sizes = read_tiff_axis_sizes(source)
        if "Y" not in sizes or "X" not in sizes:
            return None
        planes = range(int(sizes.get("Z", 1)))
        if staging_crop is not None:
            planes = planes[max(0, staging_crop[0]) : staging_crop[1]]
        return _staging_crop_shape((len(planes), sizes["Y"], sizes["X"]), staging_crop, skip_z=True)
    shape = tiff_series_shape(source)
    if shape is None:
        return None
    if embed_ome or staging_crop is not None:
        shape = (1, *shape) if len(shape) == 2 else shape
        return _staging_crop_shape(shape, staging_crop) if len(shape) == 3 else as_zyx_shape(shape)
    return as_zyx_shape(shape)  # hardlink / copy of the source itself


#: Log every staged file for the first N, then every Nth. Staging a 200-timepoint
#: series is minutes of work; a line per file is useful at the start (is the rate
#: sane?) and noise thereafter.
_STAGE_LOG_EVERY = 10


def _log_staged_file(out_path: Path, group, seconds: float, index: int) -> None:
    """Report per-file staging throughput, mirroring the CZI/ND2 path's log_file_io.

    Staging is read-bound -- it decodes the source TIFFs and re-encodes them -- so
    the source-read rate is what tells you whether the share is the bottleneck.
    Reports the SOURCE bytes read and the rate over them, not the (compressed)
    output size, because that is the quantity the user is trying to diagnose.
    """
    if index >= _STAGE_LOG_EVERY and index % _STAGE_LOG_EVERY:
        return
    try:
        src_mb = sum(Path(f).stat().st_size for f in group["file_path"]) / 1e6
    except (OSError, KeyError, TypeError):
        src_mb = 0.0
    try:
        out_mb = out_path.stat().st_size / 1e6
    except OSError:
        out_mb = 0.0
    rate = f"{src_mb / seconds:.0f} MB/s read" if seconds > 0 and src_mb else "rate n/a"
    logger.info(
        "  staged %s: %.1f MB read -> %.1f MB written in %.2fs (%s)",
        out_path.name,
        src_mb,
        out_mb,
        seconds,
        rate,
    )


def _scan_staging_source(src: Path, params: dict[str, Any]) -> tuple[Any, pd.DataFrame]:
    """Scan a folder-of-TIFFs (or single-TIFF) source with the layout its params describe, as staging sees it."""
    from bfs2.io.tiff_folder import AUTO_REGEX, TiffFolderLayout, parse_filename, resolve_regex, scan_tiff_folder

    # A blank param means "work it out", not "use the STC preset". Resolving it
    # to a fixed preset here made AUTO_REGEX unreachable from the staging path,
    # so a folder whose names no preset matches staged as a single timepoint.
    regex = (params.get("tiff_filename_regex") or "").strip() or AUTO_REGEX
    kind = (params.get("tiff_scene_layout") or "auto").strip() or "auto"

    def _parse_float(key: str) -> float | None:
        val = params.get(key)
        if val in (None, "", "None"):
            return None
        try:
            parsed = float(val)
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid {key}={val!r} for TIFF-folder staging. "
                f"Expected a positive number in microns, e.g. {key}=0.325."
            ) from None
        if not math.isfinite(parsed) or parsed <= 0:
            raise ValueError(f"Invalid {key}={val!r} for TIFF-folder staging. Expected a positive number in microns.")
        return parsed

    layout = TiffFolderLayout(
        kind=kind,  # type: ignore[arg-type]
        regex=regex,
        voxel_xy_um=_parse_float("voxel_xy_um"),
        voxel_z_um=_parse_float("voxel_z_um"),
    )

    if src.is_file():
        # One TIFF given as the input is the whole source: one scene. Its folder is not
        # scanned, so neighbouring files are not staged with it. The T/C/Z its name carries
        # (under the same pattern a folder scan applies) are kept, as that scan would keep
        # them; a name carrying none leaves the axes inside the file to be split out.
        regex = resolve_regex(regex, [src.name])
        parsed = parse_filename(src.name, regex)
        df = pd.DataFrame(
            [
                {
                    "file_path": str(src),
                    "scene_key": "",
                    "scene_idx": 0,
                    "t": parsed["T"],
                    "c": parsed["C"],
                    "z": parsed["Z"],
                }
            ]
        )
        df.attrs["resolved_regex"] = regex
        return layout, df
    df = scan_tiff_folder(src, layout)
    if df.empty:
        raise ValueError(f"stage_tiff_folder_to_canonical: scan_tiff_folder returned no rows for {src}")
    return layout, df


def _staging_scene_indices(df: pd.DataFrame, scenes: str | None) -> list[int]:
    """The scene indices staging selects for a ``scenes`` filter ("all"/blank = every scene)."""
    all_indices = sorted(df["scene_idx"].unique().tolist())
    if scenes is None or str(scenes).strip().lower() in ("", "all"):
        return all_indices
    try:
        return [int(s.strip()) for s in str(scenes).split(",") if s.strip()]
    except ValueError:
        logger.warning("Could not parse scenes=%r; staging all scenes", scenes)
        return all_indices


def _is_tiff_folder_source(path: Path) -> bool:
    """True for a local folder of TIFFs, or one TIFF file: the inputs extract_scenes_to_tiff hands to staging."""
    if path.is_file():
        return path.suffix.lower() in {".tif", ".tiff"}
    if not path.is_dir():
        return False
    from bfs2.io.metadata_extractor import is_zarr_directory

    if is_zarr_directory(str(path)):
        return False
    return any(p.is_file() and p.suffix.lower() in {".tif", ".tiff"} for p in path.rglob("*"))


def staged_timepoint_window(
    raw_path: str | Path, params: dict[str, Any], scenes: str | None = None
) -> tuple[int, int] | None:
    """The ``T`` numbers the staged copy carries for the source window ``tp_range``.

    ``tp_range`` counts 1..N over the SOURCE's timepoints and is applied once, by the
    step that reads the source: TIFF-folder staging or ND2/CZI extraction. The staged
    files keep a ``T`` in their names that is not that count -- extraction writes the
    1-based index, so the window is unchanged, but staging keeps the folder's own
    numbering (``stitched_TP100`` ... is T0100 ...), so window 97-108 is T0196-T0207.
    Later stages read the staged copy and must select by these numbers; counting the
    window 1..N again over the 12 staged files selects nothing.

    Returns ``None`` when no window is set.
    """
    from bfs2.io.tiff_folder import resolve_absolute_timepoint

    from .denoise import parse_timepoint_range

    tp_range = params.get("tp_range") or params.get("timepoint_range")
    if not tp_range or str(tp_range).strip().lower() in ("", "all"):
        return None
    window = parse_timepoint_range(tp_range)
    if window is None or not _is_tiff_folder_source(Path(str(raw_path))):
        return window

    _layout, df = _scan_staging_source(Path(str(raw_path)), params)
    staged_t: set[int] = set()
    for scene_idx in _staging_scene_indices(df, scenes):
        scene_df = df[df["scene_idx"] == scene_idx]
        present = {int(v) for v in scene_df["t"].dropna()}
        for logical_t in range(window[0], window[1] + 1):
            absolute = resolve_absolute_timepoint(scene_df, scene_idx, logical_t)
            # No T in the names: the file holds the time axis and staging numbers it 1..N.
            if not present or absolute in present:
                staged_t.add(absolute)
    return (min(staged_t), max(staged_t)) if staged_t else window


def source_timepoint_count(raw_path: str | Path, params: dict[str, Any], scene_idx: int | None) -> int | None:
    """How many timepoints one scene of a raw source has, before ``tp_range`` windows its staged copy.

    A staged folder holding one timepoint is either a scene of one timepoint or a one-timepoint
    window of a longer scene; only the source tells them apart. A TIFF folder is counted as staging
    reads it: by the ``T`` its file names carry, or, for one file whose name carries none, by the
    time axis inside it. Any other file is counted by its metadata. ``None`` when it cannot be told.
    """
    from bfs2.io.remote_file_utils import redact_url, url_for_display

    src = Path(str(raw_path))
    try:
        if _is_tiff_folder_source(src):
            from bfs2.io.tiff_folder import read_tiff_axis_sizes

            _layout, df = _scan_staging_source(src, params)
            if scene_idx is not None:
                df = df[df["scene_idx"] == scene_idx]
            if len(df) == 1 and df["t"].isna().all():
                return int(read_tiff_axis_sizes(Path(df.iloc[0]["file_path"])).get("T", 1))
            return len({int(v) for v in df["t"].dropna()}) or None
        from bfs2.io.metadata_extractor import extract_metadata

        return int(extract_metadata(str(raw_path), scene=scene_idx).n_timepoints or 0) or None
    except Exception as exc:  # noqa: BLE001 - None keeps the caller's refusal; the reason is logged here
        shown = url_for_display(str(raw_path))
        logger.warning(
            "Could not count the timepoints of %s scene %s: %s",
            shown,
            scene_idx,
            redact_url(str(exc), str(raw_path), shown),
        )
        return None


def stage_tiff_folder_to_canonical(
    raw_path: str,
    output_dir: Path,
    params: dict[str, Any],
    scenes: str | None = None,
) -> None:
    """Stage a folder-of-TIFs input into the BFS2 canonical layout.

    Mirrors what :func:`extract_scenes_to_tiff` produces for ND2/CZI inputs —
    one subdirectory per scene with files named
    ``{stem}_S{scene}/{stem}_S{scene}_C{c}_T{t:04d}.tif`` — so every
    downstream stage (preprocess, segment, features) can consume the result
    unchanged.

    Behavior:
      * Read layout from ``params``: ``tiff_scene_layout``, ``tiff_filename_regex``,
        plus voxel-size overrides (``voxel_xy_um`` / ``voxel_z_um``).
      * For each selected scene, copy the matched TIFs into the canonical
        layout. When the user supplied voxel sizes (or the source has
        OME-XML), the copied TIF carries those values so downstream stages
        get authoritative spacing — otherwise the file is hardlinked /
        copied verbatim.
      * Skip per-scene work when the canonical directory already exists
        and contains the expected channel/timepoint files (reuses
        :func:`extract_scenes_to_tiff`'s skip-if-exists semantics by
        deferring to whatever the downstream caller already checks).

    Parameters mirror :func:`extract_scenes_to_tiff`; raises ``ValueError``
    if ``raw_path`` isn't a directory or the scan finds no matching TIFs.
    """
    import shutil

    import tifffile

    from bfs2.io.tiff_folder import (
        load_zstack_from_tiff_folder,
        read_tiff_axis_sizes,
        resolve_absolute_timepoint,
    )

    src = Path(raw_path)
    if not (src.is_dir() or (src.is_file() and src.suffix.lower() in (".tif", ".tiff"))):
        raise ValueError(f"stage_tiff_folder_to_canonical: not a directory or a TIFF file: {raw_path}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # A single file stages under its own stem, the name bfs batch looks its scenes up by
    # (cli._scene_file_stem); a folder under the folder's name.
    raw_path_stem = scene_stem(str(src)) if src.is_file() else src.name

    layout, df = _scan_staging_source(src, params)
    selected_indices = _staging_scene_indices(df, scenes)

    # Per-file metadata to embed in the staged copy.
    # Explicit overrides on the layout take precedence; otherwise we read
    # voxel sizes from the first source TIFF and propagate them — so files
    # that already carry OME-XML / ImageJ spacing don't lose calibration
    # when the staged copy is rewritten.
    from bfs2.io.tiff_folder import read_tiff_voxel_sizes

    discovered_xy: float | None = None
    discovered_z: float | None = None
    first_source = Path(df.iloc[0]["file_path"])
    detected = read_tiff_voxel_sizes(first_source)
    if detected.get("x") is not None or detected.get("y") is not None:
        discovered_xy = detected.get("x") or detected.get("y")
    if detected.get("z") is not None:
        discovered_z = detected.get("z")

    xy_um = layout.voxel_xy_um if layout.voxel_xy_um is not None else discovered_xy
    z_um = layout.voxel_z_um if layout.voxel_z_um is not None else discovered_z

    embed_ome = xy_um is not None or z_um is not None
    ome_meta: dict[str, Any] = {"axes": "ZYX"}
    if xy_um is not None:
        ome_meta["PhysicalSizeX"] = float(xy_um)
        ome_meta["PhysicalSizeXUnit"] = "µm"
        ome_meta["PhysicalSizeY"] = float(xy_um)
        ome_meta["PhysicalSizeYUnit"] = "µm"
    if z_um is not None:
        ome_meta["PhysicalSizeZ"] = float(z_um)
        ome_meta["PhysicalSizeZUnit"] = "µm"

    # Honor the same 3D crop that ND2/CZI extraction applies while writing
    # Raw_Crop. The crop box is decided on the Load Data page, so it is already
    # known here; not applying it left a folder-of-TIFFs input full-frame while
    # every later folder was still named *_Crop.
    staging_crop = _staging_crop_box(params)
    crop_on = str(params.get("crop_enabled", "")).strip().lower() in ("true", "1", "yes")
    if staging_crop is None and crop_on and selected_indices:
        xy_keys = ("crop_y_min", "crop_y_max", "crop_x_min", "crop_x_max")
        set_keys = [k for k in xy_keys if params.get(k) not in (None, "", "None")]
        if set_keys:
            raise ValueError(
                f"crop_enabled is set but the crop box is incomplete or unreadable: "
                f"{ {k: params.get(k) for k in xy_keys} }. Fill all four of {', '.join(xy_keys)} with "
                f"integers, clear all four to have the box computed, or set crop_enabled=False."
            )
        # Like ND2/CZI extraction: one box, detected on the first selected scene.
        staging_crop = _compute_staging_crop_box(
            src, layout, df, selected_indices[0], params, cache_dir=output_dir.parent / "cache"
        )
    if staging_crop is not None:
        logger.info(
            "stage_tiff_folder_to_canonical: cropping to Z[%d:%d] Y[%d:%d] X[%d:%d]",
            *staging_crop,
        )

    # Honor the same channels_to_process / tp_range filters that
    # extract_scenes_to_tiff applies to ND2/CZI inputs, so a TIFF folder
    # row that requests a subset doesn't stage the full acquisition.
    selected_channels: set[int] | None = None
    channels_raw = params.get("channels_to_process", "all")
    # ``None`` (missing) means "all", not the explicit-empty "none" sentinel.
    channels_str = str("all" if channels_raw is None else channels_raw).strip().strip("[]")
    if channels_str.lower() == "none":
        # Explicit empty selection -> stage no channels (empty set matches none).
        selected_channels = set()
    elif channels_str and channels_str.lower() != "all":
        try:
            parsed = {int(c.strip()) for c in channels_str.split(",") if c.strip()}
            # A malformed/empty parse falls back to all channels rather than none.
            selected_channels = parsed or None
        except ValueError:
            selected_channels = None

    # ``tp_range`` counts timepoints 1..N, like the filelist's tp_start/tp_end.
    # The staging loop matches against the ABSOLUTE ``T`` the filenames carry,
    # which is only the same thing when the filenames happen to start at 1. On a
    # stitched series numbered TP100..TP299, "1-2" selected nothing at all and
    # the stage produced no files, silently.
    # Parsed by the shared parser, which raises on a value it cannot read: falling
    # back to "all timepoints" turned a list-valued tp_range into staging every frame.
    from .denoise import parse_timepoint_range

    selected_logical_timepoints: set[int] | None = None
    tp_range = params.get("tp_range") or params.get("timepoint_range")
    if tp_range and str(tp_range).strip().lower() not in ("", "all"):
        window = parse_timepoint_range(tp_range)
        if window is not None:
            selected_logical_timepoints = set(range(window[0], window[1] + 1))

    z_present = df["z"].notna().any()
    staged_scenes: list[Path] = []

    for scene_idx in selected_indices:
        scene_df = df[df["scene_idx"] == scene_idx]
        if scene_df.empty:
            logger.warning("No files for scene_idx=%d in %s; skipping", scene_idx, src)
            continue

        # Translate the 1..N timepoint selection into the T values this scene's
        # filenames actually use, so "1-2" means the first two timepoints
        # whatever they are numbered.
        selected_timepoints: set[int] | None = None
        if selected_logical_timepoints is not None:
            selected_timepoints = {
                resolve_absolute_timepoint(scene_df, scene_idx, t) for t in selected_logical_timepoints
            }
            logger.info(
                "stage_tiff_folder_to_canonical: timepoints %s -> filename T %s",
                sorted(selected_logical_timepoints)[:5],
                sorted(selected_timepoints)[:5],
            )

        scene_dir = output_dir / f"{raw_path_stem}_S{scene_idx}"
        scene_dir.mkdir(parents=True, exist_ok=True)
        staged_scenes.append(scene_dir)
        staged_written = 0

        # A single file whose name carries no T/C tokens may still hold those
        # axes internally (an ImageJ/OME hyperstack, e.g. TZCYX). Grouping only
        # by the filename-parsed (t, c) would emit ONE canonical file holding
        # the whole 5D array, which every downstream stage then misreads as a
        # single Z-stack. Enumerate the in-file axes and split them out.
        hyperstack_tc: list[tuple[int, int]] | None = None
        if len(scene_df) == 1 and scene_df["t"].isna().all() and scene_df["c"].isna().all():
            axis_sizes = read_tiff_axis_sizes(Path(scene_df.iloc[0]["file_path"]))
            n_t_in_file = int(axis_sizes.get("T", 1))
            n_c_in_file = int(axis_sizes.get("C", 1))
            if n_t_in_file > 1 or n_c_in_file > 1:
                # t is 1-based (canonical filenames and load_zstack_from_tiff_folder
                # both use the filelist convention); c is 0-based.
                hyperstack_tc = [(t, c) for t in range(1, n_t_in_file + 1) for c in range(n_c_in_file)]
                logger.info(
                    "stage_tiff_folder_to_canonical: %s carries T=%d C=%d internally; "
                    "splitting into %d canonical file(s)",
                    Path(scene_df.iloc[0]["file_path"]).name,
                    n_t_in_file,
                    n_c_in_file,
                    len(hyperstack_tc),
                )

        if hyperstack_tc is not None:
            for t_int, c_int in hyperstack_tc:
                if selected_channels is not None and c_int not in selected_channels:
                    continue
                if selected_timepoints is not None and t_int not in selected_timepoints:
                    continue

                out_path = scene_dir / f"{raw_path_stem}_S{scene_idx}_C{c_int}_T{t_int:04d}.tif"
                planes_in_file = (int(axis_sizes.get("Z", 1)), axis_sizes.get("Y"), axis_sizes.get("X"))
                expected = _staging_crop_shape(planes_in_file, staging_crop) if None not in planes_in_file else None
                if verified_existing_output(out_path, expected):
                    logger.debug("Staged file already exists, skipping: %s", out_path)
                    continue

                vol = load_zstack_from_tiff_folder(
                    src, scene_idx=scene_idx, t=t_int, c=c_int, layout=layout, df=scene_df
                )
                if vol is None:
                    raise ValueError(
                        f"stage_tiff_folder_to_canonical: could not read T={t_int} C={c_int} from {src} "
                        f"(the file declares T={n_t_in_file}, C={n_c_in_file}). "
                        f"Check tp_range and channels_to_process against the file's internal axes, "
                        f"or correct the axes metadata in the source TIFF."
                    )
                if vol.ndim == 2:
                    vol = vol[np.newaxis, :, :]
                vol = _apply_staging_crop(vol, staging_crop)
                tifffile.imwrite(
                    win_safe_path(out_path),
                    np.ascontiguousarray(vol),
                    bigtiff=needs_bigtiff(vol.nbytes),
                    ome=embed_ome,
                    metadata=ome_meta if embed_ome else None,
                    compression="zstd",
                    compressionargs={"level": 3},
                )
            continue

        # Filenames may carry no C token while each file still holds a C axis —
        # externally stitched lattice exports are one CZYX file per timepoint.
        # Grouping on the parsed (t, c) alone then yields a single group with
        # c=NaN, so every timepoint staged as one "C0" file containing BOTH
        # channels, and writing that 4-D array with axes="ZYX" failed outright
        # ("axes do not match shape"). Enumerate the in-file channels instead.
        in_file_channels = 1
        if scene_df["c"].isna().all():
            in_file_channels = int(read_tiff_axis_sizes(Path(scene_df.iloc[0]["file_path"])).get("C", 1))
            if in_file_channels > 1:
                logger.info(
                    "stage_tiff_folder_to_canonical: filenames carry no channel token; "
                    "splitting the %d channel(s) each file holds internally",
                    in_file_channels,
                )

        # Group rows into (t, c) z-stacks, expanding in-file channels.
        tc_groups = scene_df.groupby(["t", "c"], dropna=False, sort=True)
        tc_items: list[tuple[int, int, Any]] = []
        for (t_val, c_val), group in tc_groups:
            t_i = int(t_val) if pd.notna(t_val) else 1
            if pd.isna(c_val) and in_file_channels > 1:
                tc_items.extend((t_i, c, group) for c in range(in_file_channels))
            else:
                tc_items.append((t_i, int(c_val) if pd.notna(c_val) else 0, group))

        # Sequential by design. Threading this was measured on the real
        # dataset (8 timepoints, 3.8 GB each) and is monotonically WORSE:
        #   1 worker 15.4s | 2  16.0s | 3  18.7s | 4  22.8s | 6  26.2s | 8  35.5s
        # Source and destination sit on the same array, so concurrent readers
        # and writers contend; there is no crossover to find. Do not add a
        # pool here without re-measuring on split source/destination disks.
        for t_int, c_int, group in tc_items:
            if selected_channels is not None and c_int not in selected_channels:
                continue
            if selected_timepoints is not None and t_int not in selected_timepoints:
                continue

            out_name = f"{raw_path_stem}_S{scene_idx}_C{c_int}_T{t_int:04d}.tif"
            out_path = scene_dir / out_name

            expected = _expected_staged_shape(
                group,
                z_present=z_present,
                in_file_channels=in_file_channels,
                embed_ome=embed_ome,
                staging_crop=staging_crop,
            )
            if verified_existing_output(out_path, expected):
                logger.debug("Staged file already exists, skipping: %s", out_path)
                continue

            # Per-file timing. The CZI/ND2 extraction path reports throughput via
            # log_file_io ("N MB in Ts, R MB/s"); this staging path had no per-file
            # logging at all, so a long TIFF-folder run looked stalled between the
            # scene-level start and end lines. Staging is the read-bound stage, so
            # the read rate is the number that tells you whether the source share
            # is the bottleneck.
            _stage_t0 = time.perf_counter()

            if z_present and len(group) > 1:
                # Z-slices spread across multiple files — stream each slice
                # straight into the writer page-by-page instead of reading and
                # ``np.stack``-ing the whole (Z, Y, X) volume in RAM (P20). The
                # streamed file reads back identical to the stacked-then-written
                # version (one uniform series; shape/dtype/metadata supplied to
                # the single ``write`` call so no per-page shaped metadata splits
                # the series).
                ordered = group.sort_values("z")
                z_paths = list(ordered["file_path"])
                # Crop the Z range by selecting files and the XY box per plane,
                # so the streaming write stays plane-at-a-time rather than
                # materialising the volume just to slice it.
                y_slice = slice(None)
                x_slice = slice(None)
                if staging_crop is not None:
                    z0, z1, y0, y1, x0, x1 = staging_crop
                    z_paths = z_paths[max(0, z0) : z1]
                    if not z_paths:
                        raise ValueError(
                            f"stage_tiff_folder_to_canonical: crop Z[{z0}:{z1}] selects no slices "
                            f"from the {len(ordered)} available for S{scene_idx} C{c_int} T{t_int}."
                        )
                    y_slice, x_slice = slice(max(0, y0), y1), slice(max(0, x0), x1)

                def _read_cropped(path, ys=y_slice, xs=x_slice):
                    return _read_staging_tiff_plane(path)[ys, xs]

                first_plane = _read_cropped(z_paths[0])
                n_z = len(z_paths)

                def _plane_iter(paths=z_paths, head=first_plane, read=_read_cropped):
                    yield head
                    for f in paths[1:]:
                        yield read(f)

                with tifffile.TiffWriter(
                    win_safe_path(out_path), bigtiff=needs_bigtiff(n_z * first_plane.nbytes), ome=embed_ome
                ) as tw:
                    tw.write(
                        _plane_iter(),
                        shape=(n_z, int(first_plane.shape[0]), int(first_plane.shape[1])),
                        dtype=first_plane.dtype,
                        metadata=ome_meta if embed_ome else None,
                        compression="zstd",
                        compressionargs={"level": 3},
                    )
            elif in_file_channels > 1:
                # The file holds several channels; take just this one as (Z, Y, X).
                # Reading the file whole would emit every channel under one C
                # label, and hardlinking it would do the same without even a
                # rewrite — both silently wrong, so neither fallback applies here.
                # Decode only the crop's Z planes; the reader then returns an
                # already-Z-cropped volume and _apply_staging_crop does XY only.
                vol = load_zstack_from_tiff_folder(
                    src,
                    scene_idx=scene_idx,
                    t=t_int,
                    c=c_int,
                    layout=layout,
                    df=group,
                    z_range=(staging_crop[0], staging_crop[1]) if staging_crop else None,
                    # No whole-file fallback: it honours neither `c` nor `z_range`,
                    # so a declared-multi-channel file whose axes the hyperstack
                    # reader does not recognise would be written with every channel
                    # under this C label AND the full Z extent. Fail instead.
                    require_channel_select=True,
                )
                if vol is None:
                    raise ValueError(
                        f"stage_tiff_folder_to_canonical: could not read T={t_int} C={c_int} from "
                        f"{Path(group.iloc[0]['file_path']).name}, which declares {in_file_channels} channels."
                    )
                if vol.ndim == 2:
                    vol = vol[np.newaxis, :, :]
                vol = _apply_staging_crop(vol, staging_crop, skip_z=True)
                tifffile.imwrite(
                    win_safe_path(out_path),
                    np.ascontiguousarray(vol),
                    bigtiff=needs_bigtiff(vol.nbytes),
                    ome=embed_ome,
                    metadata=ome_meta if embed_ome else None,
                    compression="zstd",
                    compressionargs={"level": 3},
                )
            elif embed_ome:
                # Single source file, re-write with embedded OME voxel sizes
                # (either user overrides or values discovered from source).
                src_path = Path(group.iloc[0]["file_path"])
                arr = tifffile.imread(win_safe_path(src_path))
                if arr.ndim == 2:
                    arr = arr[np.newaxis, :, :]
                arr = _apply_staging_crop(arr, staging_crop)
                tifffile.imwrite(
                    win_safe_path(out_path),
                    np.ascontiguousarray(arr),
                    bigtiff=needs_bigtiff(arr.nbytes),
                    ome=True,
                    metadata=ome_meta,
                    compression="zstd",
                    compressionargs={"level": 3},
                )
            elif staging_crop is not None:
                # A hardlink or byte copy would carry the FULL frame into a
                # directory named *_Crop, so the shortcut cannot be taken here.
                src_path = Path(group.iloc[0]["file_path"])
                arr = tifffile.imread(win_safe_path(src_path))
                if arr.ndim == 2:
                    arr = arr[np.newaxis, :, :]
                arr = _apply_staging_crop(arr, staging_crop)
                tifffile.imwrite(
                    win_safe_path(out_path),
                    np.ascontiguousarray(arr),
                    bigtiff=needs_bigtiff(arr.nbytes),
                    compression="zstd",
                    compressionargs={"level": 3},
                )
            else:
                # Pure copy / hardlink — preserves whatever metadata the source had.
                src_path = Path(group.iloc[0]["file_path"])
                try:
                    out_path.hardlink_to(src_path)
                except (OSError, NotImplementedError):
                    shutil.copy2(src_path, out_path)

            _log_staged_file(out_path, group, time.perf_counter() - _stage_t0, staged_written)
            staged_written += 1

    logger.info(
        "stage_tiff_folder_to_canonical: staged %d scene(s) from %s into %s",
        len(staged_scenes),
        src,
        output_dir,
    )


def extract_scenes_to_tiff(
    # str | Path: rebound to Path(raw_path) below, and callers pass both.
    raw_path: str | Path,
    output_dir: Path,
    params: dict[str, Any],
    scenes: str | None = None,
    apply_offset: int | None = None,
    br_image: "np.ndarray | dict[int, np.ndarray] | None" = None,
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
    br_image : Optional[np.ndarray | dict[int, np.ndarray]]
        If provided, subtract this black reference. Pass a ``dict`` keyed by
        channel index to apply a per-channel dark-frame (correct for
        multi-channel extraction); a bare ndarray is applied to every channel
        (only correct for single-channel extraction).
    """
    # Check if it's a URL - if so, keep as string; otherwise convert to Path
    is_url = is_url_path(raw_path)

    if is_url:
        # Keep URLs as strings for BioImage
        raw_path_str = str(raw_path)
        # Extract filename from URL for folder naming (cross-platform)
        raw_path_stem = scene_stem(raw_path_str)
    else:
        # Local file - convert to Path
        raw_path = Path(raw_path)
        raw_path_str = str(raw_path)

        # Folder-of-TIFs input — delegate to the dedicated staging path. This
        # produces the same canonical layout as the ND2/CZI branches below,
        # so downstream stages (BR, denoise, segmentation) work unchanged.
        if raw_path.is_dir():
            from bfs2.io.metadata_extractor import is_zarr_directory

            if not is_zarr_directory(str(raw_path)):
                # Case-insensitive TIFF discovery (covers .TIF / .TIFF too).
                tif_count = sum(1 for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() in {".tif", ".tiff"})
                nested_tif = sum(
                    1 for p in raw_path.rglob("*") if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
                )
                if tif_count > 0 or nested_tif > 0:
                    # Mirror the absolute-output_dir guard enforced for ND2/CZI
                    # so directory inputs don't silently write into the cwd.
                    out_dir = Path(output_dir)
                    if not out_dir.is_absolute():
                        raise ValueError(
                            f"extract_scenes_to_tiff received relative output_dir={out_dir!r}. "
                            f"Callers must pass an absolute path (resolve against project_root before dispatch)."
                        )
                    stage_tiff_folder_to_canonical(
                        raw_path=raw_path_str,
                        output_dir=out_dir,
                        params=params,
                        scenes=scenes,
                    )
                    return
        raw_path_stem = scene_stem(raw_path_str)

    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        raise ValueError(
            f"extract_scenes_to_tiff received relative output_dir={output_dir!r}. "
            f"Callers must pass an absolute path (resolve against project_root before dispatch)."
        )
    # Default to True - skip existing outputs by default.
    # Skip check runs BEFORE any worker-config logging or metadata loading so re-runs
    # with existing outputs don't spam logs or do wasted work.
    skip_if_exists = str(params.get("raw_skip_if_exists", "True")).lower() in ("true", "1", "yes")
    debug_mode = str(params.get("debug_mode", "False")).lower() in ("true", "1", "yes")

    # EARLY EXIT: Check if output already exists before expensive metadata loading.
    # This avoids loading BioIO, crop calculation, etc. when outputs are already done.
    # Logs per-scene skip decisions at INFO level (with absolute paths) so users can
    # diagnose why skip-if-exists fails without enabling debug logging.
    if skip_if_exists:
        scenes_to_check = scenes or "all"
        abs_output = output_dir
        # Parse channel/timepoint expectations so we can detect partial outputs instead of
        # skipping when only some expected channel TIFFs are present.
        expected_channels: set[int] | None = None
        ch_str = str(params.get("channels_to_process", "all")).strip().strip("[]")
        if ch_str and ch_str.lower() != "all":
            try:
                expected_channels = {int(c.strip()) for c in ch_str.split(",") if c.strip()}
            except ValueError:
                expected_channels = None

        # Track the actual start/end timepoint indices, not just the count, so the
        # skip-if-exists glob checks the requested indices (e.g. tp_range="5-10"
        # must look for T0005..T0010, not T0001..T0006).
        tp_start = 1
        tp_end = 1
        tp_range = params.get("tp_range") or params.get("timepoint_range")
        if tp_range:
            try:
                s, _, e = str(tp_range).partition("-")
                tp_start = int(s)
                tp_end = int(e) if e else tp_start
                if tp_end < tp_start:
                    tp_start, tp_end = tp_end, tp_start
            except (ValueError, TypeError):
                tp_start = 1
                tp_end = 1
        expected_tp_count = max(1, tp_end - tp_start + 1)

        def _scene_complete(sd: Path) -> tuple[bool, str]:
            if not safe_path_exists(sd):
                return False, f"scene dir does not exist: {sd}"
            tif_count = sum(1 for _ in sd.glob("*.tif"))
            if tif_count == 0:
                return False, f"scene dir has no *.tif files: {sd}"
            if expected_channels is None:
                bad = first_incomplete_tiff(sorted(sd.glob("*.tif")))
                if bad is not None:
                    return False, f"{bad[0].name} {bad[1]}"
                return True, f"scene dir has {tif_count} *.tif file(s)"
            missing: list[str] = []
            present: list[Path] = []
            for ch in sorted(expected_channels):
                for tp in range(tp_start, tp_end + 1):
                    matches = list(sd.glob(f"*_S*_C{ch}_T{tp:04d}.tif"))
                    present.extend(matches)
                    if not matches:
                        missing.append(f"C{ch}_T{tp:04d}")
                        if len(missing) >= 3:
                            break
                if len(missing) >= 3:
                    break
            if missing:
                return False, f"missing expected channel TIFFs ({', '.join(missing)}): {sd}"
            bad = first_incomplete_tiff(present)
            if bad is not None:
                return False, f"{bad[0].name} {bad[1]}"
            return True, f"all expected channels present ({len(expected_channels)} ch x {expected_tp_count} tp)"

        if scenes_to_check.lower() == "all":
            # For scenes='all', we can only safely skip when expected_channels is known.
            # Without it, we can't distinguish a single completed scene from a partial
            # multi-scene extraction (we'd glob existing dirs but can't know the total).
            if expected_channels is None:
                logger.info(
                    f"[save_raw] Skip-if-exists bypassed for {raw_path_stem}: "
                    f"scenes='all' with no explicit channel list — falling through to metadata check"
                )
            else:
                glob_pattern = f"{raw_path_stem}_S*"
                existing_scene_dirs = [d for d in output_dir.glob(glob_pattern) if d.is_dir()]
                if not existing_scene_dirs:
                    logger.info(
                        f"[save_raw] Skip-if-exists NOT triggered for {raw_path_stem}: "
                        f"no scene folders matching '{glob_pattern}' under {abs_output}"
                    )
                else:
                    first_incomplete = None
                    for sd in existing_scene_dirs:
                        complete, reason = _scene_complete(sd)
                        if not complete:
                            first_incomplete = reason
                            break
                    if first_incomplete is None:
                        logger.info(
                            f"[save_raw] Skip-if-exists triggered for {raw_path_stem}: "
                            f"{len(existing_scene_dirs)} scene folder(s) complete under {abs_output}"
                        )
                        return
                    logger.info(
                        f"[save_raw] Skip-if-exists NOT triggered for {raw_path_stem}: "
                        f"{first_incomplete} (checked under {abs_output})"
                    )
        else:
            try:
                scene_indices_check = [int(s.strip()) for s in str(scenes_to_check).split(",") if s.strip()]
            except (ValueError, AttributeError):
                scene_indices_check = []
                logger.info(
                    f"[save_raw] Skip check aborted for {raw_path_stem}: cannot parse scenes={scenes_to_check!r}"
                )
            if scene_indices_check:
                all_complete = True
                for s_idx in scene_indices_check:
                    scene_dir = output_dir / f"{raw_path_stem}_S{s_idx}"
                    complete, reason = _scene_complete(scene_dir)
                    if not complete:
                        logger.info(
                            f"[save_raw] Skip-if-exists NOT triggered for {raw_path_stem} S{s_idx}: {reason} "
                            f"(checked under {abs_output})"
                        )
                        all_complete = False
                        break
                if all_complete:
                    logger.info(
                        f"[save_raw] Skip-if-exists triggered for {raw_path_stem} scene(s) "
                        f"{scenes_to_check}: outputs already exist under {abs_output}"
                    )
                    return

    # Skip did not fire — proceed with worker setup, format detection, and metadata loading.
    output_dir.mkdir(parents=True, exist_ok=True)
    file_ext = get_file_extension(raw_path_str)
    is_nd2 = file_ext == "nd2"
    is_czi = file_ext == "czi"
    # gs://-style CZI URLs cannot be streamed by libCZI; they need BioImage plus
    # the opt-in bioio-czi plugin (see #591).
    use_czi_reader = is_czi and not czi_url_needs_bioio_plugin(raw_path_str)
    use_nd2_reader_local = str(params.get("use_nd2_reader_local", "True")).lower() in ("true", "1", "yes")
    # Local files only: a remote ND2 selects RemoteND2Reader unconditionally
    # further down (`is_remote_nd2 or ...`), so probing a URL here would download
    # or fail for nothing and emit an override warning about a flag that never
    # applied to it.
    if (
        is_nd2
        and not use_nd2_reader_local
        and not is_url_path(raw_path_str)
        and not nd2_readable_by_bioio(raw_path_str)
    ):
        # The opt-out routes local ND2s through BioImage -> bioio-nd2 -> `nd2`,
        # and `nd2` refuses a file whose experiment record never finalized. Those
        # files read back perfectly through RemoteND2Reader, so honour the
        # opt-out only where it can actually be honoured -- otherwise the flag
        # turns a readable file into a failed one.
        logger.warning(
            f"{Path(raw_path_str).name}: use_nd2_reader_local=False, but the nd2 package "
            f"cannot open this file (its experiment record was likely never finalized). "
            f"Using RemoteND2Reader for it instead."
        )
        use_nd2_reader_local = True
    io_workers = int(params.get("io_workers", 4))

    # io_workers controls OUTER parallelism (concurrent Z-stack reads) — this is what
    # matters for network throughput over VAST/SMB/NFS. The user sets this directly.
    # Inner thread count (threads per Z-stack read) is auto-derived to avoid
    # oversubscription while keeping total threads reasonable.
    extraction_read_workers = int(params.get("extraction_read_workers", 0))
    if extraction_read_workers <= 0:
        extraction_read_workers = io_workers

    # Remote reads ignore io_workers and use the shape each reader measured
    # best at: io_workers was tuned for local storage and walks both remote
    # readers off their optimum. Local is unaffected.
    if is_url:
        # is_nd2 alone, not `and use_nd2_reader_local`: this block only runs for
        # a URL, and the read path selects RemoteND2Reader for any remote ND2
        # (`is_nd2 and (is_remote or use_nd2_reader_local)`). Gating the cap on
        # the local flag skipped it for a remote ND2 with use_nd2_reader_local
        # False — the reader still ran, but kept the local-storage io_workers.
        capped_read_workers = cap_remote_read_workers(
            extraction_read_workers,
            use_czi_reader=use_czi_reader,
            use_nd2_reader=is_nd2,
        )
        if capped_read_workers != extraction_read_workers:
            logger.info(
                f"Remote read: capping read workers {extraction_read_workers} -> {capped_read_workers} "
                f"(measured optimum for this reader; io_workers is a local-storage knob)"
            )
        extraction_read_workers = capped_read_workers

    # Auto-derive inner threads per Z-stack read. Remote reads target a lower
    # total than local — see _REMOTE_TOTAL_READ_THREADS.
    nd2_reader_threads = derive_reader_threads(extraction_read_workers, is_remote=is_url)

    # Dedicated TIFF write threads (decoupled from reads for sustained throughput).
    # 0 = sync writes in read threads (legacy behavior).
    # For NVMe (14 GB/s): 4-6 writers. For SATA SSD: 2-3 writers.
    extraction_write_workers = int(params.get("extraction_write_workers", 3))

    # Max Z-stacks buffered between read and write. Controls memory usage.
    # Each Z-stack ≈ 1.1 GB for 153×1952×1952 uint16. Buffer of 12 ≈ 13 GB.
    extraction_write_buffer = int(params.get("extraction_write_buffer", 12))

    # Both ND2 and CZI use the parallel reader pipeline with outer/inner thread split
    use_parallel_reader = (is_nd2 and use_nd2_reader_local) or use_czi_reader
    use_tuned_workers = use_tuned_read_workers(
        is_czi=is_czi, use_czi_reader=use_czi_reader, use_parallel_reader=use_parallel_reader
    )
    if use_parallel_reader:
        max_workers = extraction_read_workers
        total_threads = max_workers * nd2_reader_threads
        fmt = "ND2" if is_nd2 else "CZI"
        logger.info(
            f"{fmt} extraction pipeline: {max_workers} read workers x {nd2_reader_threads} threads/read = "
            f"{total_threads} total read threads, {extraction_write_workers} write workers, "
            f"buffer={extraction_write_buffer}"
        )
    elif use_tuned_workers:
        max_workers = extraction_read_workers
        logger.info(
            f"CZI extraction via BioImage plugin: {max_workers} read workers, no inner thread split, "
            f"{extraction_write_workers} write workers, buffer={extraction_write_buffer}"
        )
    else:
        max_workers = io_workers

    # Log tuning guide for different hardware configs
    logger.info(
        "Extraction tuning guide (set in processing_parameters.csv):\n"
        "  100G NIC + NVMe + 256GB RAM: io_workers=12-16\n"
        "  100G NIC + SATA SSD + 128GB: io_workers=8-12\n"
        "  10G NIC + NVMe + 64GB RAM:   io_workers=6-8\n"
        "  10G NIC + SATA + 64GB RAM:   io_workers=4-6\n"
        "  1G NIC + any SSD + 32GB RAM:  io_workers=2-4\n"
        "  Note: io_workers = concurrent Z-stack reads. Inner threads auto-derived."
    )

    logger.info(f"Extracting scenes from: {raw_path_str}")
    logger.info(f"Output directory: {output_dir}")

    # Check if this is a remote ND2 file
    is_remote_nd2 = is_url_path(raw_path_str) and is_nd2
    # Same condition the pixel read path uses (see `use_nd2_reader` above): any ND2
    # goes through RemoteND2Reader unless the local reader is explicitly disabled.
    # Metadata used to be the one step that still opened local/UNC ND2s with
    # BioImage, which routes through the `nd2` package -- and `nd2` raises
    # NotImplementedError on a file whose experiment record never finalized
    # (LoopType.Unknown), killing files whose pixel data reads back fine.
    use_nd2_reader = is_remote_nd2 or (is_nd2 and use_nd2_reader_local)

    # Create a simple dims-like object for compatibility with crop code
    class SimpleDims:
        def __init__(self, c, t, z, y, x):
            self.C = c
            self.T = t
            self.Z = z
            self.Y = y
            self.X = x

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
        # Load image metadata using the optimal reader for each format:
        # - ND2 (local, UNC or remote): RemoteND2Reader (byte-range, no BioImage)
        # - CZI: CZIReader (fast pylibczirw metadata, no BioImage overhead)
        # - Other: BioImage (generic fallback)
        if use_nd2_reader:
            with PerformanceTimer("Loading ND2 metadata via byte-range", debug_mode):
                logger.info(
                    "Using RemoteND2Reader for ND2 metadata (%s)",
                    "S3/HTTP streaming, no file download" if is_remote_nd2 else "local/UNC",
                )
                # Context-managed like the CZI branch below and the read path:
                # a raising property read must still close the handle, which a
                # trailing .close() skips.
                with RemoteND2Reader(raw_path_str) as nd2_reader:
                    num_scenes = nd2_reader.num_scenes
                    num_channels = nd2_reader.num_channels
                    num_timepoints = nd2_reader.num_timepoints
                    num_z = nd2_reader.num_z
                    dims = SimpleDims(num_channels, num_timepoints, num_z, nd2_reader.height, nd2_reader.width)
                img = None
        elif use_czi_reader:
            with PerformanceTimer("Loading CZI metadata via pylibczirw", debug_mode):
                logger.info("Using CZIReader for fast CZI metadata (no BioImage)")
                with CZIReader(raw_path_str, cache_size_mb=_CZI_EXTRACTION_CACHE_MB) as czi_reader:
                    num_scenes = czi_reader.num_scenes
                    num_channels = czi_reader.num_channels
                    num_timepoints = czi_reader.num_timepoints
                    num_z = czi_reader.num_z
                    dims = SimpleDims(num_channels, num_timepoints, num_z, czi_reader.height, czi_reader.width)
                img = None
        else:
            with PerformanceTimer("Loading BioImage metadata", debug_mode):
                remote_kwargs = get_bioimage_kwargs(raw_path_str)
                img = BioImage(raw_path_str, **remote_kwargs)

            # Get dimensions
            with PerformanceTimer("Reading image dimensions", debug_mode):
                dims = img.dims
                num_scenes = len(img.scenes) if hasattr(img, "scenes") else 1
                num_channels = dims.C if hasattr(dims, "C") else 1
                num_timepoints = dims.T if hasattr(dims, "T") else 1
                num_z = dims.Z if hasattr(dims, "Z") else 1

        # Cache the metadata for future calls
        cache_metadata(
            raw_path_str,
            {
                "dims": dims,
                "num_scenes": num_scenes,
                "num_channels": num_channels,
                "num_timepoints": num_timepoints,
                "num_z": num_z,
            },
        )
        logger.info(f"[CACHE MISS] Cached metadata for {Path(raw_path_str).name}")

    logger.info(
        f"File info: {num_scenes} scene(s), {num_channels} channel(s), {num_timepoints} timepoint(s), {num_z} Z-slices"
    )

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
                        _scene_val = row.get("scene_index", row.get("scene", 0))
                        scene_idx = int(_scene_val) if pd.notna(_scene_val) else 0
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
                                "x_start": int(x_min),
                                "x_end": int(x_max),
                                "y_start": int(y_min),
                                "y_end": int(y_max),
                                "z_start": int(z_min) if z_min is not None and not pd.isna(z_min) else 0,
                                "z_end": int(z_max) if z_max is not None and not pd.isna(z_max) else dims.Z,
                            }
                            logger.info(
                                f"Scene {scene_idx} crop (from file_list): "
                                f"Z[{crop_params_by_scene[scene_idx]['z_start']}:{crop_params_by_scene[scene_idx]['z_end']}], "
                                f"Y[{crop_params_by_scene[scene_idx]['y_start']}:{crop_params_by_scene[scene_idx]['y_end']}], "
                                f"X[{crop_params_by_scene[scene_idx]['x_start']}:{crop_params_by_scene[scene_idx]['x_end']}]"
                            )

                    if crop_params_by_scene:
                        logger.info(
                            f"Loaded per-scene crop coordinates for {len(crop_params_by_scene)} scene(s) from file_list CSV"
                        )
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

            has_explicit_coords = all(
                [
                    crop_x_min not in ("", None),
                    crop_x_max not in ("", None),
                    crop_y_min not in ("", None),
                    crop_y_max not in ("", None),
                ]
            )

            if has_explicit_coords:
                crop_params = {
                    "x_start": int(crop_x_min),
                    "x_end": int(crop_x_max),
                    "y_start": int(crop_y_min),
                    "y_end": int(crop_y_max),
                    "z_start": int(crop_z_min) if crop_z_min not in ("", None) else 0,
                    "z_end": int(crop_z_max) if crop_z_max not in ("", None) else dims.Z,
                }
                logger.info(
                    f"Crop enabled (pre-calculated): Z[{crop_params['z_start']}:{crop_params['z_end']}], "
                    f"Y[{crop_params['y_start']}:{crop_params['y_end']}], X[{crop_params['x_start']}:{crop_params['x_end']}]"
                )
            else:
                # Calculate crop coordinates automatically using ROI detection
                logger.info("Crop enabled but no coordinates provided - calculating automatically...")
                crop_percentage = int(params.get("crop_percentage", 115))  # pragma: no cover
                crop_xy_only = str(params.get("crop_xy_only", "True")).lower() in ("true", "1", "yes")
                crop_roi_channel = int(params.get("crop_roi_channel", 0))
                crop_timepoint = int(params.get("crop_timepoint", 0))
                n_real_channels = int(params.get("channel_count", dims.C or 1))

                # If crop_roi_channel is a virtual label-free channel (beyond real channels),
                # fall back to the brightfield channel (channel 0) for crop calculation
                if crop_roi_channel >= n_real_channels:
                    bf_ch = int(params.get("bf_channel_index", 0))
                    logger.info(
                        f"crop_roi_channel={crop_roi_channel} is a virtual channel "
                        f"(file has {n_real_channels} channels). Using brightfield C={bf_ch} for crop."
                    )
                    crop_roi_channel = bf_ch

                try:
                    from .crop import br_subtract_and_crop

                    ref_scene = scene_indices[0] if scene_indices else 0
                    # Z-detect channels (both cyto+nuclei etc.) — mirror the GUI/pre-calc path so
                    # the headless crop detects the Z-extent on ALL configured, BR-subtracted
                    # channels instead of one raw channel (the bug that regressed the deep crop).
                    _zstr = str(params.get("crop_z_detect_channels", "") or "").strip()
                    z_detect_channels = (
                        [int(c.strip()) for c in _zstr.split(",") if c.strip()] if _zstr else [crop_roi_channel]
                    )
                    z_extra_channels = [c for c in z_detect_channels if c != crop_roi_channel]
                    logger.info(
                        f"Loading crop volumes (scene={ref_scene}, roi_ch={crop_roi_channel}, "
                        f"z_detect={z_detect_channels}, tp={crop_timepoint})..."
                    )

                    with contextlib.ExitStack() as crop_readers:
                        open_reader: Callable[[], Any] | None = None
                        crop_read_kwargs: dict[str, Any] = {}
                        if is_remote_nd2 or (is_nd2 and use_nd2_reader_local):
                            open_reader = functools.partial(RemoteND2Reader, raw_path_str)
                        elif use_czi_reader:
                            open_reader = functools.partial(
                                CZIReader, raw_path_str, cache_size_mb=_CZI_EXTRACTION_CACHE_MB
                            )
                            crop_read_kwargs = {"max_workers": nd2_reader_threads}

                        def open_crop_bioimage(stack: contextlib.ExitStack) -> Any:
                            if img is not None:
                                if num_scenes > 1:
                                    img.set_scene(ref_scene)
                                return img
                            bio: Any = stack.enter_context(BioImage(raw_path_str, **get_bioimage_kwargs(raw_path_str)))
                            if num_scenes > 1:
                                bio.set_scene(ref_scene)
                            return bio

                        ref_volume, z_extra_vols, loaded_z_extra_channels = _read_crop_volumes(
                            crop_readers,
                            open_reader=open_reader,
                            open_bioimage=open_crop_bioimage,
                            t=crop_timepoint,
                            roi_channel=crop_roi_channel,
                            extra_channels=z_extra_channels,
                            scene=ref_scene,
                            read_kwargs=crop_read_kwargs,
                        )

                        _max_ch = max([crop_roi_channel, *z_detect_channels])
                        _meta_channels = [str(params.get(f"ch{i}_name", f"C{i}")) for i in range(_max_ch + 1)]
                        # BR path: the per-file br_path from the file list, else the run's setting
                        # (the per-file value overrides the global one, as in the orchestrator).
                        # When the file's rows name scenes, only ref_scene's row counts: the first
                        # row may be another scene's, with another reference. Rows that name no
                        # scene number (a legacy per-file list) apply to the whole file. Among numbered
                        # rows a blank one is scene 0, as for the crop coordinates above; a word such as
                        # "all" is no scene number.
                        _br_path = None
                        _flc = params.get("file_list_csv", "")
                        if _flc and Path(_flc).exists():
                            try:
                                _fldf = pd.read_csv(_flc)
                                _fr = _fldf[_fldf["path"] == raw_path_str]
                                _scol = next((c for c in ("scene_index", "scene") if c in _fr.columns), None)
                                if _scol is not None:
                                    _sn = pd.to_numeric(_fr[_scol], errors="coerce")
                                    if _sn.notna().any():
                                        _fr = _fr[_sn.mask(_fr[_scol].isna(), 0) == ref_scene]
                                if len(_fr) and "br_path" in _fr.columns:
                                    _bv = _fr.iloc[0]["br_path"]
                                    if pd.notna(_bv) and str(_bv).strip():
                                        _br_path = str(_bv).strip()
                            except Exception:  # noqa: BLE001
                                pass
                        if not _br_path:
                            _br_path = params.get("black_reference_path") or params.get("br_path")
                        _br_path = str(_br_path).strip() if _br_path else None
                        crop_coords, orig_dims, cropped_dims = br_subtract_and_crop(
                            ref_volume,
                            z_extra_vols,
                            crop_roi_channel,
                            # Only the channels that loaded, paired with their volumes: a skipped
                            # channel must not hand its BR image to the next one.
                            loaded_z_extra_channels,
                            _br_path,
                            _meta_channels,
                            params,
                            crop_percentage,
                            crop_xy_only,
                            cache_dir=(output_dir.parent / "cache") if output_dir else None,
                            obj_diag_tag=f"{raw_path_stem}_S{ref_scene}",
                        )

                    z_min, z_max, y_min, y_max, x_min, x_max = crop_coords
                    crop_params = {
                        "x_start": x_min,
                        "x_end": x_max,
                        "y_start": y_min,
                        "y_end": y_max,
                        "z_start": z_min,
                        "z_end": z_max,
                    }

                    # Persist the auto-computed crop into the shared params dict so the
                    # SAME coords reach downstream stages that read crop_* from params —
                    # notably black-reference subtraction (_get_scene_crop_region), which
                    # crops the cached full-size BR median to this position's XY box.
                    # The GUI/`bfs run` path carries these coords in the file list; headless
                    # auto-crop must propagate them the same way (no reimplementation).
                    if isinstance(params, dict):
                        params["crop_z_min"], params["crop_z_max"] = int(z_min), int(z_max)
                        params["crop_y_min"], params["crop_y_max"] = int(y_min), int(y_max)
                        params["crop_x_min"], params["crop_x_max"] = int(x_min), int(x_max)

                    logger.info(
                        f"Crop calculated ({crop_percentage}% of ROI): Z[{z_min}:{z_max}], Y[{y_min}:{y_max}], X[{x_min}:{x_max}]"
                    )
                    logger.info(f"Volume reduction: {orig_dims} -> {cropped_dims}")

                except Exception as e:
                    # Raise, as the TIFF-folder path does (_compute_staging_crop_box): falling back to
                    # the full volume wrote full-frame stacks into Raw_Crop with only a log line, e.g.
                    # when crop_use_gpu was set and the GPU path failed (cudaErrorNoDevice).
                    raise ValueError(
                        f"crop_enabled is set but the crop box is blank, and computing it for {raw_path_str} "
                        f"failed: {e}. Fill crop_y_min/crop_y_max/crop_x_min/crop_x_max (Load Data computes "
                        f"them), set crop_use_gpu=False if no GPU is available, or set crop_enabled=False."
                    ) from e

    logger.info(
        f"Multithreaded extraction: {max_workers} workers, skip_if_exists={skip_if_exists}, debug_mode={debug_mode}"
    )

    # Parse timepoint range parameter (CRITICAL FIX)
    from .denoise import parse_timepoint_range

    tp_range_str = params.get("tp_range", "")
    tp_range = parse_timepoint_range(tp_range_str)

    if tp_range:
        # Filter to specified timepoint range (1-based input, convert to 0-based indices)
        timepoints = list(range(tp_range[0] - 1, tp_range[1]))
        logger.info(
            f"[OK] Timepoint filtering: tp_range='{tp_range_str}' -> Processing 0-based indices {timepoints} ({len(timepoints)} timepoint(s))"
        )
        if debug_mode:
            logger.info(f"[DEBUG] tp_range parsed: {tp_range} (1-based inclusive from user)")
            logger.info(f"[DEBUG] timepoints list (0-based for BioImage): {timepoints}")
            logger.info(f"[DEBUG] Output filenames will use T{timepoints[0] + 1:04d} to T{timepoints[-1] + 1:04d}")
    else:
        # No timepoint range specified - process ALL timepoints
        timepoints = list(range(num_timepoints))
        logger.info(f"[!] No tp_range specified -> Processing ALL {num_timepoints} timepoint(s): {timepoints}")

    # Parse channel selection parameter (CRITICAL FIX)
    channels = _resolve_channels_to_process(params.get("channels_to_process", "all"), num_channels, debug_mode)

    if debug_mode:
        logger.info(f"[DEBUG] File has {num_timepoints} total timepoints, filtering to: {timepoints}")
        logger.info(f"[DEBUG] File has {num_channels} total channels, filtering to: {channels}")

    # Clean up stale channel files from previous runs with different channel selection.
    # Without this, re-running with channels=[0,1,3] leaves C2 files from an old
    # all-channels run, causing downstream steps to process the wrong channels.
    channel_set = set(channels)
    if channel_set != set(range(num_channels)):
        for scene_idx in scene_indices:
            scene_folder = output_dir / f"{raw_path_stem}_S{scene_idx}"
            if not safe_path_exists(scene_folder):
                continue
            for tif in scene_folder.glob("*.tif"):
                ch = parse_channel_index(tif.name)
                if ch is not None and ch not in channel_set:
                    logger.info(f"[CLEANUP] Removing stale channel file: {tif.name}")
                    tif.unlink()

    # Build list of all (scene, channel, timepoint) tasks using FILTERED lists
    # Pre-filter to skip existing outputs BEFORE downloading (much more efficient)
    all_tasks = []
    tasks = []
    skipped_existing = 0

    for scene_idx in scene_indices:
        for ch in channels:
            for tp in timepoints:
                all_tasks.append((scene_idx, ch, tp))

                # Check if output already exists (pre-filter)
                if skip_if_exists:
                    scene_folder = output_dir / f"{raw_path_stem}_S{scene_idx}"
                    output_file = scene_folder / f"{raw_path_stem}_S{scene_idx}_C{ch}_T{tp + 1:04d}.tif"
                    if verified_existing_output(output_file):
                        skipped_existing += 1
                        continue  # Skip this task - output already exists and is a finished stack

                tasks.append((scene_idx, ch, tp))

    total_possible = len(all_tasks)
    total_tasks = len(tasks)

    if skipped_existing > 0:
        logger.info(f"[SKIP] Pre-filtered {skipped_existing}/{total_possible} tasks (outputs already exist)")
    elif skip_if_exists and total_possible > 0:
        # Log why no files were skipped (helps debug skip_if_exists issues)
        sample_scene = scene_indices[0]
        sample_ch = channels[0]
        sample_tp = timepoints[0]
        sample_folder = output_dir / f"{raw_path_stem}_S{sample_scene}"
        sample_file = sample_folder / f"{raw_path_stem}_S{sample_scene}_C{sample_ch}_T{sample_tp + 1:04d}.tif"
        logger.debug(
            f"[SKIP_CHECK] Pre-filter found 0 existing files out of {total_possible}. "
            f"Sample check: {sample_file} "
            f"(folder_exists={safe_path_exists(sample_folder)}, file_exists={safe_path_exists(sample_file)})"
        )

    logger.info(
        f"[OK] Total tasks to process: {total_tasks} (scenes={len(scene_indices)}, channels={len(channels)}, timepoints={len(timepoints)})"
    )

    if debug_mode:
        logger.info(
            f"[DEBUG] Task breakdown: {len(scene_indices)} scenes x {len(channels)} channels x {len(timepoints)} timepoints = {total_tasks} tasks"
        )
        logger.info(f"[DEBUG] First few tasks: {tasks[: min(5, len(tasks))]}")

    # Early return if all tasks were skipped (all outputs exist)
    if total_tasks == 0:
        logger.info(f"[COMPLETE] All {total_possible} outputs already exist - nothing to do")
        return

    # Determine if multi-channel batching should be used.
    # For ND2: interleaved frames contain ALL channels; batching reads each frame ONCE.
    # For CZI: channels are separate but we parallelize all (channel, z) reads together.
    # Both benefit from reduced reader open/close overhead per timepoint.
    use_multichannel_batch = ((is_nd2 and use_nd2_reader_local) or use_czi_reader) and len(channels) > 1

    # Group tasks by (scene, timepoint) for multi-channel batching
    if use_multichannel_batch:
        # Build grouped tasks: {(scene, tp): [ch0, ch1, ...]}
        from collections import defaultdict

        grouped_tasks: dict[tuple[int, int], list[int]] = defaultdict(list)
        for scene_idx, ch, tp in tasks:
            grouped_tasks[(scene_idx, tp)].append(ch)

        # Convert to list of (scene, [channels], tp) for submission
        multi_tasks = [(s, sorted(chs), tp) for (s, tp), chs in grouped_tasks.items()]
        logger.info(
            f"[PERF] Multi-channel batching enabled: {len(tasks)} individual tasks -> "
            f"{len(multi_tasks)} batched tasks ({len(channels)} channels/batch, "
            f"{len(channels)}x I/O savings for interleaved ND2)"
        )
    else:
        multi_tasks = None
        if is_nd2 and use_nd2_reader_local and len(channels) == 1:
            logger.info("[PERF] Single channel - multi-channel batching not applicable")

    # Auto-tune extraction concurrency to available RAM. In headless batch mode the
    # orchestrator runs up to `concurrent_extractions` extractions at once (see
    # _process_csv_batch), each with its own read workers and multi-GB write buffer,
    # so the aggregate peak can exceed physical RAM. Reduce (never increase) per-file
    # concurrency to fit a safe fraction of currently-available memory. Budget against
    # the channels each task actually holds resident: the multichannel path reads all
    # selected channels per frame, the single-channel path one at a time.
    channels_per_read = len(channels) if use_multichannel_batch else 1
    extraction_read_workers, nd2_reader_threads, extraction_write_buffer = _tune_extraction_for_dims(
        dims,
        num_z=num_z,
        num_channels=channels_per_read,
        read_workers=extraction_read_workers,
        reader_threads=nd2_reader_threads,
        write_buffer=extraction_write_buffer,
        concurrent_extractions=int(params.get("concurrent_extractions", 1)),
        is_remote=is_url,
    )
    if use_tuned_workers:
        max_workers = extraction_read_workers
    # A stack too large to hold whole even with one read worker and one queued write is
    # read, corrected and written in z-slabs instead.
    stream_planes = _extraction_stream_planes(
        height=int(getattr(dims, "Y", 0)) or int(getattr(dims, "height", 0)),
        width=int(getattr(dims, "X", 0)) or int(getattr(dims, "width", 0)),
        num_z=int(num_z),
        num_channels=channels_per_read,
        read_workers=max_workers,
        available_bytes=get_available_memory(gpu=False),
        concurrent_extractions=int(params.get("concurrent_extractions", 1)),
    )
    if stream_planes:
        logger.info(f"Stacks do not fit in RAM whole: extracting in z-slabs of {stream_planes} planes")

    # Process tasks in parallel using producer-consumer pattern:
    # - Read pool: reads Z-stacks from ND2 (network I/O bound)
    # - Write pool: writes TIFFs to SSD (disk I/O bound)
    # - Write queue: bounded buffer between read and write (backpressure)
    # This keeps both network and disk busy simultaneously.
    completed_count = 0
    skipped_count = 0
    max_retries = 3

    # Set up async write pipeline (0 = sync writes in read threads)
    use_async_writes = extraction_write_workers > 0
    write_queue: queue.Queue | None = None
    write_executor: ThreadPoolExecutor | None = None
    writer_futures: list[Future] = []

    if use_async_writes:
        write_queue = queue.Queue(maxsize=extraction_write_buffer)
        write_executor = ThreadPoolExecutor(
            max_workers=extraction_write_workers,
            thread_name_prefix="tiff_writer",
        )
        for _ in range(extraction_write_workers):
            writer_futures.append(write_executor.submit(_tiff_write_consumer, write_queue, debug_mode))
        logger.info(
            f"Async write pipeline started: {extraction_write_workers} writers, "
            f"buffer={extraction_write_buffer} ({extraction_write_buffer * 1.1:.0f} GB est.)"
        )

    try:
        if use_multichannel_batch and multi_tasks is not None:
            # Multi-channel batched extraction path
            failed_multi_tasks: list[tuple[int, list[int], int]] = []

            for retry_attempt in range(max_retries + 1):
                if retry_attempt > 0:
                    if not failed_multi_tasks:
                        break
                    logger.warning(
                        f"Retry attempt {retry_attempt}/{max_retries} for "
                        f"{len(failed_multi_tasks)} failed multi-channel task(s)"
                    )
                    tasks_to_process_multi = failed_multi_tasks
                    failed_multi_tasks = []
                    time.sleep(2**retry_attempt)
                else:
                    tasks_to_process_multi = multi_tasks

                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_multi_task = {
                        executor.submit(
                            _extract_multi_channel_timepoint,
                            raw_path_str=raw_path_str,
                            raw_path_stem=raw_path_stem,
                            output_dir=output_dir,
                            scene_idx=scene_idx,
                            channels=batch_channels,
                            tp=tp,
                            num_scenes=num_scenes,
                            crop_enabled=crop_enabled,
                            crop_params=crop_params_by_scene.get(scene_idx, crop_params),
                            apply_offset=apply_offset,
                            br_image=br_image,
                            skip_if_exists=skip_if_exists,
                            debug_mode=debug_mode,
                            use_nd2_reader_local=use_nd2_reader_local,
                            nd2_reader_threads=nd2_reader_threads,
                            stream_planes=stream_planes,
                            write_queue=write_queue,
                        ): (scene_idx, batch_channels, tp)
                        for scene_idx, batch_channels, tp in tasks_to_process_multi
                    }

                    for future in as_completed(future_to_multi_task):
                        scene_idx, batch_channels, tp = future_to_multi_task[future]
                        try:
                            results_list = future.result()
                            for _filename, was_skipped in results_list:
                                if was_skipped:
                                    skipped_count += 1
                                else:
                                    completed_count += 1

                            total_processed = completed_count + skipped_count
                            if total_processed % 10 == 0 or total_processed == total_tasks:
                                logger.info(
                                    f"Progress: {total_processed}/{total_tasks} "
                                    f"({completed_count} written, {skipped_count} skipped)"
                                )
                                gc.collect()

                        except Exception as exc:
                            logger.error(
                                f"Multi-channel task failed for scene={scene_idx}, "
                                f"channels={batch_channels}, tp={tp}: {exc}"
                            )
                            if retry_attempt < max_retries:
                                failed_multi_tasks.append((scene_idx, batch_channels, tp))
                            else:
                                logger.error(
                                    f"PERMANENT FAILURE after {max_retries} retries: "
                                    f"scene={scene_idx}, channels={batch_channels}, tp={tp}"
                                )
        else:
            # Single-channel extraction path (original behavior)
            failed_tasks: list[tuple[int, int, int]] = []

            for retry_attempt in range(max_retries + 1):
                if retry_attempt > 0:
                    if not failed_tasks:
                        break
                    logger.warning(
                        f"Retry attempt {retry_attempt}/{max_retries} for {len(failed_tasks)} failed task(s)"
                    )
                    tasks_to_process = failed_tasks
                    failed_tasks = []
                    time.sleep(2**retry_attempt)
                else:
                    tasks_to_process = tasks

                with ThreadPoolExecutor(max_workers=max_workers) as executor:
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
                            crop_params=crop_params_by_scene.get(scene_idx, crop_params),
                            apply_offset=apply_offset,
                            br_image=br_image,
                            skip_if_exists=skip_if_exists,
                            debug_mode=debug_mode,
                            use_nd2_reader_local=use_nd2_reader_local,
                            stream_planes=stream_planes,
                            nd2_reader_threads=nd2_reader_threads,
                            write_queue=write_queue,
                        ): (scene_idx, ch, tp)
                        for scene_idx, ch, tp in tasks_to_process
                    }

                    # task_future, not future: the multi-task loop above binds
                    # `future` to a Future[list[...]], this one to a Future[tuple[...]].
                    for task_future in as_completed(future_to_task):
                        scene_idx, ch, tp = future_to_task[task_future]
                        try:
                            output_filename, was_skipped = task_future.result()
                            if was_skipped:
                                skipped_count += 1
                            else:
                                completed_count += 1

                            total_processed = completed_count + skipped_count
                            if total_processed % 10 == 0 or total_processed == total_tasks:
                                logger.info(
                                    f"Progress: {total_processed}/{total_tasks} "
                                    f"({completed_count} written, {skipped_count} skipped)"
                                )
                                gc.collect()

                        except Exception as exc:
                            logger.error(f"Task failed for scene={scene_idx}, ch={ch}, tp={tp}: {exc}")
                            if retry_attempt < max_retries:
                                failed_tasks.append((scene_idx, ch, tp))
                            else:
                                logger.error(
                                    f"PERMANENT FAILURE after {max_retries} retries: "
                                    f"scene={scene_idx}, ch={ch}, tp={tp}"
                                )
    finally:
        # Shut down write pipeline: send sentinel to each writer, then wait
        if write_queue is not None and write_executor is not None:
            logger.info("Waiting for async TIFF writers to finish...")
            for _ in range(extraction_write_workers):
                write_queue.put(_WRITE_SENTINEL)
            write_queue.join()
            total_written = 0
            for wf in writer_futures:
                try:
                    total_written += wf.result()
                except Exception as e:
                    logger.error(f"Write worker error: {e}")
            write_executor.shutdown(wait=True)
            logger.info(f"Async write pipeline complete: {total_written} files written")

    # Validate that all expected files were created.
    # Use safe_path_exists so that Windows paths over MAX_PATH (260 chars) are
    # checked via the ``\\?\`` extended-length prefix; otherwise os/pathlib
    # report files as missing even when tifffile (which uses win_safe_path)
    # has just written them.
    logger.info("Validating extraction results...")
    missing_files = []
    for scene_idx, ch, tp in tasks:
        scene_folder = output_dir / f"{raw_path_stem}_S{scene_idx}"
        expected_file = scene_folder / f"{raw_path_stem}_S{scene_idx}_C{ch}_T{tp + 1:04d}.tif"
        if not safe_path_exists(expected_file):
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
        logger.info(
            f"[OK] Extraction complete: {len(scene_indices)} scene(s), {completed_count} files written, {skipped_count} skipped"
        )
        logger.info(f"[OK] Validation passed: All {total_tasks} expected files exist")
